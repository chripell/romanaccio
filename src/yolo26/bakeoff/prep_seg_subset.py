#!/usr/bin/env python3
"""Add segmentation reference detections+masks to an already-prepared COCO subset.

Reuses `subset/bins/*.bin` from `prep_coco_subset.py` so the seg comparison runs on **exactly the
same preprocessed inputs** as the detection gate -- re-letterboxing here would silently change the
inputs and make the two gates incomparable.

The mask procedure is imported from `make_seg_golden.py`, which mirrors the C++ implementation, so
board and reference differ only by the pipeline, not by post-processing.

Usage:
    python prep_seg_subset.py --subset subset --seg exports416/yolov8n-seg_default_op13.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from make_seg_golden import reference_detections


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", type=Path, required=True)
    p.add_argument("--seg", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.001,
                   help="low for mAP; the precision-recall curve must not be truncated")
    p.add_argument("--iou", type=float, default=0.65)
    p.add_argument("--mask-thresh", type=float, default=0.5)
    a = p.parse_args()

    import onnxruntime as ort

    meta = json.loads((a.subset / "subset.json").read_text())
    size = meta["size"]
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(a.seg), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    out, n = [], 0
    for im in meta["images"]:
        f = a.subset / "bins" / f"{im['id']}.bin"
        x = np.fromfile(f, dtype=np.float16).astype(np.float32).reshape(1, 3, size, size)
        o0, o1 = sess.run(None, {iname: x})
        dets = reference_detections(o0[0], o1[0], size, a.conf, a.iou, a.mask_thresh)
        for d in dets:
            d["image_id"] = im["id"]
        out.extend(dets)
        n += 1
        if n % 25 == 0:
            print(f"  {n}/{len(meta['images'])}")
    (a.subset / "reference_seg.json").write_text(json.dumps(out))
    print(f"[out] {a.subset/'reference_seg.json'}: {len(out)} instances over {n} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
