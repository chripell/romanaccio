#!/usr/bin/env python3
"""Prepare a fixed COCO val2017 subset for the board pipeline, and record the letterbox geometry.

The board takes raw FP16 NCHW bins, so preprocessing happens here. The letterbox parameters are
saved per image because detections come back in *network* coordinates and must be mapped back to
original image pixels before COCO evaluation — getting that wrong silently depresses mAP.

Also runs the FP32 ONNX reference on the same preprocessed tensors and saves its detections, so the
comparison is pipeline-vs-reference on identical inputs rather than against a published number.

Usage:
    python prep_coco_subset.py --coco ~/data --n 100 --size 416 --out-dir subset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def letterbox(img, size, pad=114):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    rz = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top = (size - nh) // 2
    left = (size - nw) // 2
    out = cv2.copyMakeBorder(rz, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(pad,) * 3)
    return out, {"ratio": r, "pad_left": left, "pad_top": top, "orig_w": w, "orig_h": h}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--onnx", type=Path, required=True, help="full FP32 model for the reference")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    import cv2
    import onnxruntime as ort

    ann = json.loads((args.coco / "annotations" / "instances_val2017.json").read_text())
    # COCO category ids are NOT contiguous (1..90 with gaps). The 80-way class index maps to them
    # via the categories list sorted by id -- class_index + 1 is WRONG and would silently depress
    # mAP. Emit the mapping so the board's 0-based indices can be translated the same way.
    cats = sorted(ann["categories"], key=lambda d: d["id"])
    cls2cat = [c["id"] for c in cats]
    imgs = sorted(ann["images"], key=lambda d: d["id"])
    n = min(args.n, len(imgs))
    stride = len(imgs) / n
    subset = [imgs[int(i * stride)] for i in range(n)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "bins").mkdir(exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    meta = {"size": args.size, "n": n, "stride": round(stride, 4),
            "class_to_category": cls2cat, "images": []}
    ref_dets = []
    for k, im in enumerate(subset):
        path = args.coco / "val2017" / im["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {path}")
        lb, geo = letterbox(bgr, args.size)
        x = np.ascontiguousarray(
            np.transpose(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                         (2, 0, 1))[None])
        (args.out_dir / "bins" / f"{im['id']}.bin").write_bytes(x.astype(np.float16).tobytes())
        meta["images"].append({"id": im["id"], "file_name": im["file_name"], **geo})

        out = sess.run(None, {iname: x})[0][0]          # [84, A]
        boxes, scores = out[:4], out[4:]
        cls = scores.argmax(axis=0)
        sc = scores.max(axis=0)
        keep = sc > 0.001                                # COCO eval wants low-threshold candidates
        for a in np.nonzero(keep)[0]:
            cx, cy, bw, bh = boxes[:, a]
            x1 = (cx - bw / 2 - geo["pad_left"]) / geo["ratio"]
            y1 = (cy - bh / 2 - geo["pad_top"]) / geo["ratio"]
            ref_dets.append({"image_id": im["id"], "category_id": cls2cat[int(cls[a])],
                             "bbox": [float(x1), float(y1),
                                      float(bw / geo["ratio"]), float(bh / geo["ratio"])],
                             "score": float(sc[a])})
        if (k + 1) % 25 == 0:
            print(f"  {k+1}/{n}")

    (args.out_dir / "subset.json").write_text(json.dumps(meta, indent=2))
    (args.out_dir / "reference_detections.json").write_text(json.dumps(ref_dets))
    print(f"[out] {args.out_dir}: {n} bins, subset.json, reference_detections.json "
          f"({len(ref_dets)} reference detections)")
    print("NOTE: reference category_id uses the real COCO ids via class_to_category in "
          "subset.json; the board emits 0-based class indices and the scorer maps them "
          "with that same list.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
