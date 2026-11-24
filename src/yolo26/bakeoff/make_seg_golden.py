#!/usr/bin/env python3
"""Build seg goldens for one image: trunk maps, proto, mask coefficients, and reference masks.

The board runs the trunk on the NPU and the head + proto on the CPU. To verify that split we need
the FP32 reference for every intermediate, from the *same* preprocessed input.

Also emits `reference_seg.json` -- detections plus masks produced by the reference model using the
identical mask procedure the C++ side implements (sigmoid, crop to box in proto coords, threshold,
column-major uncompressed RLE at proto resolution). Sharing the procedure is what makes the later
mask-mAP comparison a pipeline comparison rather than a comparison of two different post-processors.

Usage:
    python make_seg_golden.py --coco ~/data --image-id 139 --seg exports416/yolov8n-seg_default_op13.onnx \
        --trunk segp_0.onnx segp_1.onnx segp_2.onnx --out-dir segG2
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
    top, left = (size - nh) // 2, (size - nw) // 2
    out = cv2.copyMakeBorder(rz, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(pad,) * 3)
    return out, {"ratio": r, "pad_left": left, "pad_top": top, "orig_w": w, "orig_h": h}


def rle_column_major(binmask: np.ndarray) -> list[int]:
    flat = binmask.flatten(order="F")
    counts, cur, run = [], 0, 0
    for v in flat:
        if v == cur:
            run += 1
        else:
            counts.append(run); run = 1; cur = int(v)
    counts.append(run)
    return counts


def reference_detections(out0: np.ndarray, proto: np.ndarray, size: int, conf: float,
                         iou_thr: float, mask_thresh: float) -> list:
    """Detections + masks from the raw seg output, using the procedure the C++ side implements.

    Shared with `prep_seg_subset.py` so the single-image check and the subset gate cannot drift
    into comparing two different post-processors.
    """
    nm, ph, pw = proto.shape
    nc = out0.shape[0] - 4 - nm
    boxes, scores, coeff = out0[:4], out0[4:4 + nc], out0[4 + nc:]
    cls = scores.argmax(axis=0); sc = scores.max(axis=0)
    cand = []
    for i in np.nonzero(sc > conf)[0]:
        cx, cy, bw, bh = boxes[:, i]
        cand.append({"a": int(i), "cls": int(cls[i]), "score": float(sc[i]),
                     "x1": float(cx - bw / 2), "y1": float(cy - bh / 2),
                     "x2": float(cx + bw / 2), "y2": float(cy + bh / 2)})
    cand.sort(key=lambda d: -d["score"])
    keep = []
    for d in cand:
        dup = False
        for k in keep:
            if k["cls"] != d["cls"]:
                continue
            ix = max(0.0, min(d["x2"], k["x2"]) - max(d["x1"], k["x1"]))
            iy = max(0.0, min(d["y2"], k["y2"]) - max(d["y1"], k["y1"]))
            inter = ix * iy
            union = ((d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
                     + (k["x2"] - k["x1"]) * (k["y2"] - k["y1"]) - inter)
            if union > 0 and inter / union > iou_thr:
                dup = True; break
        if not dup:
            keep.append(d)
    scale = ph / size                      # proto pixels per network pixel
    ys, xs = np.mgrid[0:ph, 0:pw]
    dets = []
    for d in keep:
        m = np.einsum("k,khw->hw", coeff[:, d["a"]], proto)
        m = 1.0 / (1.0 + np.exp(-m))
        inside = ((xs + 0.5) >= d["x1"] * scale) & ((xs + 0.5) < d["x2"] * scale) & \
                 ((ys + 0.5) >= d["y1"] * scale) & ((ys + 0.5) < d["y2"] * scale)
        binm = ((m > mask_thresh) & inside).astype(np.uint8)
        dets.append({"category_id": d["cls"], "score": d["score"],
                     "bbox": [d["x1"], d["y1"], d["x2"] - d["x1"], d["y2"] - d["y1"]],
                     "segmentation": {"size": [ph, pw], "counts": rle_column_major(binm)}})
    return dets


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--image-id", type=int, required=True)
    p.add_argument("--seg", type=Path, required=True)
    p.add_argument("--trunk", type=Path, nargs=3, required=True)
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--mask-thresh", type=float, default=0.5)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()

    import cv2
    import onnxruntime as ort

    ann = json.loads((a.coco / "annotations" / "instances_val2017.json").read_text())
    im = next(i for i in ann["images"] if i["id"] == a.image_id)
    bgr = cv2.imread(str(a.coco / "val2017" / im["file_name"]), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("cannot read image")
    lb, geo = letterbox(bgr, a.size)
    x = np.ascontiguousarray(
        np.transpose(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None])

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "input.bin").write_bytes(x.astype(np.float16).tobytes())
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(a.seg), so, providers=["CPUExecutionProvider"])
    out0, out1 = sess.run(None, {sess.get_inputs()[0].name: x})
    out0 = out0[0]                                   # [4+nc+nm, A]
    proto = out1[0]                                  # [nm, ph, pw]
    nm, ph, pw = proto.shape
    nc = out0.shape[0] - 4 - nm
    boxes, scores, coeff = out0[:4], out0[4:4 + nc], out0[4 + nc:]
    (a.out_dir / "proto.bin").write_bytes(proto.astype(np.float16).tobytes())
    (a.out_dir / "coeff.bin").write_bytes(np.ascontiguousarray(coeff).astype(np.float16).tobytes())
    (a.out_dir / "raw.bin").write_bytes(np.ascontiguousarray(out0).astype(np.float16).tobytes())

    for name, path in zip(("p3", "p4", "p5"), a.trunk):
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        t = s.run(None, {s.get_inputs()[0].name: x})[0][0]
        (a.out_dir / f"{name}.bin").write_bytes(t.astype(np.float16).tobytes())
        print(f"  {name} {t.shape}")

    dets = reference_detections(out0, proto, a.size, a.conf, a.iou, a.mask_thresh)
    (a.out_dir / "reference_seg.json").write_text(json.dumps(dets))
    meta = {"image_id": a.image_id, "file_name": im["file_name"], "size": a.size,
            "nm": nm, "nc": nc, "proto": [nm, ph, pw], "anchors": int(out0.shape[1]),
            "cls_sigmoid_in_graph": True, "n_ref": len(dets), **geo}
    (a.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] {a.out_dir}: input.bin, proto.bin, coeff.bin, raw.bin, p3/p4/p5.bin, "
          f"reference_seg.json ({len(dets)} detections)")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
