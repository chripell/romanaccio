#!/usr/bin/env python3
"""Score board detections against the FP32 reference on the same COCO subset, with real mAP.

Two things this gets right that silently ruin mAP if wrong:
  * **Category ids.** The board emits 0-based class indices; COCO ids are non-contiguous. Both sets
    are mapped through `subset.json`'s `class_to_category`.
  * **Letterbox undo.** Detections are in network pixels. They must be un-padded and un-scaled to
    original image pixels before COCOeval, using the per-image geometry recorded at prep time.

The reference detections are already in original pixels (prep did the undo), so they are NOT
transformed again — asymmetry that is easy to get wrong.

Usage:
    python score_map.py --coco ~/data --subset subset --board-det det --out map_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(gt_json: Path, dets: list, image_ids: list, label: str) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io, tempfile

    full = json.loads(gt_json.read_text())
    keep = set(image_ids)
    sub = {"images": [i for i in full["images"] if i["id"] in keep],
           "annotations": [a for a in full["annotations"] if a["image_id"] in keep],
           "categories": full["categories"]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(sub, tf)
        gt_path = tf.name
    coco = COCO(gt_path)
    if not dets:
        return {"label": label, "n_det": 0, "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0}
    dt = coco.loadRes(dets)
    ev = COCOeval(coco, dt, "bbox")
    ev.params.imgIds = image_ids
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    st = ev.stats
    return {"label": label, "n_det": len(dets), "mAP": float(st[0]), "mAP50": float(st[1]),
            "mAP75": float(st[2]), "mAP_small": float(st[3]), "mAP_medium": float(st[4]),
            "mAP_large": float(st[5]), "summary": buf.getvalue()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--subset", type=Path, required=True)
    p.add_argument("--board-det", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("map_report.json"))
    p.add_argument("--ref-iou", type=float, default=0.65,
                   help="class-wise NMS iou applied to the reference set, matching the board")
    args = p.parse_args()

    meta = json.loads((args.subset / "subset.json").read_text())
    cls2cat = meta["class_to_category"]
    geo = {im["id"]: im for im in meta["images"]}
    ids = sorted(geo)

    board = []
    missing = []
    for iid in ids:
        f = args.board_det / f"{iid}.json"
        if not f.is_file():
            missing.append(iid); continue
        g = geo[iid]
        for d in json.loads(f.read_text()):
            x, y, w, h = d["bbox"]
            board.append({"image_id": iid,
                          "category_id": cls2cat[int(d["category_id"])],
                          "bbox": [(x - g["pad_left"]) / g["ratio"],
                                   (y - g["pad_top"]) / g["ratio"],
                                   w / g["ratio"], h / g["ratio"]],
                          "score": d["score"]})
    ref = json.loads((args.subset / "reference_detections.json").read_text())
    # The reference set is raw anchors above a low threshold, with NO NMS. COCOeval caps at 100
    # detections/image, so thousands of duplicate boxes crowd out true positives and depress its
    # mAP -- which made the board look 11.5 points BETTER than its own FP32 reference, an impossible
    # direction. Apply the same class-wise greedy NMS the board uses, per image.
    def nms(dets, iou_thr):
        by = {}
        for d in dets:
            by.setdefault((d["image_id"], d["category_id"]), []).append(d)
        out = []
        for group in by.values():
            group.sort(key=lambda d: -d["score"])
            kept = []
            for d in group:
                x, y, w, h = d["bbox"]
                dup = False
                for k in kept:
                    kx, ky, kw, kh = k["bbox"]
                    ix = max(0.0, min(x + w, kx + kw) - max(x, kx))
                    iy = max(0.0, min(y + h, ky + kh) - max(y, ky))
                    inter = ix * iy
                    union = w * h + kw * kh - inter
                    if union > 0 and inter / union > iou_thr:
                        dup = True; break
                if not dup:
                    kept.append(d)
            out.extend(kept)
        return out
    ref_raw = len(ref)
    ref = nms(ref, args.ref_iou)
    print(f"reference NMS @iou {args.ref_iou}: {ref_raw} -> {len(ref)} detections")

    gt = args.coco / "annotations" / "instances_val2017.json"
    r_board = evaluate(gt, board, ids, "board (NPU trunk + CPU head, FP16)")
    r_ref = evaluate(gt, ref, ids, "reference (FP32 ONNX, same inputs)")

    drop = r_ref["mAP"] - r_board["mAP"]
    report = {"n_images": len(ids), "missing_images": missing,
              "board": r_board, "reference": r_ref, "mAP_drop": drop,
              "gate_drop_lt_1.0": drop < 1.0}
    args.out.write_text(json.dumps(report, indent=2))
    print(f"images={len(ids)} missing={len(missing)}")
    for r in (r_ref, r_board):
        print(f"  {r['label']:44s} mAP={r['mAP']*100:6.2f}  mAP50={r['mAP50']*100:6.2f}  "
              f"mAP75={r['mAP75']*100:6.2f}  n_det={r['n_det']}")
    print(f"mAP drop = {drop*100:.3f} points -> gate(<1.0): "
          f"{'PASS' if drop < 0.01 else 'FAIL'}")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
