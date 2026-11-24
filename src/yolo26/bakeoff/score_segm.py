#!/usr/bin/env python3
"""Score segmentation: board masks vs the FP32 reference, and mask mAP against COCO.

Masks arrive as COCO **uncompressed** RLE at proto resolution (104x104 for a 416 input), column
major. The letterbox undo happens here, once, identically for both sides -- doing it in the C++
for one side and in Python for the other would compare two different resamplings.

Two modes:
  --compare BOARD.json REF.json     per-instance mask IoU on one image (implementation check)
  --subset DIR --board-det DIR      mask mAP over a prepared COCO subset (accuracy gate)

The reference JSONs come from `make_seg_golden.py`, which applies the *same* mask procedure as the
C++ (sigmoid, crop to box in proto coords, threshold), so a disagreement is a pipeline difference
rather than a post-processing difference.

Usage:
    python score_segm.py --compare board.json segG2/reference_seg.json --meta segG2/meta.json
    python score_segm.py --coco ~/data --subset subset --board-det segdet --out segm_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# maskgeom.py lives one level up in the repo, but the GPU box runs these scripts from a flat
# working dir; accept either layout rather than assuming one.
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))
from maskgeom import decode_rle, to_original   # noqa: E402  (shared with the board server)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def box_iou(a, b) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def compare(board_path: Path, ref_path: Path, meta: dict) -> int:
    board = json.loads(board_path.read_text())
    ref = json.loads(ref_path.read_text())
    print(f"board {len(board)} instances, reference {len(ref)} instances")
    used, rows = set(), []
    for r in ref:
        best, bi = 0.0, -1
        for i, b in enumerate(board):
            if i in used or b["category_id"] != r["category_id"]:
                continue
            v = box_iou(b["bbox"], r["bbox"])
            if v > best:
                best, bi = v, i
        if bi < 0 or best < 0.5:
            rows.append((r["category_id"], r["score"], best, None))
            continue
        used.add(bi)
        mb = decode_rle(board[bi]["segmentation"])
        mr = decode_rle(r["segmentation"])
        rows.append((r["category_id"], r["score"], best, iou(mb, mr)))
    ok = True
    for cls, sc, biou, miou in rows:
        if miou is None:
            print(f"  cls {cls:2d} score {sc:.3f}  UNMATCHED (best box IoU {biou:.3f})")
            ok = False
        else:
            good = miou > 0.90
            ok &= good
            print(f"  cls {cls:2d} score {sc:.3f}  box IoU {biou:.4f}  mask IoU {miou:.4f}  "
                  f"{'PASS' if good else 'FAIL'}")
    unmatched_board = len(board) - len(used)
    if unmatched_board:
        print(f"  {unmatched_board} board instance(s) with no reference match")
        ok = False
    print("mask agreement:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def evaluate(gt_json: Path, dets: list, ids: list, label: str) -> dict:
    import contextlib, io, tempfile
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    full = json.loads(gt_json.read_text())
    keep = set(ids)
    sub = {"images": [i for i in full["images"] if i["id"] in keep],
           "annotations": [a for a in full["annotations"] if a["image_id"] in keep],
           "categories": full["categories"]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(sub, tf); gt = tf.name
    coco = COCO(gt)
    if not dets:
        return {"label": label, "n": 0, "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0}
    dt = coco.loadRes(dets)
    ev = COCOeval(coco, dt, "segm")
    ev.params.imgIds = ids
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    st = ev.stats
    return {"label": label, "n": len(dets), "mAP": float(st[0]), "mAP50": float(st[1]),
            "mAP75": float(st[2]), "summary": buf.getvalue()}


def subset_score(coco_dir: Path, subset: Path, board_dir: Path, out: Path) -> int:
    from pycocotools import mask as mask_utils
    meta = json.loads((subset / "subset.json").read_text())
    cls2cat = meta["class_to_category"]
    geo = {im["id"]: im for im in meta["images"]}
    ids = sorted(geo)
    size = meta["size"]
    board, missing = [], []
    for iid in ids:
        f = board_dir / f"{iid}.json"
        if not f.is_file():
            missing.append(iid); continue
        g = geo[iid]
        for d in json.loads(f.read_text()):
            if "segmentation" not in d:
                continue
            m = to_original(decode_rle(d["segmentation"]), g, size)
            x, y, w, h = d["bbox"]
            board.append({"image_id": iid, "category_id": cls2cat[int(d["category_id"])],
                          "bbox": [(x - g["pad_left"]) / g["ratio"],
                                   (y - g["pad_top"]) / g["ratio"],
                                   w / g["ratio"], h / g["ratio"]],
                          "score": d["score"],
                          "segmentation": mask_utils.encode(
                              np.asfortranarray(m))})
    ref_raw = json.loads((subset / "reference_seg.json").read_text())
    ref = []
    for d in ref_raw:
        g = geo[d["image_id"]]
        m = to_original(decode_rle(d["segmentation"]), g, size)
        x, y, w, h = d["bbox"]
        ref.append({"image_id": d["image_id"], "category_id": cls2cat[int(d["category_id"])],
                    "bbox": [(x - g["pad_left"]) / g["ratio"],
                             (y - g["pad_top"]) / g["ratio"], w / g["ratio"], h / g["ratio"]],
                    "score": d["score"],
                    "segmentation": mask_utils.encode(np.asfortranarray(m))})
    for d in board + ref:
        d["segmentation"]["counts"] = d["segmentation"]["counts"].decode()
    gt = coco_dir / "annotations" / "instances_val2017.json"
    rb = evaluate(gt, board, ids, "board (NPU trunk + CPU head/proto)")
    rr = evaluate(gt, ref, ids, "reference (FP32 ONNX, same inputs)")
    drop = rr["mAP"] - rb["mAP"]
    rep = {"n_images": len(ids), "missing_images": missing, "board": rb, "reference": rr,
           "mask_mAP_drop": drop, "gate_drop_lt_1.5": drop < 0.015}
    out.write_text(json.dumps(rep, indent=2))
    print(f"images={len(ids)} missing={len(missing)}")
    for r in (rr, rb):
        print(f"  {r['label']:42s} mask mAP={r['mAP']*100:6.2f}  mAP50={r['mAP50']*100:6.2f}  "
              f"mAP75={r['mAP75']*100:6.2f}  n={r['n']}")
    print(f"mask mAP drop = {drop*100:.3f} points -> gate(<1.5): "
          f"{'PASS' if drop < 0.015 else 'FAIL'}")
    print(f"[out] {out}")
    return 0 if drop < 0.015 else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compare", nargs=2, type=Path, metavar=("BOARD", "REF"))
    p.add_argument("--meta", type=Path)
    p.add_argument("--coco", type=Path)
    p.add_argument("--subset", type=Path)
    p.add_argument("--board-det", type=Path)
    p.add_argument("--out", type=Path, default=Path("segm_report.json"))
    a = p.parse_args()
    if a.compare:
        meta = json.loads(a.meta.read_text()) if a.meta else {}
        return compare(a.compare[0], a.compare[1], meta)
    if a.coco and a.subset and a.board_det:
        return subset_score(a.coco, a.subset, a.board_det, a.out)
    raise SystemExit("use --compare BOARD REF [--meta M] or --coco/--subset/--board-det")


if __name__ == "__main__":
    raise SystemExit(main())
