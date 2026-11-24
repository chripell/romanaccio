#!/usr/bin/env python3
"""Verify the split-rescale head: trunk -> s0 -> s1(scaled, host x16+SiLU) -> s2, per branch.

FINDINGS §71-§74: four middle 3x3 stages lose FP16 precision at trained weight magnitude; scaling
weights by 1/16 makes the conv exact, and the rescale must sit BETWEEN conv and activation. This
runs the whole branch on the NPU with that design and compares:

  * the corrected middle-stage output vs the ORIGINAL (unscaled) stage golden  -> proves f2h,
    the rescale and the SiLU are right, not just self-consistent
  * the final branch output vs the original branch golden                      -> proves the
    assembled branch is numerically usable

Usage (board): python3 verify_rescaled_head.py
"""
from __future__ import annotations
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np

# tag, trunk out name, trunk model, trunk C/HW, stage C/HW, branch golden
BR = [
    ("b21", "p4", "only_p4_npu_b1.model", 128, 26, 64, 26, "br_cv2.1"),
    ("c31", "p4", "only_p4_npu_b1.model", 128, 26, 80, 26, "br_cv3.1"),
    ("b22", "p5", "only_p5_npu_b1.model", 256, 13, 64, 13, "br_cv2.2"),
    ("b32", "p5", "only_p5_npu_b1.model", 256, 13, 80, 13, "br_cv3.2"),
]


def rel(d, g):
    n = min(d.size, g.size)
    d = d[:n].astype(np.float64); g = g[:n].astype(np.float64)
    return float(np.linalg.norm(d - g) / np.linalg.norm(g)), float(np.abs(d - g).max())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path.home() / "vision_work")
    p.add_argument("--scale", type=float, default=16.0)
    a = p.parse_args()
    w = a.work
    fails = []
    for tag, tn, tm, tc, thw, sc, shw, bg in BR:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); (td / "D").mkdir()
            man = (f"in_atom 0\ninput {w/'m_in.bin'} 3 416 416\n"
                   f"out {tn} {tm} {tc} {thw} {thw}\n"
                   f"chain s0 {tag}_s0_npu_b1.model {sc} {shw} {shw} from {tn} atom 4\n"
                   f"chain s1 {tag}_sc_npu_b1.model {sc} {shw} {shw} from s0 atom 4 "
                   f"scale {a.scale:g} silu\n"
                   f"chain s2 {tag}_s2_npu_b1.model {sc} {shw} {shw} from s1 atom 16\n")
            (td / "m.txt").write_text(man)
            r = subprocess.run([str(w / "vision_session"), str(td / "m.txt"),
                                "--out-dir", str(td / "D")], cwd=str(w),
                               env={"LD_LIBRARY_PATH": str(w), "PATH": "/usr/bin:/bin"},
                               capture_output=True, text=True, timeout=240)
            if r.returncode != 0:
                print(f"{tag}: RUN FAILED\n{r.stdout[-600:]}")
                fails.append(tag); continue
            mid = np.fromfile(td / "D" / "s1.bin", dtype=np.float16)
            fin = np.fromfile(td / "D" / "s2.bin", dtype=np.float16)
            mg = np.fromfile(w / f"{tag}_s1_gold.bin", dtype=np.float16)
            # Compare the branch against ORT fed the ACTUAL NPU trunk map, not the golden-map
            # branch golden: the latter folds the trunk's own FP16 error into the head's score
            # (the §66 discipline). Fall back to brgold only if the same-input ref is absent.
            nref = w / f"nref_{bg}.bin"
            fg = np.fromfile(nref if nref.is_file() else w / "brgold" / f"{bg}_gold.bin",
                             dtype=np.float16)
            mr, mm = rel(mid, mg)
            fr, fm = rel(fin, fg)
            ok = mr < 0.01 and fr < 0.01
            if not ok:
                fails.append(tag)
            host = [l.strip() for l in r.stdout.splitlines() if "host x" in l]
            print(f"{tag} ({bg}): middle rel_l2 {mr:.6f} max {mm:.4f} | "
                  f"branch rel_l2 {fr:.6f} max {fm:.4f}  {'PASS' if ok else 'FAIL'}")
            for l in host:
                print(f"    {l}")
    print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
