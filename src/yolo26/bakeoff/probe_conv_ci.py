#!/usr/bin/env python3
"""Does a *synthetic* conv degrade with input-channel count, or only the real head branches?

Phase M isolated a Ci-dependent accuracy loss on the real head (Ci=64 exact, Ci=128/256 not).
This runs single-Conv random-weight graphs at Ci=128/256/512 that already exist, to separate
"large Ci is intrinsically lossy" from "large Ci plus real weight/activation statistics".

The input files here are plain NCHW, so `in_atom A` stages them exactly once.

Usage (board): python3 probe_conv_ci.py
"""
from __future__ import annotations
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np

CASES = [
    ("bigci128_co256_hw13", "big128_13", 128, 13, 256),
    ("bigci256_co256_hw13", "big256_13", 256, 13, 256),
    ("bigci512_co256_hw13", "big512_13", 512, 13, 256),
    ("bigci512_co64_hw52", "big512_52", 512, 52, 64),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path.home() / "vision_work")
    p.add_argument("--atoms", type=int, nargs="+", default=[0, 4, 16])
    a = p.parse_args()
    w = a.work
    for model, tag, C, HW, Co in CASES:
        gf = w / f"{tag}_gold.bin"
        inf = w / f"{tag}_in.bin"
        if not gf.is_file() or not inf.is_file():
            print(f"{model}: missing input/golden, skipped")
            continue
        g = np.fromfile(gf, dtype=np.float16).astype(np.float64)
        for A in a.atoms:
            if A and C % A:
                continue
            with tempfile.TemporaryDirectory() as td:
                td = Path(td); (td / "D").mkdir()
                (td / "m.txt").write_text(
                    f"in_atom {A}\ninput {inf} {C} {HW} {HW}\n"
                    f"out o {model}_npu_b1.model {Co} {HW} {HW}\n")
                r = subprocess.run([str(w / "vision_session"), str(td / "m.txt"),
                                    "--out-dir", str(td / "D")], cwd=str(w),
                                   env={"LD_LIBRARY_PATH": str(w), "PATH": "/usr/bin:/bin"},
                                   capture_output=True, text=True, timeout=180)
                f = td / "D" / "o.bin"
                if r.returncode != 0 or not f.is_file():
                    print(f"Ci={C:3d} HW={HW} atom {A:2d}  RUN FAILED")
                    continue
                d = np.fromfile(f, dtype=np.float16).astype(np.float64)
                n = min(d.size, g.size); d = d[:n]; gg = g[:n]
                rel = np.linalg.norm(d - gg) / np.linalg.norm(gg)
                print(f"Ci={C:3d} Co={Co:3d} HW={HW} atom {A:2d}  "
                      f"cos {d@gg/(np.linalg.norm(d)*np.linalg.norm(gg)):.8f}  "
                      f"max_abs {np.abs(d-gg).max():8.4f}  rel_l2 {rel:.5f}  "
                      f"{'PASS' if rel < 0.01 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
