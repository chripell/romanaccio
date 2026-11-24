#!/usr/bin/env python3
"""Run the bisected Ci=128 branch stages on the NPU, each fed its OWN correct input.

Every stage's golden is ORT on that stage's correct input, so a stage's error is its own and does
not inherit an upstream one. `p01` is stages 0+1 fused, which tests fusion directly.

Usage (board): python3 run_stage_bisect.py
"""
from __future__ import annotations
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np

# tag, in_C, out_C, HW, atoms to try (s2 is a 1x1 conv)
CASES = [("c31_s0", 128, 80, 26, [0, 4, 16]),
         ("c31_s1", 80, 80, 26, [0, 4, 16]),
         ("c31_s2", 80, 80, 26, [0, 4, 16]),
         ("c31_p01", 128, 80, 26, [0, 4, 16])]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path.home() / "vision_work")
    a = p.parse_args()
    w = a.work
    for tag, Ci, Co, HW, atoms in CASES:
        g = np.fromfile(w / f"{tag}_gold.bin", dtype=np.float16).astype(np.float64)
        best = None
        for A in atoms:
            if A and Ci % A:
                continue
            with tempfile.TemporaryDirectory() as td:
                td = Path(td); (td / "D").mkdir()
                (td / "m.txt").write_text(
                    f"in_atom {A}\ninput {w/(tag+'_in.bin')} {Ci} {HW} {HW}\n"
                    f"out o {tag}_npu_b1.model {Co} {HW} {HW}\n")
                r = subprocess.run([str(w / "vision_session"), str(td / "m.txt"),
                                    "--out-dir", str(td / "D")], cwd=str(w),
                                   env={"LD_LIBRARY_PATH": str(w), "PATH": "/usr/bin:/bin"},
                                   capture_output=True, text=True, timeout=180)
                f = td / "D" / "o.bin"
                if r.returncode != 0 or not f.is_file():
                    print(f"{tag} atom {A:2d}  RUN FAILED")
                    continue
                d = np.fromfile(f, dtype=np.float16).astype(np.float64)
                n = min(d.size, g.size); d = d[:n]; gg = g[:n]
                rel = np.linalg.norm(d - gg) / np.linalg.norm(gg)
                mx = np.abs(d - gg).max()
                ok = rel < 0.01
                if best is None or rel < best[1]:
                    best = (A, rel)
                print(f"{tag:9s} Ci={Ci:3d} atom {A:2d}  max_abs {mx:8.4f}  "
                      f"rel_l2 {rel:.5f}  {'PASS' if ok else 'FAIL'}")
        if best:
            print(f"   -> best atom {best[0]} rel_l2 {best[1]:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
