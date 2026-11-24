#!/usr/bin/env python3
"""Sweep the chained-input atom width per scale, scoring against ORT on the SAME NPU trunk map.

Phase M found the NPU head is exact at scale 0 (Ci=64) but degrades at scales 1/2 (Ci=128/256)
even though the staging path is identical. Scoring against ORT fed the *actual* NPU map removes
the trunk's own FP16 error from the comparison, so what remains is the head's error alone.

Usage (board): python3 sweep_chain_atom.py --atoms 4 8 16 32
"""
from __future__ import annotations
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np

SCALES = {1: (128, 26, "p4"), 2: (256, 13, "p5")}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path.home() / "vision_work")
    p.add_argument("--atoms", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--branch", default="cv3")
    a = p.parse_args()
    w = a.work
    for i, (C, HW, src) in SCALES.items():
        ref = np.fromfile(w / f"ref_{a.branch}_{i}.bin", dtype=np.float16).astype(np.float64)
        for A in a.atoms:
            if A and C % A:
                continue
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                (td / "D").mkdir()
                man = ("in_atom 0\ninput m_in.bin 3 416 416\n"
                       "out p3 only_p3_npu_b1.model 64 52 52\n"
                       "out p4 only_p4_npu_b1.model 128 26 26\n"
                       "out p5 only_p5_npu_b1.model 256 13 13\n"
                       f"chain t br_{a.branch}.{i}_npu_b1.model 80 {HW} {HW} "
                       f"from {src} atom {A}\n")
                (td / "m.txt").write_text(man)
                r = subprocess.run([str(w / "vision_session"), str(td / "m.txt"),
                                    "--out-dir", str(td / "D")], cwd=str(w),
                                   env={"LD_LIBRARY_PATH": str(w), "PATH": "/usr/bin:/bin"},
                                   capture_output=True, text=True, timeout=180)
                f = td / "D" / "t.bin"
                if r.returncode != 0 or not f.is_file():
                    print(f"scale {i} atom {A:2d}  RUN FAILED")
                    continue
                d = np.fromfile(f, dtype=np.float16).astype(np.float64)
                n = min(d.size, ref.size); d = d[:n]; g = ref[:n]
                cos = d @ g / (np.linalg.norm(d) * np.linalg.norm(g))
                rel = np.linalg.norm(d - g) / np.linalg.norm(g)
                print(f"scale {i} Ci={C:3d} atom {A:2d}  cos {cos:.8f}  "
                      f"max_abs {np.abs(d-g).max():8.4f}  rel_l2 {rel:.5f}  "
                      f"{'PASS' if rel < 0.01 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
