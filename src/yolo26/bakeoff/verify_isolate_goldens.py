#!/usr/bin/env python3
"""Verify the isolate goldens against ORT, so a bad golden cannot masquerade as a hardware fault.

Phase I found that some isolate probes fail on the NPU under *every* input atom width. Before
calling that a hardware limit, the golden itself has to be checked: each isolate's golden was
produced by feeding the *previous* stage's golden, so one wrong link poisons everything downstream.

Recomputes each graph in ORT from its declared input and compares to the stored golden. Inputs are
rounded to FP16 first, because that is what the board actually receives.

Usage (on the GPU box, flat working dir):
    python verify_isolate_goldens.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def unatom(x: np.ndarray, C: int, H: int, W: int, A: int) -> np.ndarray:
    """[C/A,H,W,A] -> [C,H,W]. The final reshape is required: transpose alone leaves [C/A,A,H,W]."""
    y = np.ascontiguousarray(x.reshape(C // A, H, W, A).transpose(0, 3, 1, 2).reshape(C, H, W))
    assert y.shape == (C, H, W), y.shape
    return y


def cos(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    n = min(a.size, b.size)
    a = a[:n].astype(np.float64).ravel(); b = b[:n].astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return float("nan"), float("nan")
    return float(a @ b / (na * nb)), float(np.abs(a - b).max())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("."))
    p.add_argument("--write-fixed", action="store_true",
                   help="write <name>_fixed.bin recomputed from the corrected upstream chain")
    a = p.parse_args()
    import onnxruntime as ort

    d = a.dir
    C, H, W = 64, 52, 52
    chain = unatom(np.fromfile(d / "chain_a4in.bin", dtype=np.float16), C, H, W, 4)
    chain = chain.astype(np.float32)[None]

    def fp16(x):  # what the board actually receives
        return x.astype(np.float16).astype(np.float32)

    def load(name):
        return fp16(np.fromfile(d / name, dtype=np.float16).reshape(1, C, H, W))

    # (graph, input array, stored golden)
    cases = [
        ("k1_c64.onnx", chain, "k1_c64_gold.bin"),
        ("k3_c64.onnx", chain, "k3_c64_gold.bin"),
        ("chain3_c64_hw52.onnx", chain, "chain3_c64_hw52_gold.bin"),
        ("st0.onnx", chain, "st0_gold.bin"),
        ("st1.onnx", load("st0_gold.bin"), "st1_gold.bin"),
        ("st2.onnx", load("st1_gold.bin"), "st2_gold.bin"),
    ]
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    print(f"{'graph':26s} {'out shape':>18s} {'cosine':>12s} {'max_abs':>10s}  golden")
    bad = []
    for graph, x, gold_name in cases:
        gp = d / graph
        if not gp.is_file():
            print(f"{graph:26s}  MISSING")
            continue
        s = ort.InferenceSession(str(gp), so, providers=["CPUExecutionProvider"])
        y = s.run(None, {s.get_inputs()[0].name: x})[0]
        g = np.fromfile(d / gold_name, dtype=np.float16)
        c, mx = cos(y, g)
        ok = np.isfinite(c) and (1.0 - c) < 1e-3
        if not ok:
            bad.append(graph)
        print(f"{graph:26s} {str(y.shape):>18s} {c:12.8f} {mx:10.4f}  "
              f"{'OK' if ok else 'MISMATCH'}")
    print()
    if bad:
        print("GOLDEN CHAIN BROKEN at:", ", ".join(bad))
        print("  -> downstream isolates fed these goldens are not valid tests.")
    else:
        print("All isolate goldens reproduce in ORT from their declared inputs.")

    if a.write_fixed:
        # Rebuild the chain from the verified head, so each stage is fed the CORRECT upstream
        # output rather than a stale file. st0's golden verified OK, so it anchors the chain.
        print("\nrebuilding chain from the verified st0 golden:")
        x = load("st0_gold.bin")
        for stage in ("st1", "st2"):
            s = ort.InferenceSession(str(d / f"{stage}.onnx"), so,
                                     providers=["CPUExecutionProvider"])
            y = s.run(None, {s.get_inputs()[0].name: x})[0]
            out = d / f"{stage}_gold_fixed.bin"
            out.write_bytes(y.astype(np.float16).tobytes())
            old = np.fromfile(d / f"{stage}_gold.bin", dtype=np.float16)
            c, _ = cos(y, old)
            print(f"  {out.name}: vs stale golden cosine {c:.8f}")
            x = fp16(y)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
