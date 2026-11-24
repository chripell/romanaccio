#!/usr/bin/env python3
"""Compare two .npz array sets: cosine, SNR(dB), NMSE, max-abs — the project's differential metrics.

Used for two different jobs:
  * **Phase A gate**: regenerate the golden in a *separate process* and require it to be
    bit-identical. In-process determinism is weaker; reduction order can differ across sessions.
  * **Phase C/D gate**: compare NPU output against the FP32 golden.

`--require-identical` turns it into a hard gate (exit 1 on any difference) rather than a report.
Non-finite values are always reported as a failure, never silently treated as "no movement" —
that exact NaN blindness once made a broken gate look green.

Usage:
    python compare_arrays.py --a golden.npz --b golden_run2.npz --require-identical
    python compare_arrays.py --a golden.npz --b npu_dump.npz --match out_
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    identical = bool(np.array_equal(a, b))
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else (1.0 if identical else 0.0)
    err = a - b
    mse = float(np.mean(err ** 2))
    sig = float(np.mean(a ** 2))
    nmse = mse / sig if sig > 0 else 0.0
    snr = float(10.0 * np.log10(sig / mse)) if mse > 0 and sig > 0 else float("inf")
    return {"identical": identical, "finite": finite, "cosine": cos, "snr_db": snr,
            "nmse": nmse, "max_abs": float(np.max(np.abs(err))) if err.size else 0.0,
            "n": int(a.size)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--match", default="", help="only compare keys containing this substring")
    p.add_argument("--require-identical", action="store_true")
    p.add_argument("--min-cosine", type=float, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    A, B = np.load(args.a), np.load(args.b)
    ka = {k for k in A.files if args.match in k}
    kb = {k for k in B.files if args.match in k}
    only_a, only_b = sorted(ka - kb), sorted(kb - ka)
    common = sorted(ka & kb)
    if not common:
        raise SystemExit("no common arrays to compare")

    rows, failures = {}, []
    for k in common:
        a, b = A[k], B[k]
        if a.shape != b.shape:
            failures.append(f"{k}: shape {a.shape} vs {b.shape}")
            rows[k] = {"shape_mismatch": [list(a.shape), list(b.shape)]}
            continue
        m = metrics(a, b)
        rows[k] = m
        if not m["finite"]:
            failures.append(f"{k}: non-finite values")
        if args.require_identical and not m["identical"]:
            failures.append(f"{k}: not bit-identical (max_abs {m['max_abs']:.6g})")
        if args.min_cosine is not None and m["cosine"] < args.min_cosine:
            failures.append(f"{k}: cosine {m['cosine']:.8f} < {args.min_cosine}")

    worst = min((r.get("cosine", 1.0) for r in rows.values()), default=1.0)
    n_ident = sum(1 for r in rows.values() if r.get("identical"))
    summary = {"a": str(args.a), "b": str(args.b), "compared": len(common),
               "bit_identical": n_ident, "worst_cosine": worst,
               "only_in_a": only_a, "only_in_b": only_b, "failures": failures}
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "arrays": rows}, indent=2))

    print(f"compared {len(common)} arrays | bit-identical {n_ident}/{len(common)} | "
          f"worst cosine {worst:.10f}")
    if only_a or only_b:
        print(f"  keys only in a: {len(only_a)}, only in b: {len(only_b)}")
    if not args.require_identical:
        show = sorted(rows.items(), key=lambda kv: kv[1].get("cosine", 1.0))[:5]
        for k, r in show:
            if "cosine" in r:
                print(f"  {k:52s} cos={r['cosine']:.8f} snr={r['snr_db']:.2f}dB "
                      f"max_abs={r['max_abs']:.4g}")
    if failures:
        print(f"FAIL ({len(failures)}):")
        for f in failures[:10]:
            print(f"  {f}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
