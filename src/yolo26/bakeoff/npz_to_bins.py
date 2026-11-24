#!/usr/bin/env python3
"""Bridge the Phase A golden (.npz) and the simulator/runtime raw-tensor world (.bin).

`eswin-sim --input/--output` and the board runtime speak raw little-endian tensors, while the
golden is an .npz of named arrays. This converts one image's slice of the golden into FP16 bins in
**graph output order**, and can compare produced bins back against the golden with the project's
differential metrics.

Output order matters: it must match the loadable's `*.ofmap_order.txt`, which follows the ONNX
graph's output list. Getting it wrong silently compares P4 against P5.

Usage:
    # export
    python npz_to_bins.py export --npz golden.npz --index 0 --out-dir bins/
    # compare simulator output back to golden
    python npz_to_bins.py compare --npz golden.npz --index 0 --bins bins/o0.bin,bins/o1.bin,bins/o2.bin
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def golden_keys(z, index: int, onnx_path: Path | None = None):
    """Return the input key and the output keys IN GRAPH ORDER.

    The golden may contain extra intermediate outputs (make_golden --intermediates). Those are not
    loadable outputs, and sorting all keys alphabetically would silently compare P4 against P5.
    When --onnx is given, the compiled graph's own output list is authoritative.
    """
    pre = f"img{index:03d}_"
    inp = pre + "input"
    if inp not in z.files:
        raise SystemExit(f"{inp} not in npz")
    if onnx_path is not None:
        import onnx
        m = onnx.load(str(onnx_path))
        outs = []
        for o in m.graph.output:
            k = pre + "out_" + o.name
            if k not in z.files:
                raise SystemExit(f"golden has no array for graph output '{o.name}' ({k})")
            outs.append(k)
        return inp, outs
    outs = sorted(k for k in z.files if k.startswith(pre + "out_"))
    return inp, outs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export")
    e.add_argument("--npz", type=Path, required=True)
    e.add_argument("--index", type=int, default=0)
    e.add_argument("--out-dir", type=Path, required=True)
    e.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    e.add_argument("--in-atom", type=int, default=0,
                   help="Write the INPUT in contiguous channel-atom layout [C/A,H,W,A] instead of "
                        "NCHW. THIS IS THE FIX for multi-channel conv inputs: with --in-atom 4 the "
                        "dense convs reach cosine 0.99999992 (distance ~8e-8) against the golden, "
                        "versus 0.17-0.44 with an NCHW input. Output is then plain NCHW. "
                        "C=3 image inputs stay NCHW (below the atom width).")
    e.add_argument("--onnx", type=Path, default=None,
                   help="compiled graph; its output list defines which arrays and what order")

    c = sub.add_parser("compare")
    c.add_argument("--npz", type=Path, required=True)
    c.add_argument("--index", type=int, default=0)
    c.add_argument("--bins", required=True, help="comma-separated produced bins, in graph order")
    c.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    c.add_argument("--onnx", type=Path, default=None)
    c.add_argument("--atom", type=int, default=0,
                   help="NVDLA channel-atom width. The NPU writes [C/atom,H,W,atom]; pass e.g. 16 "
                        "for FP16 to transpose it back to NCHW before comparing. Measured: atom=16 "
                        "turns P3 cosine 0.264 into 0.998 (FINDINGS §55).")
    c.add_argument("--out", type=Path, default=None)

    args = p.parse_args()
    z = np.load(args.npz)
    inp, outs = golden_keys(z, args.index, getattr(args, "onnx", None))

    if args.cmd == "export":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        dt = np.dtype(args.dtype)
        x = z[inp]
        if args.in_atom:
            if x.ndim != 4 or x.shape[0] != 1:
                raise SystemExit(f"--in-atom needs 1,C,H,W, got {x.shape}")
            _, C, H, Wd = x.shape
            A = args.in_atom
            if C % A:
                raise SystemExit(f"C={C} not divisible by --in-atom {A}")
            x = np.ascontiguousarray(x[0].reshape(C // A, A, H, Wd).transpose(0, 2, 3, 1))
        x = x.astype(dt)
        (args.out_dir / "input.bin").write_bytes(x.tobytes())
        names = []
        for i, k in enumerate(outs):
            a = z[k].astype(dt)
            fn = args.out_dir / f"o{i}.bin"
            fn.write_bytes(a.tobytes())
            names.append({"bin": str(fn), "golden_key": k, "shape": list(a.shape)})
        (args.out_dir / "layout.json").write_text(json.dumps(
            {"input": str(args.out_dir / "input.bin"), "input_shape": list(x.shape),
             "dtype": args.dtype, "outputs": names}, indent=2))
        print(f"[out] {args.out_dir}: input {list(x.shape)} + {len(names)} outputs, {args.dtype}")
        for n in names:
            print(f"  {n['bin']}  {n['shape']}  <- {n['golden_key']}")
        return 0

    bins = [Path(s) for s in args.bins.split(",")]
    if len(bins) != len(outs):
        raise SystemExit(f"{len(bins)} bins for {len(outs)} golden outputs")
    dt = np.dtype(args.dtype)
    rows, worst = {}, 1.0
    for b, k in zip(bins, outs):
        ref = z[k].astype(np.float64).ravel()
        got = np.frombuffer(b.read_bytes(), dtype=dt).astype(np.float64)
        if got.size != ref.size:
            raise SystemExit(f"{b}: {got.size} elements vs golden {ref.size}")
        if args.atom:
            shape = z[k].shape
            if len(shape) != 4 or shape[0] != 1:
                raise SystemExit(f"--atom needs a 1,C,H,W golden array, got {shape}")
            _, C, H, Wd = shape
            if C % args.atom:
                raise SystemExit(f"C={C} not divisible by atom {args.atom}")
            got = (got.reshape(C // args.atom, H, Wd, args.atom)
                      .transpose(0, 3, 1, 2).reshape(-1))
        got = got.ravel()
        nr, ng = np.linalg.norm(ref), np.linalg.norm(got)
        cos = float(np.dot(ref, got) / (nr * ng)) if nr > 0 and ng > 0 else 0.0
        err = ref - got
        mse = float(np.mean(err ** 2))
        sig = float(np.mean(ref ** 2))
        snr = float(10 * np.log10(sig / mse)) if mse > 0 and sig > 0 else float("inf")
        rows[k] = {"cosine": cos, "snr_db": snr, "nmse": mse / sig if sig else 0.0,
                   "max_abs": float(np.max(np.abs(err))),
                   "finite": bool(np.isfinite(got).all()), "n": int(ref.size)}
        worst = min(worst, cos)
        print(f"  {k:52s} cos={cos:.8f} snr={snr:6.2f}dB max_abs={rows[k]['max_abs']:.4g}")
    print(f"worst cosine {worst:.10f}")
    if args.out:
        args.out.write_text(json.dumps({"worst_cosine": worst, "arrays": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
