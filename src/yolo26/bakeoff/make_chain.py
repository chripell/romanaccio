#!/usr/bin/env python3
"""Build an N-conv chain to test whether EsAAC's INTERNAL surfaces are laid out correctly.

The single-conv input convention is solved (FINDINGS §55.13): feed contiguous [C/4,H,W,4], read
NCHW, and dense convs reach distance ~8e-8. The full trunk still fails at P4/P5. A chain isolates
the difference: with two convs, the second one's input is an *internal* surface produced by the
compiler, not a buffer we stage. If the chain matches its golden, internal surfaces are fine and the
trunk's fault lies elsewhere; if it fails, the fault reproduces in 2 nodes instead of 167.

Usage:
    python make_chain.py --channels 64 --hw 52 --layers 2 --out-dir .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--hw", type=int, default=52)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--silu", action="store_true", help="insert Sigmoid+Mul between convs")
    p.add_argument("--last-1x1", action="store_true",
                   help="make the final conv 1x1 (no pad), matching the YOLO head branch "
                        "pattern 3x3,3x3,1x1 which fails on the NPU while all-3x3 passes")
    p.add_argument("--out-dir", type=Path, default=Path("."))
    args = p.parse_args()

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    C, H, W, L = args.channels, args.hw, args.hw, args.layers
    rng = np.random.default_rng(args.seed)
    shape = [1, C, H, W]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)
    nodes, inits = [], []
    cur = "x"
    for i in range(L):
        k = 1 if (args.last_1x1 and i == L - 1) else 3
        pad = k // 2
        w = (rng.standard_normal((C, C, k, k)) * 0.05).astype(np.float32)
        wn = f"w{i}"
        inits.append(numpy_helper.from_array(w, name=wn))
        out = f"c{i}"
        nodes.append(helper.make_node("Conv", [cur, wn], [out], kernel_shape=[k, k],
                                      strides=[1, 1], pads=[pad] * 4, name=f"conv{i}"))
        cur = out
        if args.silu and i < L - 1:
            nodes.append(helper.make_node("Sigmoid", [cur], [cur + "_s"], name=f"sig{i}"))
            nodes.append(helper.make_node("Mul", [cur, cur + "_s"], [cur + "_a"], name=f"mul{i}"))
            cur = cur + "_a"
    y = helper.make_tensor_value_info(cur, TensorProto.FLOAT, shape)
    g = helper.make_graph(nodes, f"chain{L}", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"chain{L}" + ("_silu" if args.silu else "") + ("_l1" if args.last_1x1 else "")
    path = args.out_dir / f"{tag}_c{C}_hw{H}.onnx"
    onnx.save(m, str(path))
    meta = {"onnx": str(path), "layers": L, "channels": C, "hw": H, "silu": args.silu,
            "seed": args.seed, "input": "x", "output": cur,
            "in_bytes": C * H * W * 2, "out_bytes": C * H * W * 2}
    (args.out_dir / f"{tag}_c{C}_hw{H}.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] {path}  {L} convs, C={C}, {H}x{W}, silu={args.silu}")
    print(f"      in/out bytes = {C*H*W*2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
