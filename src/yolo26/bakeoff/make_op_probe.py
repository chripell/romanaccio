#!/usr/bin/env python3
"""Build minimal graphs that insert ONE non-conv op into a conv chain.

Chains of plain convs (with SiLU, up to 4 deep) are numerically correct on this NPU
(FINDINGS §55.14), so the trunk's remaining P4/P5 failure is narrowed by elimination to the ops
those chains lack. This builds one-op probes for exactly those: Concat, Resize (up/down), MaxPool,
Split. Each keeps a conv on either side so the op is exercised in a realistic hand-off, and each is
small enough that a failure localises to that op rather than to a 167-node model.

Input staging follows the solved convention: contiguous [C/4,H,W,4] (`npz_to_bins.py --in-atom 4`),
output read as plain NCHW.

Usage:
    python make_op_probe.py --op concat --channels 64 --hw 52 --out-dir .
    python make_op_probe.py --op resize_up --channels 64 --hw 26 --out-dir .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OPS = ("concat", "resize_up", "resize_down", "maxpool", "split")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--op", choices=OPS, required=True)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--hw", type=int, default=52, help="input spatial size")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out-dir", type=Path, default=Path("."))
    args = p.parse_args()

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    C, H, W = args.channels, args.hw, args.hw
    rng = np.random.default_rng(args.seed)
    nodes, inits = [], []

    def conv(inp: str, out: str, ci: int, co: int, name: str):
        w = (rng.standard_normal((co, ci, 3, 3)) * 0.05).astype(np.float32)
        inits.append(numpy_helper.from_array(w, name=name + "_w"))
        nodes.append(helper.make_node("Conv", [inp, name + "_w"], [out], kernel_shape=[3, 3],
                                      strides=[1, 1], pads=[1, 1, 1, 1], name=name))

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, W])
    oh, ow, oc = H, W, C

    if args.op == "concat":
        # x -> conv_a ; concat(x, conv_a) -> 2C -> conv_b -> C   (YOLO-style residual concat)
        conv("x", "ca", C, C, "conv_a")
        nodes.append(helper.make_node("Concat", ["x", "ca"], ["cat"], axis=1, name="concat"))
        conv("cat", "y", 2 * C, C, "conv_b")
    elif args.op in ("resize_up", "resize_down"):
        f = 2.0 if args.op == "resize_up" else 0.5
        inits.append(numpy_helper.from_array(
            np.array([1, 1, f, f], dtype=np.float32), name="scales"))
        nodes.append(helper.make_node("Resize", ["x", "", "scales"], ["rs"], mode="nearest",
                                      nearest_mode="floor",
                                      coordinate_transformation_mode="asymmetric", name="resize"))
        oh, ow = int(H * f), int(W * f)
        conv("rs", "y", C, C, "conv_after")
    elif args.op == "maxpool":
        nodes.append(helper.make_node("MaxPool", ["x"], ["mp"], kernel_shape=[3, 3],
                                      strides=[1, 1], pads=[1, 1, 1, 1], name="maxpool"))
        conv("mp", "y", C, C, "conv_after")
    elif args.op == "split":
        half = C // 2
        inits.append(numpy_helper.from_array(np.array([half, half], dtype=np.int64), name="sp"))
        nodes.append(helper.make_node("Split", ["x", "sp"], ["s0", "s1"], axis=1, name="split"))
        nodes.append(helper.make_node("Concat", ["s0", "s1"], ["sj"], axis=1, name="rejoin"))
        conv("sj", "y", C, C, "conv_after")

    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, oc, oh, ow])
    g = helper.make_graph(nodes, f"op_{args.op}", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"op_{args.op}_c{C}_hw{H}"
    path = args.out_dir / f"{stem}.onnx"
    onnx.save(m, str(path))
    meta = {"onnx": str(path), "op": args.op, "in_shape": [1, C, H, W],
            "out_shape": [1, oc, oh, ow], "in_bytes": C * H * W * 2,
            "out_bytes": oc * oh * ow * 2, "seed": args.seed}
    (args.out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] {path}")
    print(f"      in {[1,C,H,W]} ({meta['in_bytes']} B)  out {[1,oc,oh,ow]} ({meta['out_bytes']} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
