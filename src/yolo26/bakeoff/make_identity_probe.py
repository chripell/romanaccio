#!/usr/bin/env python3
"""Derive the NPU's multi-atom tensor mapping with an identity conv and unique input values.

Guessing layouts failed: six input layouts and 46,080 output layouts did not explain a C=64
standalone conv (FINDINGS §55.6-7). Instead of guessing, make the op transparent:

  * a 1x1 conv with weight = identity (w[c,c,0,0] = 1), stride 1, no pad, no bias
    => output[c,h,w] == input[c,h,w] mathematically.
  * input values are 0..N-1, which are EXACTLY representable in FP16 while N <= 2048.
    C=64, H=W=4 gives N=1024, so every position carries a unique tag.

Then output_flat[j] tells us which input position landed at j, and the permutation is read off
directly rather than searched for. If input and output use the same layout the dump equals the
input byte-for-byte; any difference IS the mapping.

Usage:
    python make_identity_probe.py --channels 64 --hw 4 --out-dir .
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
    p.add_argument("--hw", type=int, default=4)
    p.add_argument("--tag", choices=["index", "channel", "h", "w"], default="index",
                   help="what to encode in each input element. 'index' needs N<=2048 for FP16 "
                        "exactness; per-axis tags stay small so they work at real geometry. "
                        "Run channel/h/w separately and combine to recover the full mapping.")
    p.add_argument("--kernel", type=int, default=1, help="1 or 3; 3 uses a center-tap identity")
    p.add_argument("--weight-tag", choices=["co", "ci", "tap"], default=None,
                   help="instead of tagging activations, bake per-axis tags into the WEIGHTS and "
                        "read them back from the compiled blob with ModelReader. Derives EsAAC's "
                        "weight layout exactly, with no board run and no FP16 value collisions.")
    p.add_argument("--only-ci", type=int, default=None,
                   help="build a conv where EVERY output channel reads only input channel j "
                        "(w[:,j,1,1]=1). With a channel-tagged input the expected output is j on "
                        "every channel; measuring something else proves the weight's ci index is "
                        "not honoured. This is the probe that established the channel collapse.")
    p.add_argument("--out-dir", type=Path, default=Path("."))
    args = p.parse_args()

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if args.only_ci is not None:
        C = args.channels
        j = args.only_ci
        w = np.zeros((C, C, 3, 3), np.float32)
        w[:, j, 1, 1] = 1.0
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, args.hw, args.hw])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, args.hw, args.hw])
        n = helper.make_node("Conv", ["x", "sw"], ["y"], kernel_shape=[3, 3],
                             strides=[1, 1], pads=[1, 1, 1, 1], name="onlyci")
        g = helper.make_graph([n], f"onlyci{j}", [x], [y],
                              initializer=[numpy_helper.from_array(w, name="sw")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / f"onlyci{j}.onnx"
        onnx.save(m, str(path))
        cc = np.broadcast_to(np.arange(C, dtype=np.float16)[:, None, None],
                             (C, args.hw, args.hw))
        (args.out_dir / "ctag_in.bin").write_bytes(cc[None].tobytes())
        print(f"[out] {path}  every co reads only ci={j}; feed ctag_in.bin, expect {j} on all channels")
        return 0

    if args.weight_tag:
        Co = Ci = args.channels
        co, ci, kh, kw = np.meshgrid(np.arange(Co), np.arange(Ci),
                                     np.arange(3), np.arange(3), indexing="ij")
        val = {"co": co, "ci": ci, "tap": kh * 3 + kw}[args.weight_tag]
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, Ci, args.hw, args.hw])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, Co, args.hw, args.hw])
        wi = numpy_helper.from_array(val.astype(np.float32), name="wtag")
        n = helper.make_node("Conv", ["x", "wtag"], ["y"], kernel_shape=[3, 3],
                             strides=[1, 1], pads=[1, 1, 1, 1], name="wtag")
        g = helper.make_graph([n], f"wtag_{args.weight_tag}", [x], [y], initializer=[wi])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / f"wtag_{args.weight_tag}.onnx"
        onnx.save(m, str(path))
        print(f"[out] {path}  weight tag={args.weight_tag}; compile then read blob 'wtag_0'")
        return 0

    C, H, W = args.channels, args.hw, args.hw
    n = C * H * W
    if args.tag == "index" and n > 2048:
        raise SystemExit(f"{n} elements > 2048: use --tag channel/h/w at this geometry")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shape = [1, C, H, W]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    k = args.kernel
    w = np.zeros((C, C, k, k), dtype=np.float32)
    for c in range(C):
        w[c, c, k // 2, k // 2] = 1.0
    wi = numpy_helper.from_array(w, name="identity_w")
    pad = k // 2
    node = helper.make_node("Conv", ["x", "identity_w"], ["y"],
                            kernel_shape=[k, k], strides=[1, 1],
                            pads=[pad, pad, pad, pad], name="identity_conv")
    g = helper.make_graph([node], "identity_probe", [x], [y], initializer=[wi])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    stem = f"ident_c{C}_hw{H}_k{k}_{args.tag}"
    onnx_path = args.out_dir / f"{stem}.onnx"
    onnx.save(m, str(onnx_path))

    cc, hh, ww = np.meshgrid(np.arange(C), np.arange(H), np.arange(W), indexing="ij")
    val = {"index": cc * H * W + hh * W + ww, "channel": cc, "h": hh, "w": ww}[args.tag]
    tags = val.astype(np.float16).reshape(1, C, H, W)
    bin_path = args.out_dir / f"{stem}_in.bin"
    bin_path.write_bytes(tags.tobytes())

    meta = {"onnx": str(onnx_path), "input_bin": str(bin_path), "shape": shape, "tag": args.tag,
            "kernel": k, "elements": n, "in_bytes": n * 2, "out_bytes": n * 2}
    (args.out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] {onnx_path}")
    print(f"[out] {bin_path}  tag={args.tag} kernel={k} {n*2} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
