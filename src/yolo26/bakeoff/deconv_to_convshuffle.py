#!/usr/bin/env python3
"""Rewrite a stride-2 k=2 p=0 ConvTranspose as Conv1x1(->4*Cout) + PixelShuffle(2).

Why: the seg proto's upsample is a **learned** ConvTranspose (8410 distinct weights + bias), not a
nearest upsample, so it cannot be replaced by a cheap resize. On this NPU it compiles but HANGS at
submit and wedges the driver (FINDINGS §61).

The exact identity for k=2, s=2, p=0, dilation 1, group 1:
    out[co, 2h+kh, 2w+kw] = sum_ci Wt[ci, co, kh, kw] * in[ci, h, w] + b[co]
which is a 1x1 conv producing 4*Cout channels followed by a depth-to-space reorder:
    W1[co*4 + kh*2 + kw, ci, 0, 0] = Wt[ci, co, kh, kw]
    b1[co*4 + kh*2 + kw]           = b[co]
    out[co, 2h+kh, 2w+kw]          = y1[co*4 + kh*2 + kw, h, w]

The 1x1 conv is NPU-friendly; the reorder is pure memory movement on the host. Note ONNX
ConvTranspose weights are [Cin, Cout, kH, kW] -- transposing that incorrectly is silent.

Emits the Conv1x1 graph (for EsAAC) and a JSON describing the shuffle so the host can apply it.

Usage:
    python deconv_to_convshuffle.py --in proto.onnx --out-dir proto_split
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    import onnx
    from onnx import TensorProto, helper, numpy_helper, shape_inference

    m = shape_inference.infer_shapes(onnx.load(str(args.src)))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        d = [x.dim_value for x in vi.type.tensor_type.shape.dim]
        if d and all(d):
            shapes[vi.name] = d
    nodes = list(m.graph.node)
    ct = [n for n in nodes if n.op_type == "ConvTranspose"]
    if len(ct) != 1:
        raise SystemExit(f"expected exactly one ConvTranspose, found {len(ct)}")
    n = ct[0]
    at = {a.name: list(a.ints) for a in n.attribute if a.type == 7}
    if at.get("kernel_shape") != [2, 2] or at.get("strides") != [2, 2] or any(at.get("pads", [])):
        raise SystemExit(f"only k=2 s=2 p=0 supported, got {at}")
    if at.get("group", [1]) != [1] or at.get("dilations", [1, 1]) != [1, 1]:
        raise SystemExit("group/dilation must be 1")

    wt = inits[n.input[1]]                      # [Cin, Cout, 2, 2]
    Cin, Cout = wt.shape[0], wt.shape[1]
    b = inits[n.input[2]] if len(n.input) > 2 else np.zeros(Cout, dtype=wt.dtype)
    w1 = np.zeros((4 * Cout, Cin, 1, 1), dtype=wt.dtype)
    b1 = np.zeros(4 * Cout, dtype=wt.dtype)
    for co in range(Cout):
        for kh in range(2):
            for kw in range(2):
                idx = co * 4 + kh * 2 + kw
                w1[idx, :, 0, 0] = wt[:, co, kh, kw]
                b1[idx] = b[co]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ish = shapes[n.input[0]]

    def sub_graph(keep, inputs, out_name, out_shape, tag):
        used = {i for nn in keep for i in nn.input}
        ki = [numpy_helper.from_array(inits[k], name=k) for k in used if k in inits]
        ins = [helper.make_tensor_value_info(b, TensorProto.FLOAT, shapes[b]) for b in inputs]
        outs = [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)]
        g = helper.make_graph(keep, tag, ins, outs, initializer=ki)
        mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        mm.ir_version = 8
        onnx.checker.check_model(mm)
        path = args.out_dir / f"{tag}.onnx"
        onnx.save(mm, str(path))
        print(f"[out] {path}  in={inputs} out={out_name} {out_shape}")
        return path

    i = nodes.index(n)
    pre, post = nodes[:i], nodes[i + 1:]
    # part A: everything before the deconv
    sub_graph(pre, [pre[0].input[0]], pre[-1].output[0], shapes[pre[-1].output[0]], "proto_a")
    # part B: the 1x1 conv replacing the deconv (host applies the shuffle to its output)
    conv = helper.make_node("Conv", [n.input[0], "w1", "b1"], ["shuffle_src"],
                            kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0],
                            name="deconv_as_conv1x1")
    g = helper.make_graph([conv], "proto_b",
                          [helper.make_tensor_value_info(n.input[0], TensorProto.FLOAT, ish)],
                          [helper.make_tensor_value_info("shuffle_src", TensorProto.FLOAT,
                                                         [1, 4 * Cout, ish[2], ish[3]])],
                          initializer=[numpy_helper.from_array(w1, name="w1"),
                                       numpy_helper.from_array(b1, name="b1")])
    mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); mm.ir_version = 8
    onnx.checker.check_model(mm)
    onnx.save(mm, str(args.out_dir / "proto_b.onnx"))
    print(f"[out] {args.out_dir/'proto_b.onnx'}  1x1 conv -> [1,{4*Cout},{ish[2]},{ish[3]}]")
    # part C: everything after the deconv, fed the shuffled tensor
    if post:
        c_in = n.output[0]
        sub_graph(post, [c_in], post[-1].output[0], shapes[post[-1].output[0]], "proto_c")

    rec = {"cin": Cin, "cout": Cout, "spatial_in": ish[2:],
           "shuffle": "out[co, 2h+kh, 2w+kw] = src[co*4 + kh*2 + kw, h, w]",
           "parts": ["proto_a (NPU)", "proto_b (NPU 1x1)", "host pixel-shuffle", "proto_c (NPU)"]}
    (args.out_dir / "shuffle.json").write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out_dir/'shuffle.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
