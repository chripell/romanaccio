#!/usr/bin/env python3
"""Probe whether EsAAC accepts a graph with TWO dynamic activation inputs.

This decides the vision island architecture. YOLO26's C2PSA attention cannot be mapped by EsAAC
(FINDINGS §53.3), so it must run off-NPU, which means splitting the network into NPU islands around
it. An island after the attention needs two activations: the attention output and a lateral/residual
feature map. If EsAAC cannot take a second dynamic input, islands must instead receive ONE
host-concatenated tensor and split it internally.

A prior finding recorded SIGSEGV on a second dynamic input, but that was measured on MatMul/Gemm
with LLM-shaped tensors. This re-tests it with 4D CNN feature maps and Conv/Concat/Add, which is
what the vision path actually needs.

Usage:
    python make_two_input_probe.py --out-dir .
    # then: EsAAC --input-model=two_input_concat.onnx --gen-fp16-model=yes
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build(kind: str, path: Path, c: int = 64, hw: int = 13) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    shape = [1, c, hw, hw]
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, shape)

    if kind == "concat":
        # Two activations concatenated on channel, then a 1x1 conv back to c channels.
        node = helper.make_node("Concat", ["a", "b"], ["cat"], axis=1)
        w = numpy_helper.from_array(
            np.zeros((c, 2 * c, 1, 1), dtype=np.float32), name="w")
        conv = helper.make_node("Conv", ["cat", "w"], ["y"], kernel_shape=[1, 1])
        nodes, inits = [node, conv], [w]
        out_shape = shape
    elif kind == "add":
        nodes, inits = [helper.make_node("Add", ["a", "b"], ["y"])], []
        out_shape = shape
    else:
        raise SystemExit(f"unknown kind {kind}")

    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)
    graph = helper.make_graph(nodes, f"two_input_{kind}", [a, b], [y], initializer=inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    print(f"[out] {path}  inputs=2 shape={shape} kind={kind}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=Path("."))
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--hw", type=int, default=13)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("concat", "add"):
        build(kind, args.out_dir / f"two_input_{kind}.onnx", args.channels, args.hw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
