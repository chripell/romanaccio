#!/usr/bin/env python3
"""Split a head branch into per-stage graphs and emit ORT references for each stage.

Phase M bisect (§67.3): every *single* large-Ci conv is exact on the NPU, while the three-fused-conv
branch is not. This isolates which stage introduces the error by compiling stages separately.

Each stage is fed its **correct** input (ORT's output for the previous stage), so a stage's measured
error is its own and does not inherit an upstream one. Stage 0 is fed the real NPU trunk map.

Emits, per stage: <tag>_s<i>.onnx, <tag>_s<i>_in.bin (NCHW fp16), <tag>_s<i>_gold.bin.
Also emits the cumulative 0+1 graph as <tag>_p01.* to test fusion directly.

Usage (GPU box):
    python bisect_stages.py --branch br_cv3.1.onnx --trunk-map p4.bin --C 128 --HW 26 --tag c31
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--branch", type=Path, required=True)
    p.add_argument("--trunk-map", type=Path, required=True)
    p.add_argument("--C", type=int, required=True)
    p.add_argument("--HW", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-dir", type=Path, default=Path("."))
    a = p.parse_args()
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    import onnxruntime as ort

    m = shape_inference.infer_shapes(onnx.load(str(a.branch)))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        d = [x.dim_value for x in vi.type.tensor_type.shape.dim]
        if d and all(d):
            shapes[vi.name] = d
    nodes = list(m.graph.node)

    # Group each Conv with the activation that follows it (Sigmoid+Mul = SiLU).
    groups, cur = [], []
    for n in nodes:
        if n.op_type == "Conv" and cur:
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    print(f"{a.branch.name}: {len(groups)} stages, ops {[ [n.op_type for n in g] for g in groups ]}")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    x = np.fromfile(a.trunk_map, dtype=np.float16).reshape(1, a.C, a.HW, a.HW).astype(np.float32)

    def emit(keep, in_name, out_name, tag):
        used = {i for nn in keep for i in nn.input}
        ki = [numpy_helper.from_array(inits[k], name=k) for k in used if k in inits]
        g = helper.make_graph(keep, tag,
                              [helper.make_tensor_value_info(in_name, onnx.TensorProto.FLOAT,
                                                             shapes[in_name])],
                              [helper.make_tensor_value_info(out_name, onnx.TensorProto.FLOAT,
                                                             shapes[out_name])],
                              initializer=ki)
        mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        mm.ir_version = 8
        onnx.checker.check_model(mm)
        path = a.out_dir / f"{tag}.onnx"
        onnx.save(mm, str(path))
        return path

    for i, g in enumerate(groups):
        in_name, out_name = g[0].input[0], g[-1].output[0]
        tag = f"{a.tag}_s{i}"
        path = emit(g, in_name, out_name, tag)
        (a.out_dir / f"{tag}_in.bin").write_bytes(x.astype(np.float16).tobytes())
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        y = s.run(None, {s.get_inputs()[0].name: x})[0]
        (a.out_dir / f"{tag}_gold.bin").write_bytes(y.astype(np.float16).tobytes())
        print(f"  {tag}: in {shapes[in_name]} -> out {shapes[out_name]}")
        x = y.astype(np.float16).astype(np.float32)   # next stage gets the CORRECT input

    if len(groups) >= 2:
        keep = groups[0] + groups[1]
        tag = f"{a.tag}_p01"
        path = emit(keep, keep[0].input[0], keep[-1].output[0], tag)
        x0 = np.fromfile(a.trunk_map, dtype=np.float16).reshape(1, a.C, a.HW, a.HW).astype(np.float32)
        (a.out_dir / f"{tag}_in.bin").write_bytes(x0.astype(np.float16).tobytes())
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        y = s.run(None, {s.get_inputs()[0].name: x0})[0]
        (a.out_dir / f"{tag}_gold.bin").write_bytes(y.astype(np.float16).tobytes())
        print(f"  {tag}: stages 0+1 fused, out {y.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
