#!/usr/bin/env python3
"""Phase L: isolate YOLO26's attention blocks so they can be compiled (or refused) on their own.

YOLO26n has TWO attention blocks, not one: `/model.10/m/m.0/attn/` (backbone C2PSA) and
`/model.22/m.0/m.0.1/attn/` (inside the head). FINDINGS §53 recorded a C2PSA tiling abort on the
whole graph; that does not tell us whether the block itself is compilable, which is what decides
whether a host/DSP attention split is possible.

Emits, per block, the attention subgraph alone plus the network with the block's nodes removed and
its output re-supplied as a graph input (the "post" part), so each piece can be probed separately.

Usage (GPU box): python isolate_attention.py --in exports416/yolo26n_default_op13.onnx --out-dir attn
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("attn"))
    a = p.parse_args()
    import onnx
    from onnx import helper, numpy_helper, shape_inference, TensorProto

    m = shape_inference.infer_shapes(onnx.load(str(a.src)))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        d = [x.dim_value for x in vi.type.tensor_type.shape.dim]
        if d and all(d):
            shapes[vi.name] = d
    nodes = list(m.graph.node)
    produced = {o: n for n in nodes for o in n.output}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = []

    for frag in ("/model.10/m/m.0/attn/", "/model.22/m.0/m.0.1/attn/"):
        grp = [n for n in nodes if frag in n.name]
        if not grp:
            print(f"{frag}: no nodes"); continue
        internal = {o for n in grp for o in n.output}
        ext_in = [i for n in grp for i in n.input if i and i not in internal and i not in inits]
        ext_in = list(dict.fromkeys(ext_in))
        consumers = [n for n in nodes if n not in grp and any(i in internal for i in n.input)]
        ext_out = [o for o in internal if any(o in c.input for c in consumers)]
        print(f"{frag}: {len(grp)} nodes ops={[n.op_type for n in grp]}")
        print(f"   ext_in={[(i, shapes.get(i)) for i in ext_in]}")
        print(f"   ext_out={[(o, shapes.get(o)) for o in ext_out]}")
        tag = "attn10" if "model.10" in frag else "attn22"
        if not all(i in shapes for i in ext_in) or not all(o in shapes for o in ext_out):
            print("   SKIP: unknown shape, cannot emit a static subgraph")
            report.append({"frag": frag, "tag": tag, "emitted": False}); continue
        used = {i for n in grp for i in n.input}
        ki = [numpy_helper.from_array(inits[k], name=k) for k in used if k in inits]
        g = helper.make_graph(grp, tag,
                              [helper.make_tensor_value_info(i, TensorProto.FLOAT, shapes[i])
                               for i in ext_in],
                              [helper.make_tensor_value_info(o, TensorProto.FLOAT, shapes[o])
                               for o in ext_out], initializer=ki)
        mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        mm.ir_version = 8
        onnx.checker.check_model(mm)
        onnx.save(mm, str(a.out_dir / f"{tag}.onnx"))
        print(f"   [out] {a.out_dir/(tag+'.onnx')}")
        report.append({"frag": frag, "tag": tag, "emitted": True,
                       "in": {i: shapes[i] for i in ext_in},
                       "out": {o: shapes[o] for o in ext_out},
                       "ops": [n.op_type for n in grp]})
    (a.out_dir / "attn_report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
