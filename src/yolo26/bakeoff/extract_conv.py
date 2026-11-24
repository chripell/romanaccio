#!/usr/bin/env python3
"""Extract one node from an ONNX graph into a standalone single-op model.

Purpose: turn a 167-node investigation into a ~1-node one. `model.16` (a stride-2 conv) is the first
tap where silicon diverges from the golden (FINDINGS §55.4); compiling it alone shows whether
stride-2 conv lowering is itself wrong, independent of everything upstream.

The activation input becomes a graph input; weights/bias stay initializers. The golden for the
isolated op is already available: its input is the upstream tap and its output is this node's tap,
both stored in the tapped golden.

Usage:
    python extract_conv.py --in trunk.onnx --match /model.16/conv/Conv --out conv16.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--match", required=True, help="node name substring, must match exactly one node")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--override-stride", type=int, default=None,
                   help="rewrite the node's strides, to test whether stride is the discriminator. "
                        "Regenerate the golden from the SAME modified graph.")
    p.add_argument("--append-silu", action="store_true",
                   help="append Sigmoid+Mul (SiLU) after the conv, to test whether the failure "
                        "needs a literally single-op graph. Regenerate the golden from this graph.")
    args = p.parse_args()

    import onnx
    from onnx import helper, shape_inference
    m = onnx.load(str(args.src))
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass

    hits = [n for n in m.graph.node if args.match in (n.name or "")]
    if len(hits) != 1:
        raise SystemExit(f"--match matched {len(hits)} nodes, need exactly 1: "
                         f"{[n.name for n in hits][:5]}")
    node = hits[0]
    if args.override_stride is not None:
        for a in node.attribute:
            if a.name == "strides":
                del a.ints[:]
                a.ints.extend([args.override_stride, args.override_stride])
        print(f"[!] strides overridden to {args.override_stride}; output shape will be re-inferred")
        # Output shape must be recomputed for the new stride, so drop stale value_info.
        for vi in list(m.graph.value_info):
            if vi.name == node.output[0]:
                m.graph.value_info.remove(vi)

    shapes, etypes = {}, {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[vi.name] = dims
            etypes[vi.name] = vi.type.tensor_type.elem_type
    inits = {t.name: t for t in m.graph.initializer}

    act_inputs, kept_inits = [], []
    for name in node.input:
        if not name:
            continue
        if name in inits:
            kept_inits.append(inits[name])
        else:
            if name not in shapes:
                raise SystemExit(f"no inferred shape for activation input {name}")
            act_inputs.append(helper.make_tensor_value_info(
                name, etypes.get(name, 1), shapes[name]))
    if not act_inputs:
        raise SystemExit("node has no activation input; nothing to isolate")
    if node.output[0] not in shapes:
        raise SystemExit(f"no inferred shape for output {node.output[0]}")
    out_shape = shapes[node.output[0]]
    if args.override_stride is not None:
        # Recompute analytically: the pre-override value_info is stale for the new stride.
        attrs = {a.name: list(a.ints) for a in node.attribute if a.type == 7}
        kh, kw = attrs.get("kernel_shape", [1, 1])
        pt, pl, pb, pr = attrs.get("pads", [0, 0, 0, 0])
        s = args.override_stride
        ish = shapes[act_inputs[0].name]
        out_shape = [ish[0], out_shape[1],
                     (ish[2] + pt + pb - kh) // s + 1,
                     (ish[3] + pl + pr - kw) // s + 1]
    nodes = [node]
    final_out = node.output[0]
    if args.append_silu:
        sig = helper.make_node("Sigmoid", [final_out], [final_out + "_sig"],
                               name=node.name + "_silu_sigmoid")
        mul = helper.make_node("Mul", [final_out, final_out + "_sig"],
                               [final_out + "_silu"], name=node.name + "_silu_mul")
        nodes += [sig, mul]
        final_out = final_out + "_silu"
        out_shape = shapes[node.output[0]] if args.override_stride is None else out_shape
        et = etypes.get(node.output[0], 1)
    else:
        et = etypes.get(node.output[0], 1)
    out_vi = helper.make_tensor_value_info(final_out, et, out_shape)

    g = helper.make_graph(nodes, f"isolated_{node.op_type}", act_inputs, [out_vi],
                          initializer=kept_inits)
    iso = helper.make_model(g, opset_imports=list(m.opset_import))
    iso.ir_version = m.ir_version
    onnx.checker.check_model(iso)
    onnx.save(iso, str(args.out))

    rec = {"node": node.name, "op": node.op_type, "out": str(args.out),
           "inputs": [{"name": v.name, "shape": shapes[v.name]} for v in act_inputs],
           "output": {"name": final_out, "shape": out_shape},
           "attrs": {a.name: (a.i if a.type == 2 else list(a.ints) if a.type == 7 else "?")
                     for a in node.attribute},
           "initializers": [t.name for t in kept_inits]}
    if args.report:
        args.report.write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out}  {node.op_type} '{node.name}'")
    for v in act_inputs:
        print(f"  in  {v.name} {shapes[v.name]}")
    print(f"  out {final_out} {out_shape}")
    print(f"  attrs {rec['attrs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
