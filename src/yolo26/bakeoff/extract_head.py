#!/usr/bin/env python3
"""Extract the detection head into a standalone graph fed by the NPU's feature maps.

EsAAC cannot compile the Detect head (FINDINGS §53.2), so the trunk is compiled head-cut and the
head must run on the host. This produces that host graph: keep the head nodes, promote the boundary
activations (P3/P4/P5) to graph inputs. It runs under onnxruntime on the host — three dynamic inputs
are fine there, unlike EsAAC.

Purpose: establish that `head(NPU feature maps)` matches `full_model(image)`, which is the
end-to-end correctness claim, and give a golden for the C++ head to be checked against.

Usage:
    python extract_head.py --in yolov8n_416.onnx --from /model.22/ --out head.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--from", dest="start", required=True, help="node-name prefix where the head begins")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--auto-output", action="store_true",
                   help="use the last kept node's output as the graph output, instead of the "
                        "original graph outputs. Needed when extracting an internal branch "
                        "(e.g. one cv2/cv3 chain) whose result is not a model output.")
    args = p.parse_args()

    import onnx
    from onnx import helper, shape_inference
    m = onnx.load(str(args.src))
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass

    keep = [n for n in m.graph.node if (n.name or "").startswith(args.start)]
    if not keep:
        raise SystemExit(f"no nodes match {args.start}")
    kept_outputs = {o for n in keep for o in n.output}
    inits = {t.name: t for t in m.graph.initializer}

    shapes, etypes = {}, {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[vi.name] = dims
            etypes[vi.name] = vi.type.tensor_type.elem_type

    # Boundary: consumed by the head but not produced by it, and not an initializer.
    boundary, seen = [], set()
    for n in keep:
        for i in n.input:
            if i and i not in seen and i not in kept_outputs and i not in inits:
                seen.add(i)
                boundary.append(i)
    missing = [b for b in boundary if b not in shapes]
    if missing:
        raise SystemExit(f"no inferred shape for head inputs {missing}")

    new_inputs = [helper.make_tensor_value_info(b, etypes.get(b, 1), shapes[b]) for b in boundary]
    used = {i for n in keep for i in n.input}
    kept_inits = [t for t in m.graph.initializer if t.name in used]
    if args.auto_output:
        last = keep[-1].output[0]
        if last not in shapes:
            raise SystemExit(f"no inferred shape for {last}")
        outs = [helper.make_tensor_value_info(last, etypes.get(last, 1), shapes[last])]
    else:
        outs = [o for o in m.graph.output]

    g = helper.make_graph(keep, "detect_head", new_inputs, outs, initializer=kept_inits)
    head = helper.make_model(g, opset_imports=list(m.opset_import))
    head.ir_version = m.ir_version
    del head.graph.value_info[:]
    onnx.checker.check_model(head)
    onnx.save(head, str(args.out))

    rec = {"src": str(args.src), "out": str(args.out), "head_prefix": args.start,
           "nodes": len(keep),
           "inputs": [{"name": b, "shape": shapes[b]} for b in boundary],
           "outputs": [{"name": o.name, "shape": shapes.get(o.name)} for o in outs]}
    if args.report:
        args.report.write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out}  {len(keep)} head nodes")
    for b in boundary:
        print(f"  in  {b} {shapes[b]}")
    for o in outs:
        print(f"  out {o.name} {shapes.get(o.name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
