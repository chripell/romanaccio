#!/usr/bin/env python3
"""Cut an ONNX graph at a module boundary so EsAAC can compile the NPU-friendly part.

Why this exists (measured 2026-11-24): stock Ultralytics exports do NOT compile with EsAAC.
  * yolo26n e2e      -> EhloInferShapePass: "unable to infer shape" on TopK (tensor<*xf32>)
  * yolo26n default  -> EhloLowerPass: "Check failed: input_shape[input_dim] > 1" (broadcast)
  * yolo11n default  -> same broadcast failure, so this is NOT YOLO26-specific
  * vendor yolov3    -> exit 0, and its filename says why: "extract ... notranspose noreshape"
With --enable-uosp the failure names the node: `/model.23/Mul_2` -- the Detect head.

So the vendor path requires graph surgery: keep the conv backbone/neck on the NPU and take the
detection head off. This tool does that cut reproducibly, and reports exactly what was removed
and what the new outputs are, so the host side knows what it must now compute.

Usage:
    python cut_graph.py --in model.onnx --cut-before /model.23/ --out model_trunk.onnx
    python cut_graph.py --in model.onnx --list-modules
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def module_of(name: str) -> str:
    m = re.match(r"(/model\.\d+)/", name or "")
    return m.group(1) if m else "(other)"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--cut-before", help="module prefix whose nodes are removed, e.g. /model.23/")
    p.add_argument("--list-modules", action="store_true")
    p.add_argument("--report", type=Path, help="write a JSON record of the cut")
    args = p.parse_args()

    import onnx
    from onnx import shape_inference
    m = onnx.load(str(args.src))
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass

    mods = Counter(module_of(n.name) for n in m.graph.node)
    if args.list_modules:
        for k in sorted(mods, key=lambda s: (len(s), s)):
            print(f"  {k:16s} {mods[k]:4d} nodes")
        print(f"  graph outputs: {[o.name for o in m.graph.output]}")
        return 0

    if not args.cut_before or not args.out:
        p.error("--cut-before and --out are required (or use --list-modules)")

    keep, drop = [], []
    for n in m.graph.node:
        (drop if n.name.startswith(args.cut_before) else keep).append(n)
    if not drop:
        raise SystemExit(f"no nodes match {args.cut_before}; use --list-modules")

    kept_outputs = {o for n in keep for o in n.output}
    # Boundary tensors must be ACTIVATIONS produced by the kept part. Initializers and graph
    # inputs are excluded on purpose: the dropped head's own weights and constants are not
    # trunk outputs, and promoting them would emit a graph full of scalar/weight "outputs".
    boundary, seen = [], set()
    for n in drop:
        for i in n.input:
            if i and i not in seen and i in kept_outputs:
                seen.add(i)
                boundary.append(i)
    if not boundary:
        raise SystemExit("cut produced no boundary activations; the prefix probably matches "
                         "a leaf or the whole graph")

    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[vi.name] = (dims, vi.type.tensor_type.elem_type)
    for t in m.graph.initializer:
        shapes.setdefault(t.name, (list(t.dims), t.data_type))

    missing = [b for b in boundary if b not in shapes]
    if missing:
        raise SystemExit(f"no inferred shape for boundary tensors {missing}; "
                         f"cannot emit a static-shape graph EsAAC will accept")

    del m.graph.node[:]
    m.graph.node.extend(keep)
    del m.graph.output[:]
    for b in boundary:
        dims, et = shapes[b]
        vi = m.graph.output.add()
        vi.name = b
        vi.type.tensor_type.elem_type = et
        for d in dims:
            vi.type.tensor_type.shape.dim.add().dim_value = d
    del m.graph.value_info[:]

    # Prune nodes not reachable from the new outputs. Cutting mid-graph leaves downstream
    # consumers with dangling inputs; EsAAC ignores them, but leaving them in inflates any
    # node/arithmetic census taken from the file (it silently counted a dead neck once).
    needed = set(boundary)
    by_output = {o: n for n in m.graph.node for o in n.output}
    stack = list(boundary)
    while stack:
        t = stack.pop()
        n = by_output.get(t)
        if n is None:
            continue
        for i in n.input:
            if i and i not in needed:
                needed.add(i)
                stack.append(i)
    live = [n for n in m.graph.node if any(o in needed for o in n.output)]
    pruned = len(m.graph.node) - len(live)
    del m.graph.node[:]
    m.graph.node.extend(live)

    # Drop initializers no surviving node consumes. The removed head's weights otherwise linger,
    # bloating the file and making onnxruntime emit "removing unused initializer" warnings.
    used = {i for n in live for i in n.input}
    kept_inits = [t for t in m.graph.initializer if t.name in used]
    dropped_inits = len(m.graph.initializer) - len(kept_inits)
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    onnx.save(m, str(args.out))

    rec = {"src": str(args.src), "out": str(args.out), "cut_before": args.cut_before,
           "nodes_kept": len(live), "nodes_removed": len(drop), "nodes_pruned_unreachable": pruned,
           "initializers_dropped": dropped_inits,
           "removed_modules": dict(Counter(module_of(n.name) for n in drop)),
           "new_outputs": [{"name": b, "shape": shapes[b][0]} for b in boundary],
           "new_output_elements": sum(int(__import__("math").prod(shapes[b][0])) for b in boundary)}
    if args.report:
        args.report.write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out}")
    print(f"  kept {len(live)} live nodes, removed {len(drop)} ({rec['removed_modules']}), "
          f"pruned {pruned} unreachable")
    for o in rec["new_outputs"]:
        print(f"  new output {o['name']}  {o['shape']}")
    print(f"  total output elements: {rec['new_output_elements']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
