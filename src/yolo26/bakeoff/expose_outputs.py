#!/usr/bin/env python3
"""Expose chosen internal tensors as graph outputs, so silicon can be probed at depth.

The Phase A golden's `--intermediates` taps the FIRST N convs, which are all early (model.0..4).
That cannot localise a divergence appearing at P4/P5. This adds outputs matching explicit name
fragments instead, so a single loadable can report the whole depth profile.

Keep the total output count <= 10: `NpuTask.outputFd` is a fixed 10-element array.

Note a real confound: adding outputs can change EsAAC's fusion/tiling, so an augmented build is not
byte-identical to the original. Regenerate the golden from the SAME augmented graph (make_golden.py)
so the comparison is self-consistent, and say so when reporting.

Usage:
    python expose_outputs.py --in trunk.onnx --match model.16 model.17 model.19 model.20 \
        --out trunk_tapped.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--match", nargs="+", required=False, default=[],
                   help="name fragments; every Conv output containing one is exposed")
    p.add_argument("--names", nargs="+", default=[],
                   help="exact tensor names to expose, regardless of producing op. Needed for "
                        "non-conv taps such as MaxPool outputs.")
    p.add_argument("--max-outputs", type=int, default=10)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()

    import onnx
    from onnx import shape_inference
    m = onnx.load(str(args.src))
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass

    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[vi.name] = (dims, vi.type.tensor_type.elem_type)

    existing = [o.name for o in m.graph.output]
    added = []

    def expose(name: str, node_name: str):
        if name in existing or any(a["name"] == name for a in added):
            return
        if name not in shapes:
            print(f"  skip {name}: no inferred shape")
            return
        if len(existing) + len(added) >= args.max_outputs:
            print(f"  stop at --max-outputs {args.max_outputs}")
            return
        dims, et = shapes[name]
        vi = m.graph.output.add()
        vi.name = name
        vi.type.tensor_type.elem_type = et
        for d in dims:
            vi.type.tensor_type.shape.dim.add().dim_value = d
        added.append({"name": name, "shape": dims, "node": node_name})

    for want in args.names:
        producer = next((n.name for n in m.graph.node if want in n.output), "(input/initializer)")
        expose(want, producer)
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        name = n.output[0]
        if not any(frag in (n.name or "") or frag in name for frag in args.match):
            continue
        expose(name, n.name)

    if not added:
        raise SystemExit("no Conv outputs matched; check --match fragments")
    del m.graph.value_info[:]
    onnx.save(m, str(args.out))

    rec = {"src": str(args.src), "out": str(args.out),
           "outputs": [{"name": o.name, "shape": shapes.get(o.name, ([], 0))[0]}
                       for o in m.graph.output],
           "added": added}
    if args.report:
        args.report.write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out}: {len(m.graph.output)} outputs ({len(added)} added)")
    for o in m.graph.output:
        print(f"  {o.name}  {shapes.get(o.name, ([], 0))[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
