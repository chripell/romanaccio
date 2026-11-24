#!/usr/bin/env python3
"""Rescale a branch's FINAL conv so its accumulator runs smaller, with exact host compensation.

Why only the final conv: SiLU is nonlinear, so scaling an earlier conv's weights changes the
function in a way no output multiply can undo (`SiLU(s*x) != s*SiLU(x)`). The final conv has no
activation after it, so scaling its weight AND bias by `s` scales its output by exactly `s`, and the
host multiplies by `1/s` to recover the original function bit-for-bit in exact arithmetic.

This is the deployable form of the §58.6 observation. That finding scaled *all* initializers, which
proved the NPU computes a smaller-magnitude graph correctly but was NOT a function-preserving
transform. This script produces one that is.

Usage:
    python rescale_branch.py --in br_cv2.0.onnx --scale 0.1 --out br_cv2.0_rs.onnx
    # then multiply the NPU output by 1/scale on the host before DFL / sigmoid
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
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()

    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(args.src))
    convs = [n for n in m.graph.node if n.op_type == "Conv"]
    if not convs:
        raise SystemExit("no Conv in graph")
    last = convs[-1]
    # The final conv must feed the graph output directly, else the scale is not compensable.
    gout = {o.name for o in m.graph.output}
    if last.output[0] not in gout:
        raise SystemExit(f"final conv {last.name} does not feed a graph output; "
                         f"scaling it is not exactly compensable")
    inits = {t.name: t for t in m.graph.initializer}
    touched = []
    for idx in (1, 2):
        if len(last.input) <= idx:
            continue
        name = last.input[idx]
        if name not in inits:
            continue
        t = inits[name]
        a = numpy_helper.to_array(t)
        t.CopyFrom(numpy_helper.from_array((a * args.scale).astype(a.dtype), name=name))
        touched.append(name)
    if not touched:
        raise SystemExit("final conv has no weight/bias initializers to scale")
    onnx.save(m, str(args.out))

    rec = {"src": str(args.src), "out": str(args.out), "scale": args.scale,
           "host_compensation": 1.0 / args.scale, "final_conv": last.name, "scaled": touched}
    if args.report:
        args.report.write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out}")
    print(f"  scaled {touched} of final conv '{last.name}' by {args.scale}")
    print(f"  HOST MUST multiply this branch output by {1.0/args.scale:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
