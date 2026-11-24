#!/usr/bin/env python3
"""Split a multi-output ONNX into one single-output graph per output.

Why this is the fix, not a workaround (FINDINGS §55.18): the same yolov8n trunk compiled with all
three outputs exposes P3 0.998 / P4 0.624 / P5 0.044, but compiled ONE OUTPUT PER LOADABLE all three
pass — 0.99821 / 0.99562 / 0.99000, in plain NCHW. Multi-output compilation changes EsAAC's
fusion/tiling per output surface; single-output builds are self-consistent.

Cost: the shared backbone is recomputed per output. That is a throughput trade against correctness,
and it fits the plan's loadable-per-component structure. Residency is fine (3 loadables vs the
62/die ceiling).

Usage:
    python split_outputs.py --in trunk.onnx --out-dir . --prefix only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prefix", default="only")
    args = p.parse_args()

    import onnx
    base = onnx.load(str(args.src))
    names = [o.name for o in base.graph.output]
    if len(names) < 2:
        raise SystemExit("graph already has a single output; nothing to split")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"src": str(args.src), "outputs": []}
    for i, keep in enumerate(names):
        m = onnx.load(str(args.src))
        outs = [o for o in m.graph.output if o.name == keep]
        del m.graph.output[:]
        m.graph.output.extend(outs)
        del m.graph.value_info[:]
        dims = [d.dim_value for d in outs[0].type.tensor_type.shape.dim]
        path = args.out_dir / f"{args.prefix}_{i}.onnx"
        onnx.save(m, str(path))
        n = 1
        for d in dims:
            n *= d
        rec["outputs"].append({"onnx": str(path), "name": keep, "shape": dims, "bytes_fp16": n * 2})
        print(f"[out] {path}  {keep}  {dims}  {n*2} B")
    (args.out_dir / f"{args.prefix}_split.json").write_text(json.dumps(rec, indent=2))
    print(f"[out] {args.out_dir / (args.prefix + '_split.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
