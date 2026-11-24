#!/usr/bin/env python3
"""Phase K: export + head-cut the trunk at an arbitrary resolution, for the >416 load gate.

FINDINGS §53 found the head-cut trunk loads at 416 but fails at 512/640 with
`dla_get_sram_address fail` / `dsp_tensor_unfold bad memory type 1`, and two hypothesised mechanisms
were falsified. Bisecting needs the *same* graph at several sizes, which means re-exporting (shapes
are folded, so editing the input dim is not enough) and re-cutting.

Emits <out>/trunk<size>.onnx plus a node/op census so builds at different sizes are comparable.

Usage (GPU box):
    python make_trunk_at.py --size 512 --out-dir res --model yolov8n.pt
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--out-dir", type=Path, default=Path("res"))
    p.add_argument("--cut-before", default="/model.22/")
    a = p.parse_args()
    import onnx
    from ultralytics import YOLO

    a.out_dir.mkdir(parents=True, exist_ok=True)
    ex = Path(YOLO(a.model).export(format="onnx", imgsz=a.size, opset=13, dynamic=False,
                                   simplify=True, device="cpu"))
    dst = a.out_dir / f"full{a.size}.onnx"
    dst.write_bytes(ex.read_bytes())
    print(f"[export] {dst}")

    import subprocess, sys
    here = Path(__file__).resolve().parent
    out = a.out_dir / f"trunk{a.size}.onnx"
    r = subprocess.run([sys.executable, str(here / "cut_graph.py"), "--in", str(dst),
                        "--out", str(out), "--cut-before", a.cut_before,
                        "--report", str(a.out_dir / f"cut{a.size}.json")],
                       capture_output=True, text=True)
    print(r.stdout[-800:] or r.stderr[-800:])
    if not out.is_file():
        raise SystemExit("cut produced no graph")
    m = onnx.load(str(out))
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    ish = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    print(f"[trunk] {out}  nodes={len(m.graph.node)} in={ish} ops={ops}")
    (a.out_dir / f"census{a.size}.json").write_text(json.dumps(
        {"size": a.size, "nodes": len(m.graph.node), "in": ish, "ops": ops}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
