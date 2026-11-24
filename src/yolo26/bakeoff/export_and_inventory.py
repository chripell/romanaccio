#!/usr/bin/env python3
"""Export candidate detectors to static ONNX and inventory them against THIS board's engines.

Choosing a vision model for the EIC7700X is not a mAP contest. The NPU is an NVDLA-derived
conv pipeline: `findings/NPU_OPERATIONS.md` §4 records that **Softmax, LayerNormalization,
RMSNormalization, Gather, ScatterND and GELU are DSP-only** -- the NPU cannot execute them at all.
A model that looks better on COCO can still be a worse fit if it moves work off the systolic array.

So this script answers three concrete questions per candidate, from the exported graph rather
than from the model card:

  1. Which ops land on NPU, which fall back to DSP, and which are unlisted (must be verified)?
  2. What are the graph outputs, and how many bytes must the host read back per frame?
     (HW-02: MMZ readback is expensive -- `NoCache` is 10-60 MB/s, `Cached` 1.74-2.89 GB/s.)
  3. Does it export at opset 13 with static shapes, which is what EsAAC tolerates?

Usage:
    python export_and_inventory.py --models yolo11n yolo26n --imgsz 640 --out inventory.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

# From findings/NPU_OPERATIONS.md §4 (ONNX operator -> engine mapping matrix).
NPU_OPS = {
    "Conv", "Gemm", "MatMul", "Relu", "Clip", "Sigmoid", "Tanh", "Add", "Sub", "Mul",
    "MaxPool", "AveragePool", "BatchNormalization", "Reshape", "Flatten", "Transpose",
    "Concat", "Identity", "Constant",
}
DSP_OPS = {
    "Softmax", "LayerNormalization", "RMSNormalization", "Gather", "ScatterND", "Gelu",
    "Resize", "Upsample",
}
# Metadata-only ops that usually vanish under simplify/constant folding.
METADATA_OPS = {"Shape", "Cast", "ConstantOfShape", "Unsqueeze", "Squeeze"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(op: str) -> str:
    if op in NPU_OPS:
        return "NPU"
    if op in DSP_OPS:
        return "DSP"
    if op in METADATA_OPS:
        return "metadata"
    return "UNLISTED"


def count_macs(m) -> dict:
    """Compute conv/Gemm MACs from the graph itself rather than quoting a model card.

    Needed because the only measured vision anchor on this board is a vendor YOLOv3 loadable;
    to scale from it we must know its actual arithmetic, on the same counting convention as the
    candidates. Multiply-accumulate is counted once; FLOPs are conventionally 2x MACs.
    """
    shapes, inits = {}, {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims and all(dims):
            shapes[vi.name] = dims
    for t in m.graph.initializer:
        inits[t.name] = list(t.dims)

    total, per_type, unknown = 0, Counter(), []
    for n in m.graph.node:
        if n.op_type == "Conv":
            w = inits.get(n.input[1]) if len(n.input) > 1 else None
            out = shapes.get(n.output[0])
            if not w or not out or len(w) != 4 or len(out) != 4:
                unknown.append(n.op_type)
                continue
            cout, cin_g, kh, kw = w
            groups = next((a.i for a in n.attribute if a.name == "group"), 1)
            macs = cout * cin_g * kh * kw * out[2] * out[3]
            total += macs
            per_type["Conv"] += macs
        elif n.op_type in ("Gemm", "MatMul"):
            a, b = shapes.get(n.input[0]), inits.get(n.input[1]) or shapes.get(n.input[1])
            if a and b and len(a) >= 2 and len(b) >= 2:
                macs = a[-2] * a[-1] * b[-1]
                total += macs
                per_type[n.op_type] += macs
            else:
                unknown.append(n.op_type)
    return {"macs": total, "gflops_2x_macs": round(2 * total / 1e9, 3),
            "by_op": dict(per_type), "unresolved_nodes": len(unknown)}


def inventory(onnx_path: Path) -> dict:
    import onnx
    from onnx import shape_inference
    m = onnx.load(str(onnx_path))
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass
    ops = Counter(n.op_type for n in m.graph.node)
    buckets: dict[str, dict] = {}
    for op, count in ops.items():
        buckets.setdefault(classify(op), {})[op] = count

    def shape_of(vi):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
        return dims

    outputs = []
    for vi in m.graph.output:
        dims = shape_of(vi)
        n = 1
        for d in dims:
            if isinstance(d, int):
                n *= d
        outputs.append({"name": vi.name, "shape": dims, "elements": n})
    inputs = [{"name": vi.name, "shape": shape_of(vi)} for vi in m.graph.input]
    return {
        "file": str(onnx_path),
        "sha256": sha256_of(onnx_path),
        "bytes": onnx_path.stat().st_size,
        "opset": [o.version for o in m.opset_import],
        "ir_version": m.ir_version,
        "n_nodes": len(m.graph.node),
        "ops": dict(ops.most_common()),
        "by_engine": buckets,
        "inputs": inputs,
        "outputs": outputs,
        "total_output_elements": sum(o["elements"] for o in outputs),
        "arithmetic": count_macs(m),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=["yolo11n", "yolo26n"],
                   help="model names to export; pass --models with no values to skip exporting")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=13,
                   help="13 is what EsAAC tolerates; higher opsets have SIGSEGV'd it")
    p.add_argument("--out", type=Path, default=Path("inventory.json"))
    p.add_argument("--workdir", type=Path, default=Path("exports"))
    p.add_argument("--inspect", nargs="*", type=Path, default=[],
                   help="inventory existing ONNX files (e.g. the vendor YOLOv3 anchor) "
                        "without exporting; use with --models '' to skip export")
    args = p.parse_args()

    # ultralytics is only needed to export; --inspect works on any ONNX with just the onnx pkg.
    ultralytics_version = None
    if args.models:
        import ultralytics
        from ultralytics import YOLO
        ultralytics_version = ultralytics.__version__
        args.workdir.mkdir(parents=True, exist_ok=True)

    report = {"ultralytics": ultralytics_version, "imgsz": args.imgsz,
              "opset": args.opset, "models": {}}

    for path in args.inspect:
        path = path.expanduser()
        report["models"][path.stem] = {"variants": {"existing": inventory(path)}}

    for name in args.models:
        entry = {"variants": {}}
        # Two exports: the standard one-to-many head, and the end-to-end/NMS-free path where
        # the model supports it. Record failures rather than skipping them silently.
        for label, extra in (("default", {}), ("e2e", {"nms": False})):
            try:
                model = YOLO(f"{name}.pt")
                path = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                                    dynamic=False, simplify=True, device=0, **extra)
                path = Path(path)
                dest = args.workdir / f"{name}_{label}_op{args.opset}.onnx"
                if path.resolve() != dest.resolve():
                    dest.write_bytes(path.read_bytes())
                entry["variants"][label] = inventory(dest)
            except Exception as exc:
                entry["variants"][label] = {"error": f"{type(exc).__name__}: {exc}"}
        report["models"][name] = entry

    args.out.write_text(json.dumps(report, indent=2))
    print(f"[out] {args.out}\n")
    for name, entry in report["models"].items():
        for label, inv in entry["variants"].items():
            if "error" in inv:
                print(f"{name:10s} {label:8s} EXPORT FAILED: {inv['error'][:120]}")
                continue
            eng = {k: sum(v.values()) for k, v in inv["by_engine"].items()}
            print(f"{name:10s} {label:8s} nodes={inv['n_nodes']:4d} opset={inv['opset']} "
                  f"engines={eng}")
            for k in ("DSP", "UNLISTED"):
                if k in inv["by_engine"]:
                    print(f"    {k}: {inv['by_engine'][k]}")
            print(f"    outputs: {[(o['shape'], o['elements']) for o in inv['outputs']]}")
            print(f"    host readback elements/frame: {inv['total_output_elements']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
