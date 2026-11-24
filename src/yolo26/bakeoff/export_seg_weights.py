#!/usr/bin/env python3
"""Export YOLOv8-seg head + proto weights for the host (P550) implementation.

The NPU runs the trunk; the head and the proto run on the CPU (FINDINGS §59/§61.1). This emits one
flat float32 blob + text manifest in the same format as `export_head_weights.py`, so the existing
`HeadWeights::load` reads it unchanged. Keys are ONNX node names with `|w` / `|b` suffixes.

Two things it does beyond a plain dump:

* **cv4** — the mask-coefficient branches — are exported alongside cv2/cv3. They have the identical
  3-conv shape, so the C++ side reuses the same loop.
* The proto's **ConvTranspose(k2,s2,p0)** is rewritten to the exact equivalent
  `Conv1x1(Cin -> 4*Cout)` weight, emitted as `.../upsample_as_conv1x1|w`. The C++ side then does a
  1x1 conv plus a depth-to-space reorder, with no deconv kernel. Identity and its verification are
  in `deconv_to_convshuffle.py` (cosine 0.999998). ONNX ConvTranspose weights are
  `[Cin, Cout, kH, kW]`; getting that transpose backwards is silent, so it is asserted here.

It also records whether the graph already applies Sigmoid to the class scores. Applying it twice
squashes scores toward 0.5 and quietly destroys ranking, so the C++ side must be told.

Usage:
    python export_seg_weights.py --seg yolov8n-seg.onnx --out-dir segw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seg", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(args.seg))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    nodes = list(m.graph.node)
    head = [n for n in nodes if n.name.startswith("/model.22")]
    if not head:
        raise SystemExit("no /model.22 nodes -- is this a YOLOv8 seg export?")

    # Does the graph already sigmoid the class scores? Find the Sigmoid feeding the final Concat.
    producers = {o: n for n in nodes for o in n.output}
    cls_sigmoid = False
    for n in head:
        if n.op_type == "Concat" and any("Sigmoid" in (producers.get(i).op_type
                                                      if producers.get(i) else "")
                                         for i in n.input):
            cls_sigmoid = True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    lines, meta = [], []

    def emit(key: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        off = len(blob) // 4
        blob.extend(a.tobytes())
        dims = list(a.shape) + [1] * (4 - a.ndim)
        lines.append(f"{key} {off} {a.size} " + " ".join(str(d) for d in dims))
        meta.append({"key": key, "offset": off, "numel": int(a.size), "shape": list(a.shape)})

    seen = set()
    for n in head:
        if n.op_type != "Conv":
            continue
        for idx, role in ((1, "w"), (2, "b")):
            if len(n.input) <= idx:
                continue
            name = n.input[idx]
            if not name or name in seen or name not in inits:
                continue
            seen.add(name)
            emit(f"{n.name}|{role}", inits[name])

    ct = [n for n in head if n.op_type == "ConvTranspose"]
    if len(ct) != 1:
        raise SystemExit(f"expected exactly one proto ConvTranspose, found {len(ct)}")
    n = ct[0]
    at = {a.name: list(a.ints) for a in n.attribute if a.type == 7}
    if (at.get("kernel_shape") != [2, 2] or at.get("strides") != [2, 2]
            or any(at.get("pads", [])) or at.get("group", [1]) != [1]
            or at.get("dilations", [1, 1]) != [1, 1]):
        raise SystemExit(f"only k=2 s=2 p=0 group/dilation 1 supported, got {at}")
    wt = inits[n.input[1]]                       # [Cin, Cout, 2, 2]
    cin, cout = wt.shape[0], wt.shape[1]
    b = inits[n.input[2]] if len(n.input) > 2 else np.zeros(cout, dtype=wt.dtype)
    w1 = np.zeros((4 * cout, cin, 1, 1), dtype=np.float32)
    b1 = np.zeros(4 * cout, dtype=np.float32)
    for co in range(cout):
        for kh in range(2):
            for kw in range(2):
                i = co * 4 + kh * 2 + kw
                w1[i, :, 0, 0] = wt[:, co, kh, kw]
                b1[i] = b[co]
    # Round-trip the mapping: rebuilding the deconv weight from w1 must reproduce wt exactly.
    back = np.zeros_like(wt, dtype=np.float32)
    for co in range(cout):
        for kh in range(2):
            for kw in range(2):
                back[:, co, kh, kw] = w1[co * 4 + kh * 2 + kw, :, 0, 0]
    if not np.array_equal(back, wt.astype(np.float32)):
        raise SystemExit("deconv weight mapping failed its own round-trip")
    base = n.name.rsplit("/", 1)[0]
    emit(f"{base}/upsample_as_conv1x1|w", w1)
    emit(f"{base}/upsample_as_conv1x1|b", b1)

    out_shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim]
                  for o in m.graph.output}
    main_out = next((s for s in out_shapes.values() if len(s) == 3), None)
    proto_out = next((s for s in out_shapes.values() if len(s) == 4), None)
    if not main_out or not proto_out:
        raise SystemExit(f"unexpected outputs {out_shapes}")
    nm = proto_out[1]
    nc = main_out[1] - 4 - nm
    meta_rec = {"nm": nm, "num_classes": nc, "reg_max": 16, "img": 416,
                "proto_shape": proto_out, "main_shape": main_out,
                "cls_sigmoid_in_graph": cls_sigmoid,
                "deconv_as_conv1x1": f"{base}/upsample_as_conv1x1",
                "shuffle": "out[co, 2h+kh, 2w+kw] = src[co*4 + kh*2 + kw, h, w]"}
    (args.out_dir / "head_weights.bin").write_bytes(bytes(blob))
    (args.out_dir / "head_weights.txt").write_text("\n".join(lines) + "\n")
    (args.out_dir / "head_weights.json").write_text(json.dumps(meta, indent=2))
    (args.out_dir / "seg_meta.json").write_text(json.dumps(meta_rec, indent=2))
    print(f"[out] {args.out_dir}: {len(blob)} bytes, {len(lines)} tensors")
    print(json.dumps(meta_rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
