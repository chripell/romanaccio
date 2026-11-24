#!/usr/bin/env python3
"""Generate FP32 golden data for a compiled vision graph, with integrity checks.

The golden must describe **the exact graph that was compiled to the NPU**, not the full detector.
So point `--onnx` at the cut trunk/backbone produced by `cut_graph.py`; its outputs are feature
maps, and those are what the board will return.

Deliberate choices:
  * **CPU execution provider.** CUDA reduction order is not guaranteed stable across runs, and the
    Phase A gate is *bit-identical reproduction*. Reproducibility beats speed here.
  * **Determinism check**: run twice, require byte-identical outputs.
  * **Negative control**: perturb the input and require the outputs to MOVE. A comparison that
    cannot detect a change is worthless (the LFM3 golden gate had exactly that blind spot).
  * **Explicit ranks**: every saved array's shape is recorded and asserted, because wrapping an
    already-2D fixture in extra brackets once cost a session of misdiagnosis.

Usage:
    python make_golden.py --onnx yolov8n_416_trunk.onnx --images golden_images.txt \
        --out golden_yolov8n_416_trunk.npz --limit 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def letterbox(img: np.ndarray, size: int, pad_value: int = 114) -> tuple[np.ndarray, dict]:
    """Ultralytics-style letterbox: scale by the long side, pad to square, no crop."""
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top, bottom = (size - nh) // 2, size - nh - (size - nh) // 2
    left, right = (size - nw) // 2, size - nw - (size - nw) // 2
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(pad_value,) * 3)
    return out, {"ratio": r, "pad": [top, bottom, left, right], "orig_hw": [h, w]}


def preprocess(path: Path, size: int) -> tuple[np.ndarray, dict]:
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read image: {path}")
    lb, meta = letterbox(bgr, size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]           # 1,3,H,W
    return np.ascontiguousarray(x), meta


def with_intermediates(onnx_path: Path, tmp: Path, want: int) -> Path:
    """Expose up to `want` Conv outputs as extra graph outputs so per-layer states are captured."""
    import onnx
    m = onnx.load(str(onnx_path))
    existing = {o.name for o in m.graph.output}
    added = 0
    for n in m.graph.node:
        if added >= want:
            break
        if n.op_type == "Conv" and n.output[0] not in existing:
            vi = m.graph.output.add()
            vi.name = n.output[0]
            existing.add(n.output[0])
            added += 1
    onnx.save(m, str(tmp))
    print(f"[+] exposed {added} intermediate Conv outputs")
    return tmp


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, help="file with one image path per line")
    p.add_argument("--size", type=int, required=True, help="must match the compiled input size")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--intermediates", type=int, default=0)
    p.add_argument("--meta-out", type=Path, default=None)
    args = p.parse_args()

    import onnx
    import onnxruntime as ort

    model_path = args.onnx
    if args.intermediates > 0:
        model_path = with_intermediates(args.onnx, args.out.with_suffix(".inter.onnx"),
                                        args.intermediates)

    m = onnx.load(str(model_path))
    inp = m.graph.input[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[2] != args.size or dims[3] != args.size:
        raise SystemExit(f"graph input {dims} does not match --size {args.size}; "
                         f"the golden would describe a different graph than the NPU runs")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1        # fixed reduction order -> reproducible
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    paths = [Path(l.strip()) for l in args.images.read_text().splitlines() if l.strip()]
    paths = paths[:args.limit]
    if not paths:
        raise SystemExit("no images listed")

    store: dict[str, np.ndarray] = {}
    metas, image_hashes = [], []
    for i, ip in enumerate(paths):
        x, meta = preprocess(ip, args.size)
        assert x.ndim == 4 and x.shape[0] == 1, f"bad input rank {x.shape}"
        outs = sess.run(out_names, {in_name: x})
        # determinism: identical input must give byte-identical output
        outs2 = sess.run(out_names, {in_name: x})
        for name, a, b in zip(out_names, outs, outs2):
            if not np.array_equal(a, b):
                raise SystemExit(f"FAIL determinism: {ip.name} output {name} differs between runs")
        # negative control: a real input change must move every output
        xp = x.copy()
        xp[0, 0, :8, :8] += 0.25
        outs_p = sess.run(out_names, {in_name: xp})
        for name, a, b in zip(out_names, outs, outs_p):
            if np.array_equal(a, b):
                raise SystemExit(f"FAIL negative control: {name} did not move when input changed "
                                 f"-- the comparison is blind")
        store[f"img{i:03d}_input"] = x
        for name, a in zip(out_names, outs):
            arr = np.asarray(a)
            store[f"img{i:03d}_out_{name}"] = arr
        metas.append({"image": str(ip), **meta})
        image_hashes.append(sha256_file(ip))
        print(f"  [{i+1}/{len(paths)}] {ip.name}: {len(outs)} outputs, determinism OK, control OK")

    np.savez(args.out, **store)
    meta = {
        "onnx": str(args.onnx), "onnx_sha256": sha256_file(args.onnx),
        "graph_used": str(model_path), "input_name": in_name, "input_shape": dims,
        "output_names": out_names, "size": args.size, "n_images": len(paths),
        "image_sha256": image_hashes, "preprocess": "letterbox114 RGB /255 NCHW float32",
        "provider": "CPUExecutionProvider", "threads": 1,
        "onnxruntime": ort.__version__, "numpy": np.__version__,
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in store.items()},
        "checks": {"determinism": "byte-identical across 2 runs",
                   "negative_control": "input perturbation moved every output"},
        "images": metas,
    }
    mo = args.meta_out or args.out.with_suffix(".json")
    mo.write_text(json.dumps(meta, indent=2))
    print(f"[out] {args.out} ({len(store)} arrays), {mo}")
    print(f"      determinism PASS, negative control PASS on all {len(paths)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
