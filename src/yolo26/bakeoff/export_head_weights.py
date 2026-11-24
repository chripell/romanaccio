#!/usr/bin/env python3
"""Export the Detect head's weights to a flat float32 blob + text manifest for the C++ head.

The head runs on the host P550, so it needs its weights outside ONNX. Emits:
  head_weights.bin  — all tensors concatenated, little-endian float32, C-order
  head_weights.txt  — one line per tensor: name offset numel d0 d1 d2 d3

No dependency beyond onnx/numpy; the C++ side reads the manifest with plain ifstream.

Usage:
    python export_head_weights.py --head head.onnx --out-dir .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(args.head))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}

    # Order convs by node order so the C++ side can walk them predictably.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    lines, meta = [], []
    seen = set()
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        for idx, role in ((1, "w"), (2, "b")):
            if len(n.input) <= idx:
                continue
            name = n.input[idx]
            if not name or name in seen or name not in inits:
                continue
            seen.add(name)
            a = np.ascontiguousarray(inits[name], dtype=np.float32)
            off = len(blob) // 4
            blob += a.tobytes()
            dims = list(a.shape) + [1] * (4 - a.ndim)
            key = f"{n.name}|{role}"
            lines.append(f"{key} {off} {a.size} " + " ".join(str(d) for d in dims))
            meta.append({"key": key, "tensor": name, "offset": off, "numel": int(a.size),
                         "shape": list(a.shape)})
    # DFL projection weight (arange over reg_max) is a Conv too and is captured above.
    (args.out_dir / "head_weights.bin").write_bytes(bytes(blob))
    (args.out_dir / "head_weights.txt").write_text("\n".join(lines) + "\n")
    (args.out_dir / "head_weights.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] head_weights.bin {len(blob)} bytes, {len(lines)} tensors")
    for l in lines[:4]:
        print("  " + l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
