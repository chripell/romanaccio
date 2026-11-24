#!/usr/bin/env python3
"""Inspect a compiled loadable's weight region and match it against the ONNX weight tensor.

Motivation (FINDINGS §55.8): with the activation layout derived and verified, a dense 3x3 conv still
computes the wrong thing while an identity-weight conv at the same geometry is exact. Identity
weights are invariant to most channel/tap permutations, dense weights are not -- so the suspicion is
the **weight blob ordering** EsAAC bakes versus what the hardware reads.

This dumps the loadable's memory/blob structure and then tries to reproduce the weight bytes from
the ONNX tensor under candidate layouts. An EXACT byte match identifies the layout; no match means
the blob is transformed (scaled, split, padded) rather than merely permuted.

Usage:
    python inspect_weight_layout.py --model dense3x3_c64_npu_b1.model --onnx dense3x3_c64.onnx
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--compiler", type=Path,
                   default=Path("/home/chri/aixigua/romanaccio/src/eswin_compiler"))
    p.add_argument("--dtype", default="float16")
    args = p.parse_args()

    sys.path.insert(0, str(args.compiler))
    from backend.flatbuffer_emitter import ModelReader

    m = ModelReader.read_file(args.model)
    print(f"== {args.model.name} ==")
    print(f"  tasks={len(m.tasks)} memories={len(m.memory_list)} blobs={len(m.blobs)}")
    for i, mem in enumerate(m.memory_list):
        name = getattr(mem, "name", None) or getattr(mem, "debug_name", "") or ""
        size = getattr(mem, "size", 0)
        ncontents = len(getattr(mem, "contents", []) or [])
        print(f"  mem[{i}] size={size} contents={ncontents} name={name!r}")
    for i, b in enumerate(m.blobs[:12]):
        data = getattr(b, "data", None)
        n = len(data) if data is not None else 0
        name = getattr(b, "name", "") or getattr(b, "debug_name", "")
        print(f"  blob[{i}] bytes={n} name={name!r}")

    import onnx
    from onnx import numpy_helper
    om = onnx.load(str(args.onnx))
    w = None
    for t in om.graph.initializer:
        arr = numpy_helper.to_array(t)
        if arr.ndim == 4:
            w = arr
            print(f"  ONNX weight {t.name} shape={arr.shape} dtype={arr.dtype}")
            break
    if w is None:
        raise SystemExit("no 4D weight initializer found")

    # Biggest blob is the weight region for a single-conv loadable.
    cand = [(len(b.data), i, b) for i, b in enumerate(m.blobs) if getattr(b, "data", None)]
    if not cand:
        raise SystemExit("no blob payloads exposed by ModelReader")
    cand.sort(reverse=True)
    n, idx, blob = cand[0]
    raw = np.frombuffer(bytes(blob.data), dtype=np.dtype(args.dtype))
    print(f"\n  largest blob[{idx}] = {n} bytes = {raw.size} {args.dtype} elements"
          f" (ONNX weight has {w.size})")

    wf = w.astype(np.dtype(args.dtype)).ravel()
    if raw.size == wf.size:
        print(f"  same element count; exact byte match as-is? {bool(np.array_equal(raw, wf))}")
        Co, Ci, Kh, Kw = w.shape
        found = []
        for perm in itertools.permutations(range(4)):
            r = w.transpose(perm).astype(np.dtype(args.dtype)).ravel()
            if np.array_equal(r, raw):
                found.append(("perm", perm))
        # channel-atom splits on output and/or input channels
        for A in (4, 8, 16, 32, 64):
            if Co % A == 0:
                r = (w.reshape(Co // A, A, Ci, Kh, Kw)
                     .transpose(0, 2, 3, 4, 1).astype(np.dtype(args.dtype)).ravel())
                if np.array_equal(r, raw):
                    found.append(("out_atom", A))
            if Ci % A == 0:
                r = (w.reshape(Co, Ci // A, A, Kh, Kw)
                     .transpose(1, 0, 3, 4, 2).astype(np.dtype(args.dtype)).ravel())
                if np.array_equal(r, raw):
                    found.append(("in_atom", A))
        print(f"  exact layout matches: {found if found else 'NONE'}")
        if not found:
            print(f"  raw[:8]={raw[:8].tolist()}")
            print(f"  onnx[:8]={wf[:8].tolist()}")
    else:
        print(f"  element counts differ -> blob is split/padded/transformed, not a pure permutation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
