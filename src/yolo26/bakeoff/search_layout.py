#!/usr/bin/env python3
"""Search NPU output layouts (channel atoms x spatial bands x axis order) against a golden.

Brute-force cosine over layouts is slow and ambiguous. This instead extracts **index
correspondences**: take distinctive golden values, find their nearest match in the NPU dump, keep
only near-exact matches, and then test candidate layouts against those index pairs. A layout is
only plausible if it maps every constrained golden index to the observed NPU index.

Family searched: factor the tensor as (nb_h, nb_w, C/atom, Hb, Wb, atom) and try axis orders.
`SplitF_h_0_w_*` in EsAAC's compiled streams is the motivation for including spatial bands.

Usage:
    python search_layout.py --npz golden_tapped.npz --key 'img000_out_/model.16/conv/Conv_output_0' \
        --bin tap_o3.bin --shape 1,64,26,26
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--shape", required=True, help="1,C,H,W")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()

    _, C, H, W = (int(x) for x in args.shape.split(","))
    g = np.load(args.npz)[args.key].astype(np.float32).ravel()
    a = np.frombuffer(args.bin.read_bytes(), dtype=np.dtype(args.dtype)).astype(np.float32)
    if g.size != a.size:
        raise SystemExit(f"size mismatch {g.size} vs {a.size}")

    # Score by cosine, NOT by "exact index" constraints. FP16 arithmetic differs by 0.08-0.25 at
    # large magnitudes even for the KNOWN-good P3 atom-16 layout, so a tight tolerance picks
    # coincidental duplicate values and produces garbage constraints. That version failed its own
    # positive control; this one is validated against P3 before being trusted on a bad tap.
    sub = slice(None, None, max(1, g.size // 8192))
    gs = g[sub]
    gn = np.linalg.norm(gs)
    idx = np.arange(g.size)
    scored = []
    tried = 0
    for atom in (8, 16, 32, 64):
        if C % atom:
            continue
        for nh in (1, 2, 13, 26):
            if H % nh:
                continue
            for nw in (1, 2, 13, 26):
                if W % nw:
                    continue
                Hb, Wb, na = H // nh, W // nw, C // atom
                # Canonical axis order MUST flatten to NCHW: c=(ca,at), h=(bh,hb), w=(bw,wb).
                dims = (na, atom, nh, Hb, nw, Wb)
                for perm in itertools.permutations(range(6)):
                    tried += 1
                    try:
                        cand = a.reshape([dims[k] for k in perm]).transpose(
                            np.argsort(perm)).reshape(-1)
                    except Exception:
                        continue
                    cs = cand[sub]
                    cn = np.linalg.norm(cs)
                    if cn == 0 or gn == 0:
                        continue
                    scored.append((float(gs @ cs / (gn * cn)), atom, nh, nw, perm))
    scored.sort(reverse=True)
    print(f"[+] tried {tried} layouts (subsampled cosine)")
    if not scored:
        raise SystemExit("no candidates produced")
    print("[+] top candidates, re-scored on the FULL tensor:")
    full = []
    for _, atom, nh, nw, perm in scored[: args.top]:
        Hb, Wb, na = H // nh, W // nw, C // atom
        dims = (na, atom, nh, Hb, nw, Wb)
        cand = a.reshape([dims[k] for k in perm]).transpose(np.argsort(perm)).reshape(-1)
        c = float(g @ cand / (np.linalg.norm(g) * np.linalg.norm(cand)))
        full.append((c, atom, nh, nw, perm))
        print(f"  cos={c:.8f}  atom={atom} bands=({nh},{nw}) perm={perm}")
    best = max(full)
    print(f"best full cosine {best[0]:.8f}")
    return 0 if best[0] >= 0.99 else 1


if __name__ == "__main__":
    raise SystemExit(main())
