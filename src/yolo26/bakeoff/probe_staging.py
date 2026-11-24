#!/usr/bin/env python3
"""Phase I probe: is the "real-weight conv divergence" actually double input atomization?

Background. Two conventions exist and they compose badly:
  * `npz_to_bins.py export --in-atom 4` writes the input **already** as [C/A,H,W,A].
  * `vision_session` with `in_atom 4` in the manifest applies that transform **itself**.
Feeding an already-staged `_a4.bin` through a manifest that says `in_atom 4` therefore atomizes
twice. The resulting cosines (0.16-0.44) land exactly in the band FINDINGS 55.13 quotes for the
*pre-fix* NCHW input, which is what makes this worth testing rather than assuming.

Runs the SAME loadable under four staging combinations plus a negative control, and scores each
dump against the golden **independently in Python** -- not via the tool's own comparator, so a
tool-side comparison bug cannot produce a pass.

Variants (input file on disk is assumed to be atom-4 staged, as the `_a4`/`a4in` names imply):
  as_is   + in_atom 0   -> file used verbatim (correct if the file is already staged)
  as_is   + in_atom 4   -> the current failing configuration (double transform)
  nchw    + in_atom 4   -> un-atomize first, let the tool stage it (positive control)
  nchw    + in_atom 0   -> plain NCHW (expected to fail for multi-channel conv input)
  perturb + in_atom 0   -> negative control: the winner must FAIL when the input is perturbed

Usage (on the board):
    python3 probe_staging.py --work ~/vision_work --manifest v_k3.txt --golden k3_c64_gold.bin
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def unatom(x: np.ndarray, C: int, H: int, W: int, A: int) -> np.ndarray:
    """[C/A,H,W,A] -> [C,H,W]. Inverse of npz_to_bins.py's --in-atom transform."""
    return np.ascontiguousarray(
        x.reshape(C // A, H, W, A).transpose(0, 3, 1, 2).reshape(C, H, W))


def cosine(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    n = min(a.size, b.size)
    a = a[:n].astype(np.float64); b = b[:n].astype(np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan"), float("nan")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return float("nan"), float("nan")
    c = float(a @ b / (na * nb))
    return c, float(np.abs(a - b).max())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path.home() / "vision_work")
    p.add_argument("--manifest", required=True, help="manifest filename inside --work")
    p.add_argument("--golden", required=True, help="golden .bin filename inside --work")
    p.add_argument("--atom", type=int, default=4)
    p.add_argument("--die", type=int, default=0)
    p.add_argument("--img", type=int, default=416)
    p.add_argument("--sweep", action="store_true",
                   help="also try atom widths 4/8/16/32/64 on the NCHW form")
    a = p.parse_args()

    w = a.work.expanduser().resolve()
    lines = (w / a.manifest).read_text().splitlines()
    inp = next(l.split() for l in lines if l.split() and l.split()[0] == "input")
    outs = [l.split() for l in lines if l.split() and l.split()[0] == "out"]
    if len(outs) != 1:
        raise SystemExit(f"expected ONE output per loadable (FINDINGS 55.18), got {len(outs)}")
    _, ipath, C, H, W = inp[0], inp[1], int(inp[2]), int(inp[3]), int(inp[4])
    oname, omodel, oC, oH, oW = outs[0][1], outs[0][2], outs[0][3], outs[0][4], outs[0][5]

    raw = np.fromfile(w / ipath, dtype=np.float16)
    if raw.size != C * H * W:
        raise SystemExit(f"input {ipath} has {raw.size} elements, expected {C*H*W}")
    gold = np.fromfile(w / a.golden, dtype=np.float16)
    nchw = unatom(raw, C, H, W, a.atom)

    rng = np.random.default_rng(1234)
    perturbed = raw.copy()
    span = max(1, perturbed.size // 8)
    perturbed[span:span + span // 2] = (
        rng.standard_normal(span // 2).astype(np.float16) * np.float16(3.0))

    variants = [
        ("as_is",   0, raw,       "file verbatim, tool does NOT restage"),
        ("as_is",   a.atom, raw,  "CURRENT config: tool restages an already-staged file"),
        ("nchw",    a.atom, nchw, "positive control: un-atomize, tool stages once"),
        ("nchw",    0, nchw,      "plain NCHW into a multi-channel conv"),
        ("perturb", 0, perturbed, "negative control: winner must fail"),
    ]
    if a.sweep:
        # Layout search on the NCHW form, so the tool does the staging exactly once. Scored by
        # cosine, never by tight-tolerance index matching (FP16 noise makes that unsound).
        for A in (4, 8, 16, 32, 64):
            if C % A == 0 and A != a.atom:
                variants.append(("sweep", A, nchw, f"tool stages atom-{A} once"))

    print(f"probe {a.manifest}  input={ipath} [{C},{H},{W}]  out={oname} [{oC},{oH},{oW}]")
    print(f"golden={a.golden} ({gold.size} elements)\n")
    print(f"{'input':9s} {'in_atom':>7s} {'cosine':>12s} {'max_abs':>10s} {'dist':>10s}  verdict")
    results = {}
    for tag, atom, data, note in variants:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Separate golden and dump dirs: a shared path makes the comparison vacuous (sec 59).
            (td / "G").mkdir(); (td / "D").mkdir()
            shutil.copyfile(w / a.golden, td / "G" / f"{oname}.bin")
            (td / "in.bin").write_bytes(np.ascontiguousarray(data, dtype=np.float16).tobytes())
            man = [f"in_atom {atom}", f"input {td/'in.bin'} {C} {H} {W}",
                   f"out {oname} {omodel} {oC} {oH} {oW}"]
            (td / "m.txt").write_text("\n".join(man) + "\n")
            r = subprocess.run([str(w / "vision_session"), str(td / "m.txt"),
                                "--out-dir", str(td / "D"), "--die", str(a.die),
                                "--img", str(a.img)],
                               cwd=str(w), env={"LD_LIBRARY_PATH": str(w), "PATH": "/usr/bin:/bin"},
                               capture_output=True, text=True, timeout=120)
            dump = td / "D" / f"{oname}.bin"
            if r.returncode != 0 or not dump.is_file():
                print(f"{tag:9s} {atom:7d}  RUN FAILED rc={r.returncode}")
                print("   " + (r.stdout or r.stderr)[-400:].replace("\n", "\n   "))
                results[(tag, atom)] = None
                continue
            got = np.fromfile(dump, dtype=np.float16)
            c, mx = cosine(got, gold)
            dist = 1.0 - c
            ok = np.isfinite(c) and dist < 0.01
            key = (tag, atom)
            results[key] = (c, dist, ok)
            print(f"{tag:9s} {atom:7d} {c:12.8f} {mx:10.4f} {dist:10.3e}  "
                  f"{'PASS' if ok else 'FAIL'}   {note}")

    print()
    base = results.get(("as_is", 0))
    cur = results.get(("as_is", a.atom))
    pos = results.get(("nchw", a.atom))
    neg = results.get(("perturb", 0))
    if base and cur and pos and neg:
        verdict = (base[2] and pos[2] and not cur[2] and not neg[2])
        print("HYPOTHESIS (double atomization explains the failure):",
              "SUPPORTED" if verdict else "NOT SUPPORTED")
        print("  requires: as_is+0 PASS, nchw+atom PASS, as_is+atom FAIL, perturbed FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
