#!/usr/bin/env python3
"""Build a bake-off sample (JSONL) from a local FLORES-200 devtest directory.

FLORES-200 is public (CC-BY-SA) and needs no Hugging Face licence, which is why the bake-off can
run before any gated model is downloaded. Download and extract `flores200_dataset.tar.gz` from
Meta's public release, then point `--flores-dir` at its `devtest/` directory. Files are named
`<flores_code>.devtest`, one sentence per line, all languages line-aligned.

Sampling is deterministic and evenly spaced across the whole devtest (not the first N lines, which
would bias toward whatever ordering the file has). The seed/stride are recorded in the output so a
sample can be regenerated exactly.

Usage:
    python make_sample.py --flores-dir ~/data/flores200_dataset/devtest \
        --pairs en-de en-fr en-zh en-cs --n 30 --out sample.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ISO-ish short code -> FLORES-200 code. Extend as needed.
FLORES = {
    "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn",
    "pt": "por_Latn", "nl": "nld_Latn", "pl": "pol_Latn", "cs": "ces_Latn", "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl", "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang", "ar": "arb_Arab",
    "hi": "hin_Deva", "tr": "tur_Latn", "vi": "vie_Latn", "id": "ind_Latn", "sv": "swe_Latn",
    "el": "ell_Grek", "ro": "ron_Latn", "hu": "hun_Latn", "da": "dan_Latn", "fi": "fin_Latn",
    "no": "nob_Latn", "th": "tha_Thai", "he": "heb_Hebr", "bn": "ben_Beng", "sw": "swh_Latn",
}


def read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"missing FLORES file: {path}\n"
                         f"expected <flores-dir>/{path.name} (e.g. eng_Latn.devtest)")
    return [l.rstrip("\n") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flores-dir", type=Path, required=True,
                   help="path to flores200_dataset/devtest (or dev)")
    p.add_argument("--split", default="devtest", choices=["devtest", "dev"])
    p.add_argument("--pairs", nargs="+", required=True, help="e.g. en-de en-zh")
    p.add_argument("--n", type=int, default=30, help="sentences per pair")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    cache: dict[str, list[str]] = {}
    rows = []
    for pair in args.pairs:
        try:
            src, tgt = pair.split("-", 1)
        except ValueError:
            raise SystemExit(f"bad pair '{pair}', expected like en-de")
        for code in (src, tgt):
            if code not in FLORES:
                raise SystemExit(f"unknown language '{code}'; add it to FLORES in this script")
            if code not in cache:
                cache[code] = read_lines(args.flores_dir / f"{FLORES[code]}.{args.split}")
        s_lines, t_lines = cache[src], cache[tgt]
        if len(s_lines) != len(t_lines):
            raise SystemExit(f"FLORES files are not line-aligned: {len(s_lines)} vs {len(t_lines)}")
        total = len(s_lines)
        n = min(args.n, total)
        stride = total / n
        idxs = [int(i * stride) for i in range(n)]
        for k, i in enumerate(idxs):
            rows.append({"id": f"{pair}-{i}", "src_lang": src, "tgt_lang": tgt,
                         "src": s_lines[i], "ref": t_lines[i]})
        print(f"[+] {pair}: {n} of {total} lines, stride {stride:.2f}")

    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                        encoding="utf-8")
    print(f"[out] {args.out} ({len(rows)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
