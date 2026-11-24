#!/usr/bin/env python3
"""Measure which language codes TranslateGemma actually accepts, and what each script costs.

Two questions the model card does not answer, both load-bearing for a multilingual port:

1. **Which codes work?** The card claims "55 languages" but never enumerates them, while the chat
   template carries a much larger language-name dictionary. It also says an unsupported code
   raises. So the accepted set is measured here by probing every code in that dictionary, rather
   than guessed from either number.

2. **What does each script cost to decode?** Decode time is per *token*, not per character. A
   Gemma SentencePiece tokenizer fragments Thai/Devanagari/Burmese far more than Latin, so the same
   sentence can cost several times more tokens -- and therefore seconds -- in another script.
   Fertility (tokens/char) and byte-fallback rate are measured on real FLORES sentences.

Output: language_coverage.json, intended to become the capability manifest the board web server
reads so it never advertises a language it cannot actually serve.

Usage:
    python probe_language_coverage.py --model ~/git/translategemma-4b-it \
        --flores-dir ~/data/flores200_dataset/devtest --out language_coverage.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

# ISO-ish short code -> FLORES-200 file code, for the fertility measurement. Covers every major
# writing system we intend to serve; languages absent here are still probed for acceptance.
FLORES = {
    "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn",
    "pt": "por_Latn", "nl": "nld_Latn", "pl": "pol_Latn", "cs": "ces_Latn", "sk": "slk_Latn",
    "uk": "ukr_Cyrl", "ru": "rus_Cyrl", "bg": "bul_Cyrl", "sr": "srp_Cyrl",
    "el": "ell_Grek", "he": "heb_Hebr", "ar": "arb_Arab", "fa": "pes_Arab",
    "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu",
    "th": "tha_Thai", "lo": "lao_Laoo", "km": "khm_Khmr", "my": "mya_Mymr",
    "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "vi": "vie_Latn", "id": "ind_Latn", "tr": "tur_Latn", "fi": "fin_Latn",
    "hu": "hun_Latn", "sv": "swe_Latn", "da": "dan_Latn", "no": "nob_Latn",
    "ro": "ron_Latn", "hr": "hrv_Latn", "sl": "slv_Latn", "et": "est_Latn",
    "lv": "lav_Latn", "lt": "lit_Latn", "sw": "swh_Latn", "am": "amh_Ethi",
    "ka": "kat_Geor", "hy": "hye_Armn", "az": "azj_Latn", "kk": "kaz_Cyrl",
}


def extract_language_codes(template_text: str) -> list[str]:
    """Pull the keys of the template's `languages` dictionary."""
    m = re.search(r"set\s+languages\s*=\s*\{", template_text)
    if not m:
        raise SystemExit("could not find `set languages = {` in the chat template")
    start = m.end() - 1
    depth, end = 0, None
    for i in range(start, len(template_text)):
        if template_text[i] == "{":
            depth += 1
        elif template_text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise SystemExit("unbalanced languages dictionary in the chat template")
    block = template_text[start:end]
    try:
        return sorted(json.loads(block).keys())
    except json.JSONDecodeError:
        return sorted(set(re.findall(r'"([A-Za-z][A-Za-z0-9_-]*)"\s*:', block)))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--flores-dir", type=Path, default=None)
    p.add_argument("--n-sentences", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("language_coverage.json"))
    args = p.parse_args()

    root = args.model.expanduser()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)

    tmpl_path = root / "chat_template.jinja"
    if not tmpl_path.is_file():
        raise SystemExit(f"missing {tmpl_path}")
    codes = extract_language_codes(tmpl_path.read_text(encoding="utf-8"))
    print(f"[+] {len(codes)} codes in the template dictionary")

    def accepts(code: str) -> tuple[bool, str]:
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": "en",
                                             "target_lang_code": code, "text": "hello"}]}]
        try:
            tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            return True, ""
        except Exception as exc:
            return False, f"{type(exc).__name__}"

    accepted, rejected = [], {}
    for code in codes:
        ok, err = accepts(code)
        (accepted.append(code) if ok else rejected.update({code: err}))
    # Negative control: a code that must not be accepted. If this passes, the probe is not
    # actually validating anything and the accepted list is meaningless.
    bogus_ok, _ = accepts("zz-not-a-language")
    print(f"[+] accepted {len(accepted)}, rejected {len(rejected)}")
    print(f"[+] negative control 'zz-not-a-language' accepted={bogus_ok} (must be False)")

    fertility = {}
    if args.flores_dir:
        fd = args.flores_dir.expanduser()
        for short, flores in sorted(FLORES.items()):
            f = fd / f"{flores}.devtest"
            if not f.is_file():
                continue
            lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            lines = lines[:args.n_sentences]
            if not lines:
                continue
            ratios, fallbacks, ntok = [], 0, 0
            for line in lines:
                ids = tok(line, add_special_tokens=False)["input_ids"]
                ntok += len(ids)
                ratios.append(len(ids) / max(1, len(line)))
                # Byte-fallback pieces are single-byte tokens rendered as <0xNN>.
                fallbacks += sum(1 for t in tok.convert_ids_to_tokens(ids)
                                 if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t or ""))
            fertility[short] = {
                "flores": flores, "sentences": len(lines),
                "tokens_per_char": round(statistics.fmean(ratios), 4),
                "mean_tokens_per_sentence": round(ntok / len(lines), 2),
                "byte_fallback_pieces": fallbacks,
                "template_accepts_short_code": short in accepted,
            }

    report = {
        "model_path": str(root),
        "n_codes_in_template": len(codes),
        "accepted_codes": accepted,
        "rejected_codes": rejected,
        "negative_control_bogus_code_accepted": bogus_ok,
        "fertility": fertility,
        "caveats": [
            "Template acceptance is NOT evidence of translation quality. The card claims 55 "
            "trained languages; the accepted set may be larger. Quality must be measured per "
            "pair by run_bakeoff.py before a language is advertised to users.",
            "tokens_per_char drives decode latency: at a fixed tok/s, a script with 3x the "
            "fertility takes 3x as long per sentence.",
        ],
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[out] {args.out}")
    if fertility:
        worst = sorted(fertility.items(), key=lambda kv: -kv[1]["tokens_per_char"])[:8]
        best = sorted(fertility.items(), key=lambda kv: kv[1]["tokens_per_char"])[:4]
        print("  cheapest scripts (tokens/char):")
        for k, v in best:
            print(f"    {k:4s} {v['tokens_per_char']:.3f}  {v['mean_tokens_per_sentence']:6.1f} tok/sentence")
        print("  most expensive scripts:")
        for k, v in worst:
            print(f"    {k:4s} {v['tokens_per_char']:.3f}  {v['mean_tokens_per_sentence']:6.1f} tok/sentence"
                  f"  fallback={v['byte_fallback_pieces']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
