#!/usr/bin/env python3
"""Translation bake-off: score every system under ONE identical protocol.

Why this exists
---------------
`src/TranslateGemma-4B-IT/PLAN.md` Phase A-1 gates the whole port on a question: do the models
already running on `roma` translate well enough that a dedicated (and ~3x slower) MT model is not
worth porting? Answering it by comparing our BLEU against a vendor's *published* BLEU is not valid
-- test set, split, detokenization and scoring signature all have to match. So every system here,
reference included, is run locally against the same human references and scored by the same
scorer with the same signature, which is recorded in the report.

Systems
-------
Two backends, chosen per system in the systems config:
  * `hf`     -- a Hugging Face model run locally (intended for the RTX 3090 reference box).
                Causal LMs use their own chat template; NLLB/M2M-style seq2seq models use
                language-code forcing. Greedy decoding, bf16 by default.
  * `openai` -- an OpenAI-compatible endpoint (the `roma` daemons: LFM3 :8088, LFM2.5 :8089).

Nothing here is specific to TranslateGemma; it is a general MT comparison harness.

Provenance and honesty
----------------------
The report records library versions, the sacrebleu signature, decoding settings, per-system
wall-clock, and any tokenizer fallback. A score without those is not reproducible.

`--self-test` runs the whole pipeline against stub systems, including a deliberately bad one, and
asserts the scorer separates them. A harness that cannot fail is worthless -- run it before
trusting any real number.

Usage
-----
    python run_bakeoff.py --self-test
    python run_bakeoff.py --data flores_sample.jsonl --systems systems.example.json --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# sacrebleu tokenizers that need extra system packages; fall back loudly, never silently.
SPECIAL_TOKENIZERS = {"zh": "zh", "ja": "ja-mecab", "ko": "ko-mecab"}


@dataclass
class Sample:
    id: str
    src_lang: str
    tgt_lang: str
    src: str
    ref: str


@dataclass
class SystemResult:
    name: str
    kind: str
    hypotheses: dict[str, str] = field(default_factory=dict)   # sample id -> translation
    seconds: list[float] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_seconds(self) -> float:
        return sum(self.seconds)

    @property
    def mean_seconds(self) -> float:
        return statistics.fmean(self.seconds) if self.seconds else 0.0


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def load_samples(path: Path, limit: int | None, pairs: list[str] | None) -> list[Sample]:
    """JSONL: {"id","src_lang","tgt_lang","src","ref"}. `pairs` filters like 'en-de'."""
    out: list[Sample] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            s = Sample(str(d.get("id", len(out))), d["src_lang"], d["tgt_lang"], d["src"], d["ref"])
            if pairs and f"{s.src_lang}-{s.tgt_lang}" not in pairs:
                continue
            out.append(s)
            if limit and len(out) >= limit:
                break
    if not out:
        raise SystemExit(f"no samples loaded from {path} (pairs filter: {pairs})")
    return out


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------

class OpenAIBackend:
    """Talks to an OpenAI-compatible /v1/chat/completions endpoint (the roma daemons)."""

    def __init__(self, cfg: dict):
        import urllib.request  # stdlib only: no dependency on `openai`/`requests`
        self._urllib = urllib.request
        self.base = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.prompt = cfg.get("prompt", DEFAULT_PROMPT)
        self.max_tokens = int(cfg.get("max_new_tokens", 256))
        self.timeout = float(cfg.get("timeout", 300))

    def translate(self, samples: list[Sample]) -> SystemResult:
        res = SystemResult(name="", kind="openai")
        for s in samples:
            body = {
                "model": self.model,
                "messages": [{"role": "user",
                              "content": self.prompt.format(**prompt_fields(s))}],
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "stream": False,
            }
            req = self._urllib.Request(
                f"{self.base}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with self._urllib.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode())
                text = payload["choices"][0]["message"]["content"].strip()
                res.hypotheses[s.id] = text
            except Exception as exc:                       # keep going; report the failure
                res.errors[s.id] = f"{type(exc).__name__}: {exc}"
            res.seconds.append(time.perf_counter() - t0)
        res.meta = {"base_url": self.base, "model": self.model, "prompt": self.prompt,
                    "temperature": 0.0, "max_tokens": self.max_tokens}
        return res


class HFBackend:
    """Local Hugging Face inference. Intended for the CUDA reference box; CPU works but is slow."""

    def __init__(self, cfg: dict, device: str, dtype: str, batch_size: int):
        import torch
        from transformers import AutoConfig, AutoTokenizer
        self.torch = torch
        self.cfg = cfg
        self.model_id = cfg["model"]
        self.prompt = cfg.get("prompt", DEFAULT_PROMPT)
        self.max_new_tokens = int(cfg.get("max_new_tokens", 256))
        self.batch_size = batch_size
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                      "float32": torch.float32}[dtype]
        self.chat_format = cfg.get("chat_format", "plain")
        if self.chat_format not in ("plain", "translategemma"):
            raise SystemExit(f"unknown chat_format: {self.chat_format}")
        self.lang_codes = cfg.get("lang_codes", {})
        self.hf_config = AutoConfig.from_pretrained(self.model_id, token=os.environ.get("HF_TOKEN"))
        self.tok = AutoTokenizer.from_pretrained(self.model_id, token=os.environ.get("HF_TOKEN"))
        self.is_seq2seq = bool(getattr(self.hf_config, "is_encoder_decoder", False))
        self.notes: list[str] = []
        if device == "cuda" and self.device == "cpu":
            self.notes.append("CUDA requested but unavailable; ran on CPU (timings not comparable)")

        # Gemma-3 checkpoints are `Gemma3ForConditionalGeneration` (text + SigLIP vision tower).
        # AutoModelForCausalLM rejects that config, so pick the class from the declared arch.
        arch = (getattr(self.hf_config, "architectures", None) or [""])[0]
        if self.is_seq2seq:
            from transformers import AutoModelForSeq2SeqLM as AutoClass
        elif "ForConditionalGeneration" in arch and hasattr(self.hf_config, "vision_config"):
            from transformers import AutoModelForImageTextToText as AutoClass
            self.notes.append("multimodal checkpoint; vision tower loaded but unused for text")
        else:
            from transformers import AutoModelForCausalLM as AutoClass
        self.model_class = AutoClass.__name__
        self.model = AutoClass.from_pretrained(
            self.model_id, dtype=self.dtype, token=os.environ.get("HF_TOKEN")).to(self.device)
        self.model.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left" if not self.is_seq2seq else "right"

    def _prompt_for(self, s: Sample) -> str:
        return self.prompt.format(**prompt_fields(s))

    def _messages_for(self, s: Sample) -> list[dict]:
        """TranslateGemma's template *requires* structured content and raises on a plain string,
        so its instruction text comes from the model's own template, not from DEFAULT_PROMPT."""
        if self.chat_format == "translategemma":
            return [{"role": "user", "content": [{
                "type": "text",
                "source_lang_code": self.lang_codes.get(s.src_lang, s.src_lang),
                "target_lang_code": self.lang_codes.get(s.tgt_lang, s.tgt_lang),
                "text": s.src}]}]
        return [{"role": "user", "content": self._prompt_for(s)}]

    def _encode(self, batch: list[Sample]):
        torch = self.torch
        if self.is_seq2seq:
            # NLLB/M2M: source-language code on the tokenizer, target code forced as BOS.
            self.tok.src_lang = NLLB_LANG.get(batch[0].src_lang, batch[0].src_lang)
            enc = self.tok([s.src for s in batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(self.device)
            tgt = NLLB_LANG.get(batch[0].tgt_lang, batch[0].tgt_lang)
            forced = self.tok.convert_tokens_to_ids(tgt)
            return enc, {"forced_bos_token_id": forced}
        texts = []
        for s in batch:
            msg = self._messages_for(s)
            if getattr(self.tok, "chat_template", None):
                texts.append(self.tok.apply_chat_template(msg, tokenize=False,
                                                          add_generation_prompt=True))
            else:
                self.notes.append("tokenizer has no chat_template; used raw prompt")
                texts.append(self._prompt_for(s))
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=1024).to(self.device)
        return enc, {}

    def translate(self, samples: list[Sample]) -> SystemResult:
        torch = self.torch
        res = SystemResult(name="", kind="hf")
        # Group by language pair: seq2seq forcing and chat templates are pair-specific.
        by_pair: dict[tuple[str, str], list[Sample]] = {}
        for s in samples:
            by_pair.setdefault((s.src_lang, s.tgt_lang), []).append(s)

        for pair, group in by_pair.items():
            for i in range(0, len(group), self.batch_size):
                batch = group[i:i + self.batch_size]
                enc, extra = self._encode(batch)
                t0 = time.perf_counter()
                try:
                    with torch.inference_mode():
                        gen = self.model.generate(
                            **enc, **extra,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False, num_beams=1,
                            pad_token_id=self.tok.pad_token_id)
                    if not self.is_seq2seq:
                        gen = gen[:, enc["input_ids"].shape[1]:]
                    texts = self.tok.batch_decode(gen, skip_special_tokens=True)
                    for s, text in zip(batch, texts):
                        res.hypotheses[s.id] = text.strip()
                except Exception as exc:
                    for s in batch:
                        res.errors[s.id] = f"{type(exc).__name__}: {exc}"
                dt = time.perf_counter() - t0
                res.seconds.extend([dt / len(batch)] * len(batch))
        res.meta = {"model": self.model_id, "device": self.device, "dtype": str(self.dtype),
                    "model_class": self.model_class, "chat_format": self.chat_format,
                    "seq2seq": self.is_seq2seq, "batch_size": self.batch_size,
                    "decoding": "greedy (do_sample=False, num_beams=1)",
                    "max_new_tokens": self.max_new_tokens,
                    "prompt": ("model's own chat_template (structured content)"
                               if self.chat_format == "translategemma" else self.prompt),
                    "notes": sorted(set(self.notes))}
        return res


class StubBackend:
    """Deterministic offline backend for --self-test. `mode` selects good/bad behaviour."""

    def __init__(self, cfg: dict):
        self.mode = cfg.get("mode", "copy_ref")

    def translate(self, samples: list[Sample]) -> SystemResult:
        res = SystemResult(name="", kind="stub")
        for s in samples:
            if self.mode == "copy_ref":
                res.hypotheses[s.id] = s.ref
            elif self.mode == "garble":
                # Deliberate negative control: reverse word order and drop half the words.
                words = s.ref.split()
                res.hypotheses[s.id] = " ".join(reversed(words[::2])) or "."
            else:
                res.hypotheses[s.id] = ""
            res.seconds.append(0.0)
        res.meta = {"mode": self.mode}
        return res


# Full language names, not bare ISO codes. A 4-sentence smoke run showed LFM3-1.7B answering an
# "en to de" prompt in *Dutch* (BLEU 0.37); TranslateGemma's own template spells names out, so
# using codes here would handicap the board systems rather than measure them.
LANG_NAME = {
    "en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "cs": "Czech", "uk": "Ukrainian",
    "ru": "Russian", "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean",
    "ar": "Arabic", "hi": "Hindi", "tr": "Turkish", "vi": "Vietnamese", "id": "Indonesian",
    "sv": "Swedish", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "da": "Danish",
    "fi": "Finnish", "no": "Norwegian", "th": "Thai", "he": "Hebrew", "bn": "Bengali",
    "sw": "Swahili",
}

DEFAULT_PROMPT = ("Translate the following text from {src_name} into {tgt_name}. "
                  "Output only the {tgt_name} translation, with no explanation.\n\n{src}")


def prompt_fields(s: Sample) -> dict[str, str]:
    return {"src": s.src, "src_lang": s.src_lang, "tgt_lang": s.tgt_lang,
            "src_name": LANG_NAME.get(s.src_lang, s.src_lang),
            "tgt_name": LANG_NAME.get(s.tgt_lang, s.tgt_lang)}

# Subset of FLORES-200 / NLLB language codes. Extend as needed; unknown codes pass through.
NLLB_LANG = {
    "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn",
    "pt": "por_Latn", "nl": "nld_Latn", "pl": "pol_Latn", "cs": "ces_Latn", "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl", "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang", "ar": "arb_Arab",
    "hi": "hin_Deva", "tr": "tur_Latn", "vi": "vie_Latn", "id": "ind_Latn", "sv": "swe_Latn",
}


# --------------------------------------------------------------------------------------
# Scoring -- one protocol for every system
# --------------------------------------------------------------------------------------

def score_pair(hyps: list[str], refs: list[str], tgt_lang: str) -> dict:
    import sacrebleu
    tok = SPECIAL_TOKENIZERS.get(tgt_lang, "13a")
    notes = []
    try:
        bleu = sacrebleu.BLEU(tokenize=tok)
        b = bleu.corpus_score(hyps, [refs])
        used_tok = tok
    except Exception as exc:
        # e.g. ja-mecab without mecab installed. Never silently score zh/ja with 13a.
        notes.append(f"tokenize={tok} unavailable ({type(exc).__name__}); fell back to 13a "
                     f"-- NOT comparable to published zh/ja numbers")
        bleu = sacrebleu.BLEU(tokenize="13a")
        b = bleu.corpus_score(hyps, [refs])
        used_tok = "13a"
    chrf = sacrebleu.CHRF()
    c = chrf.corpus_score(hyps, [refs])
    return {"bleu": round(b.score, 3), "chrf": round(c.score, 3), "n": len(hyps),
            "tokenize": used_tok, "signature": str(bleu.get_signature()), "notes": notes}


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------

def run(args) -> int:
    systems_cfg = json.loads(Path(args.systems).read_text())
    samples = load_samples(Path(args.data), args.limit, args.pairs)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    results: list[SystemResult] = []
    for name, cfg in systems_cfg.items():
        if name.startswith("_"):        # documentation keys in the example config
            continue
        kind = cfg["kind"]
        print(f"[run] {name} ({kind}) on {len(samples)} samples", flush=True)
        if kind == "openai":
            be = OpenAIBackend(cfg)
        elif kind == "hf":
            be = HFBackend(cfg, args.device, args.dtype, args.batch_size)
        elif kind == "stub":
            be = StubBackend(cfg)
        else:
            raise SystemExit(f"unknown backend kind: {kind}")
        r = be.translate(samples)
        r.name = name
        results.append(r)
        print(f"      {len(r.hypotheses)} ok, {len(r.errors)} errors, "
              f"{r.total_seconds:.1f}s total", flush=True)

    # Score per language pair, dropping samples a system failed on (and saying so).
    report: dict[str, Any] = {
        "protocol": {
            "data": str(args.data), "n_samples": len(samples),
            "pairs": sorted({f"{s.src_lang}-{s.tgt_lang}" for s in samples}),
            "decoding": "greedy for every system",
            "sacrebleu_version": __import__("sacrebleu").__version__,
            "python": platform.python_version(),
        },
        "systems": {}, "scores": {},
    }
    for r in results:
        report["systems"][r.name] = {
            "kind": r.kind, "meta": r.meta, "n_ok": len(r.hypotheses),
            "n_errors": len(r.errors), "errors": r.errors,
            "total_seconds": round(r.total_seconds, 3),
            "mean_seconds_per_sentence": round(r.mean_seconds, 4),
        }
        per_pair = {}
        for pair in report["protocol"]["pairs"]:
            src_l, tgt_l = pair.split("-", 1)
            group = [s for s in samples if s.src_lang == src_l and s.tgt_lang == tgt_l
                     and s.id in r.hypotheses]
            if not group:
                continue
            per_pair[pair] = score_pair([r.hypotheses[s.id] for s in group],
                                        [s.ref for s in group], tgt_l)
        report["scores"][r.name] = per_pair

    (outdir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (outdir / "hypotheses.json").write_text(json.dumps(
        {r.name: r.hypotheses for r in results}, indent=2, ensure_ascii=False))
    (outdir / "report.md").write_text(render_markdown(report, samples))
    print(f"\n[out] {outdir}/report.json, report.md, hypotheses.json")
    print(render_markdown(report, samples))
    return 0


def render_markdown(report: dict, samples: list[Sample]) -> str:
    lines = ["# Translation bake-off", "",
             f"- samples: {report['protocol']['n_samples']}",
             f"- pairs: {', '.join(report['protocol']['pairs'])}",
             f"- sacrebleu {report['protocol']['sacrebleu_version']}, "
             f"python {report['protocol']['python']}", "",
             "| system | pair | BLEU | chrF | n | s/sentence | tokenize |",
             "|---|---|---:|---:|---:|---:|---|"]
    for name, pairs in report["scores"].items():
        sysinfo = report["systems"][name]
        for pair, sc in pairs.items():
            lines.append(f"| {name} | {pair} | {sc['bleu']:.2f} | {sc['chrf']:.2f} | {sc['n']} | "
                         f"{sysinfo['mean_seconds_per_sentence']:.2f} | {sc['tokenize']} |")
    lines += ["", "## Caveats recorded by the harness", ""]
    any_note = False
    for name, pairs in report["scores"].items():
        for pair, sc in pairs.items():
            for note in sc["notes"]:
                lines.append(f"- {name} / {pair}: {note}")
                any_note = True
    for name, info in report["systems"].items():
        for note in info["meta"].get("notes", []):
            lines.append(f"- {name}: {note}")
            any_note = True
        if info["n_errors"]:
            lines.append(f"- {name}: {info['n_errors']} samples failed and were excluded from scoring")
            any_note = True
    if not any_note:
        lines.append("- none")
    lines += ["", "Small samples are noisy: with n≈30 per pair, a BLEU gap under ~2 points is not",
              "evidence of a quality difference. Read chrF alongside BLEU, and read the timings.", ""]
    return "\n".join(lines)


def self_test() -> int:
    """Prove the harness can fail before trusting it on real systems."""
    import tempfile
    print("[self-test] building synthetic samples and stub systems")
    refs = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine translation quality is measured against human references.",
        "A dedicated model may outperform a general one on low-resource pairs.",
    ]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data = td / "s.jsonl"
        data.write_text("\n".join(json.dumps(
            {"id": str(i), "src_lang": "en", "tgt_lang": "de", "src": f"source {i}", "ref": r})
            for i, r in enumerate(refs)), encoding="utf-8")
        systems = td / "sys.json"
        systems.write_text(json.dumps({
            "perfect": {"kind": "stub", "mode": "copy_ref"},
            "garbled": {"kind": "stub", "mode": "garble"},
            "empty": {"kind": "stub", "mode": "empty"},
        }))
        args = argparse.Namespace(data=str(data), systems=str(systems), out=str(td / "out"),
                                  limit=None, pairs=None, device="cpu", dtype="float32",
                                  batch_size=2)
        run(args)
        rep = json.loads((td / "out" / "report.json").read_text())
        good = rep["scores"]["perfect"]["en-de"]["bleu"]
        bad = rep["scores"]["garbled"]["en-de"]["bleu"]
        empty = rep["scores"]["empty"]["en-de"]["bleu"]
        print(f"\n[self-test] perfect={good:.2f} garbled={bad:.2f} empty={empty:.2f}")
        ok = True
        if good < 99.0:
            print("FAIL: copying the reference must score ~100 BLEU"); ok = False
        if bad >= good - 10.0:
            print("FAIL: the garbled negative control did not score materially lower"); ok = False
        if empty > 1.0:
            print("FAIL: empty hypotheses must score ~0"); ok = False
        if rep["protocol"]["sacrebleu_version"] in ("", None):
            print("FAIL: scorer version not recorded"); ok = False
        print("[self-test] " + ("PASS -- the scorer discriminates and the report is complete"
                                if ok else "FAIL"))
        return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", help="JSONL of {id,src_lang,tgt_lang,src,ref}")
    p.add_argument("--systems", help="JSON mapping name -> backend config")
    p.add_argument("--out", default="bakeoff_results")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--pairs", nargs="*", default=None, help="filter, e.g. en-de en-zh")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--self-test", action="store_true",
                   help="run the offline negative-control check and exit")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.data or not a.systems:
        p.error("--data and --systems are required (or use --self-test)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
