#!/usr/bin/env python3
"""Dump the facts about a local HF model repo that the port plan and the bake-off depend on.

Everything in `../PLAN.md`'s architecture table was marked *proxy* because the target repo was
gated. This script replaces guessing with measurement: it reads the real config, the real weight
index, and the real chat template, and writes `model_facts.json` so the numbers in the plan can be
traced to a command instead of to a sibling model's card.

Stdlib only for config/index parsing, so it runs before torch is installed. The tokenizer and
template-rendering checks need `transformers` and are skipped (loudly) if it is absent.

Usage:
    python inspect_model.py --model ~/git/translategemma-4b-it --out model_facts.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def read_safetensors_headers(path: Path) -> dict[str, dict]:
    """Parse only the JSON header of a safetensors file -- no tensor data, no torch needed."""
    with path.open("rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        if not 0 < n < 100_000_000:
            raise SystemExit(f"{path.name}: implausible header length {n}; is this an LFS pointer?")
        header = json.loads(fh.read(n))
    return {k: v for k, v in header.items() if k != "__metadata__"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="local HF repo directory")
    p.add_argument("--out", type=Path, default=Path("model_facts.json"))
    p.add_argument("--probe-pairs", nargs="*", default=["en-de", "en-fr", "en-zh", "en-cs"],
                   help="language pairs to test against the chat template")
    args = p.parse_args()

    root = args.model.expanduser()
    if not (root / "config.json").is_file():
        raise SystemExit(f"no config.json under {root}")
    cfg = json.loads((root / "config.json").read_text())
    text = cfg.get("text_config", cfg)

    facts: dict = {"model_path": str(root), "config": cfg, "warnings": []}

    # ---- tensors: real shapes and dtypes, grouped by component -------------------------
    tensors: dict[str, dict] = {}
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        facts["warnings"].append("no .safetensors found -- weights not downloaded?")
    for shard in shards:
        tensors.update(read_safetensors_headers(shard))

    groups: dict[str, dict] = {}
    for name, info in tensors.items():
        top = name.split(".")[0]
        if name.startswith("model.language_model") or name.startswith("language_model"):
            comp = "language_model"
        elif name.startswith("model.vision_tower") or name.startswith("vision_tower"):
            comp = "vision_tower"
        elif "multi_modal_projector" in name:
            comp = "mm_projector"
        else:
            comp = top
        g = groups.setdefault(comp, {"tensors": 0, "params": 0, "bytes": 0, "dtypes": Counter()})
        n = numel(info["shape"])
        g["tensors"] += 1
        g["params"] += n
        g["bytes"] += n * DTYPE_BYTES.get(info["dtype"], 2)
        g["dtypes"][info["dtype"]] += 1
    for g in groups.values():
        g["dtypes"] = dict(g["dtypes"])
        g["GiB"] = round(g["bytes"] / 2**30, 3)
    facts["components"] = groups
    facts["total_params"] = sum(g["params"] for g in groups.values())
    facts["lm_head_present"] = any("lm_head" in k for k in tensors)
    facts["qk_norm_present"] = {
        "q_norm": any("q_norm" in k for k in tensors),
        "k_norm": any("k_norm" in k for k in tensors),
    }
    # Both towers have a `.layers.0.`, so scope to the text tower or the suffix list mixes
    # SigLIP keys (fc1/out_proj/layer_norm1) into what looks like the decoder inventory.
    facts["layer0_keys"] = sorted(k for k in tensors
                                  if k.startswith("language_model.model.layers.0.")
                                  or k.startswith("model.language_model.layers.0."))
    if not facts["layer0_keys"]:
        facts["layer0_keys"] = sorted(k for k in tensors if ".layers.0." in k)
        facts["warnings"].append("no language_model.layers.0.* keys; layer0 list may mix towers")
    facts["norm_key_suffixes"] = sorted({k.split(".layers.0.")[-1] for k in facts["layer0_keys"]})
    facts["embed_tokens_shape"] = next(
        (i["shape"] for k, i in tensors.items() if k.endswith("embed_tokens.weight")), None)
    facts["lm_head_shape"] = next(
        (i["shape"] for k, i in tensors.items() if "lm_head" in k), None)

    # ---- architecture facts the port cares about ---------------------------------------
    layer_types = text.get("layer_types") or []
    facts["architecture"] = {
        "architectures": cfg.get("architectures"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "hidden_size": text.get("hidden_size"),
        "intermediate_size": text.get("intermediate_size"),
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "vocab_size": text.get("vocab_size"),
        "hidden_activation": text.get("hidden_activation"),
        "rms_norm_eps": text.get("rms_norm_eps"),
        "sliding_window": text.get("sliding_window"),
        "sliding_window_pattern": text.get("_sliding_window_pattern"),
        "layer_type_counts": dict(Counter(layer_types)),
        "rope_theta": text.get("rope_theta"),
        "rope_local_base_freq": text.get("rope_local_base_freq"),
        "rope_parameters": text.get("rope_parameters"),
        "max_position_embeddings": text.get("max_position_embeddings"),
        "attn_logit_softcapping": text.get("attn_logit_softcapping"),
        "final_logit_softcapping": text.get("final_logit_softcapping"),
        "tie_word_embeddings": text.get("tie_word_embeddings", cfg.get("tie_word_embeddings")),
        "has_vision_tower": "vision_config" in cfg,
    }

    gen_cfg = root / "generation_config.json"
    if gen_cfg.is_file():
        facts["generation_config"] = json.loads(gen_cfg.read_text())

    # ---- tokenizer / chat template: the part that silently breaks a harness ------------
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        facts["tokenizer"] = {
            "class": type(tok).__name__,
            "vocab_len": len(tok),
            "has_chat_template": bool(getattr(tok, "chat_template", None)),
            "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
            "bos_token": tok.bos_token, "pad_token": tok.pad_token,
        }
        # TranslateGemma's template demands structured content; a plain string raises. Prove
        # which form this model actually accepts rather than assuming from the model name.
        probes = {}
        for pair in args.probe_pairs:
            src, tgt = pair.split("-", 1)
            plain = [{"role": "user", "content": f"Translate to {tgt}: hello"}]
            structured = [{"role": "user", "content": [{
                "type": "text", "source_lang_code": src, "target_lang_code": tgt,
                "text": "hello"}]}]
            entry = {}
            for label, msg in (("plain_string", plain), ("structured", structured)):
                try:
                    rendered = tok.apply_chat_template(msg, tokenize=False,
                                                       add_generation_prompt=True)
                    entry[label] = {"ok": True, "rendered": rendered}
                except Exception as exc:
                    entry[label] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            probes[pair] = entry
        facts["chat_template_probes"] = probes
    except ImportError:
        if not any("transformers not installed" in w for w in facts["warnings"]):
            facts["warnings"].append("transformers not installed; skipped tokenizer/template checks")
    except Exception as exc:
        facts["warnings"].append(f"tokenizer/template check failed: {type(exc).__name__}: {exc}")

    args.out.write_text(json.dumps(facts, indent=2, ensure_ascii=False))
    a = facts["architecture"]
    print(f"[out] {args.out}")
    print(f"  arch        {a['architectures']}  layers={a['num_hidden_layers']} "
          f"hidden={a['hidden_size']} inter={a['intermediate_size']}")
    print(f"  heads       {a['num_attention_heads']}Q / {a['num_key_value_heads']}KV "
          f"head_dim={a['head_dim']}  vocab={a['vocab_size']}")
    print(f"  activation  {a['hidden_activation']}   layer_types={a['layer_type_counts']}")
    print(f"  lm_head     present={facts['lm_head_present']} shape={facts['lm_head_shape']}")
    for comp, g in sorted(facts["components"].items()):
        print(f"  {comp:16s} {g['params']/1e9:6.3f} B params  {g['GiB']:6.3f} GiB  {g['dtypes']}")
    for w in facts["warnings"]:
        print(f"  WARNING: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
