# Translation bake-off harness

Scores every system — the models already running on `roma` **and** a locally-run reference — against
the same human references, with the same scorer and the same recorded protocol. It exists to answer
one question before any porting work starts:

> Do LFM2.5-8B-A1B and LFM3-1.7B already translate well enough that porting TranslateGemma-4B
> (~4 tok/s, roughly 3× slower) is not worth it?

See `../PLAN.md` Phase A-1 for the decision rule. **Comparing our BLEU to a vendor's published BLEU
is not valid** — test set, split, detokenization and scoring signature must match — which is why the
reference is run here rather than quoted.

## Status: what is and is not verified

| Part | State |
| :--- | :--- |
| Scoring, reporting, negative control | **Tested.** `--self-test` passes on the 3090 box: perfect 100.00 / garbled 5.24 / empty 0.00 BLEU |
| Sample builder (`make_sample.py`) | **Tested** against a synthetic fixture, then on real FLORES-200 (120 samples, stride 33.73) |
| `fetch_flores.py` | **Tested.** 25,585,843 bytes, sha256 `b8b0b767…`, 204 devtest languages, manifest written |
| `inspect_model.py` | **Tested** on the real TranslateGemma checkpoint → `model_facts.json` |
| `probe_language_coverage.py` | **Tested.** 581 codes accepted / 0 rejected (bogus-code control correctly rejected); fertility measured for 48 languages → `language_coverage.json` |
| `setup_gpu_box.sh` | **Tested on the box.** torch 2.14.1+cu130, transformers 5.24.0, bf16 GPU-vs-CPU matmul err 0.1593 |
| `start_board_gateway.sh` | **Tested end-to-end.** `/v1/models` served to the GPU box through the tunnel |
| `openai` backend (board systems) | **Tested live** against LFM3-1.7B and LFM2.5-8B-A1B on `roma` |
| `hf` backend (GPU reference) | **Tested live** on the 3090: TranslateGemma bf16 and NLLB-600M, 120/120 each, 0 errors |

Run `--self-test` first on any new machine. It proves the scorer discriminates before you trust a
real number; a harness that cannot fail is worthless.

## Machine requirements

Reference models run in **bf16** (no quantization confound). An RTX 3090 (24 GB) fits all of these
comfortably, one at a time:

| Model | Weights in bf16 | Notes |
| :--- | ---: | :--- |
| `google/translategemma-4b-it` | ~8 GB | **gated** — the actual target |
| `unsloth/gemma-3-4b-it` | ~8 GB | ungated mirror of the same base |
| `facebook/nllb-200-distilled-600M` | ~1.2 GB | ungated dedicated-MT yardstick |

Batch size 8 at 256 new tokens is a few GB of activations on top; lower `--batch-size` if you see OOM.

## Reference box (checked 2026-11-24)

`ssh inukai@192.168.1.157` — inspected, nothing installed yet:

| | |
| :--- | :--- |
| GPU | RTX 3090, **24576 MiB**, sm_86, idle (50 MiB used, 1 % util) |
| Driver | 620.73.04 (CUDA 13.5) → **cu130** wheels |
| CPU / RAM | Ryzen 9 5900X, 24 threads / 125 GB (116 available) |
| Disk | 367 GB free on `/` (holds `/home`); **`/tmp` is a 13 GB tmpfs — never put the HF cache there** |
| OS / Python | Arch, kernel 7.3.5, Python **3.14.10** (3.12 also present), pip 26.2.2, `venv` OK |
| ML deps | none installed — torch/transformers/sacrebleu all missing |
| Network | huggingface.co reachable (HTTP 200); `roma:22` reachable → board endpoints can be tunnelled |

Python 3.14 is **not** a blocker: cp314 CUDA wheels exist (`torch-2.14.1+cu130-cp314-cp314-manylinux_2_28_x86_64.whl`,
verified against the live wheel index). Use `--python python3.12` if some optional dependency turns
out to lack a cp314 wheel.

## Setup (once, on the GPU box)

```bash
./setup_gpu_box.sh                 # venv + torch cu130 + HF/scoring stack + GPU smoke test
source ~/bakeoff-venv/bin/activate
export HF_HOME="$HOME/.cache/huggingface"     # disk, not the /tmp tmpfs
export HF_TOKEN=hf_xxx                        # gated models only, after accepting the Gemma licence
```

The script is idempotent, downloads no models, and writes only inside the venv. Its smoke test does
more than check `torch.cuda.is_available()`: it compares a bf16 GPU matmul against the CPU result and
fails if they disagree, because the availability flag alone has passed on broken installs.
Flags: `--venv PATH`, `--cuda cu126|cu128|cu130`, `--python python3.12`.

`transformers` must be recent enough to know `gemma3_text` (5.x is known to work). The harness
records the exact versions it used in `report.json`.

## Data (no licence needed)

FLORES-200 is public under CC-BY-SA. `fetch_flores.py` downloads, verifies and extracts it, writing
`flores200_manifest.json` (URL, bytes, SHA-256) so the data provenance is recorded and a re-run
rejects a corrupted cache:

```bash
python fetch_flores.py --dest ~/data
python make_sample.py --flores-dir ~/data/flores200_dataset/devtest \
    --pairs en-de en-fr en-zh en-cs --n 30 --out sample.jsonl
```

Sampling is evenly spaced across the whole devtest, not the first N lines, and the stride is printed
so the sample can be regenerated. Include at least one mid/low-resource pair (`en-cs`, `en-hi`,
`en-sw`) — that is where a dedicated MT model should earn its keep.

## Systems

Copy `systems.example.json` to `systems.json` and keep the systems you want. Keys beginning with `_`
are ignored, so the example can be copied as-is.

- `hf` — local model. Causal LMs use their own `chat_template`; NLLB/M2M seq2seq models use FLORES
  language codes with a forced target BOS. Greedy (`do_sample=False, num_beams=1`) everywhere.
- `openai` — an OpenAI-compatible endpoint, `temperature: 0`.

### Board topology — the ports are not interchangeable

**`roma:8088` and `roma:8089` are raw JSON-lines engines, not OpenAI endpoints.** Posting
`/v1/chat/completions` to them does not work. The OpenAI gateway is `src/LFM3/lfm3_openai_server.py`
(default `:8000`), which routes to the engines **by model name**:

```
roma      lfm3_v2 --int8 --tp2 --daemon 8088   +   lfm2_moe --daemon 8089
dev host  lfm3_openai_server.py --port 8000 --backend-host roma
dev → gpu ssh -R 127.0.0.1:8000:127.0.0.1:8000 inukai@192.168.1.157
```

The gateway cannot run on `roma`: the board has **pydantic 1.10** and the server uses v2 `ConfigDict`.
The GPU box has no route to the dev host and no SSH trust to `roma`, but the dev host trusts both —
hence the reverse tunnel. Every bind is loopback; nothing new is exposed to the LAN.

```bash
# on roma (engines take ~20–60 s to load weights)
cd /home/chri/models/LFM3-1.7B_TP2      && sudo ./lfm3_v2 --int8 --tp2 --daemon 8088
cd /home/chri/models/LFM2.5-8B-A1B_ENNP && sudo ./lfm2_moe --daemon 8089

# on the dev host — starts gateway + tunnel, verifies /v1/models from the GPU box
./start_board_gateway.sh
./start_board_gateway.sh --stop        # teardown (leaves board engines running)
```

## Run

```bash
python run_bakeoff.py --self-test                       # always first
python run_bakeoff.py --data sample.jsonl --systems systems.json \
    --out results/ --device cuda --dtype bfloat16 --batch-size 8
```

Useful flags: `--pairs en-de en-zh`, `--limit 40`, `--device cpu --dtype float32` (slow fallback).

Outputs in `--out`:
- `report.md` — the table to read: BLEU, chrF, n, seconds/sentence, tokenizer, plus recorded caveats.
- `report.json` — the same plus versions, sacrebleu signature, decoding settings, per-system errors.
- `hypotheses.json` — every translation, so a score can be audited by eye.

## Language coverage — acceptance is not capability

`probe_language_coverage.py` measures two things the model card does not tell you:

- **581 language codes are accepted by the chat template, 0 rejected**, while the card claims the
  model was trained on **55**. The template only validates against its name dictionary, so it will
  accept a language the model cannot translate and return fluent-looking garbage. Never build a
  user-facing language list from template acceptance — measure quality per pair first
  (`../PLAN.md` Phase F).
- **Per-script token cost varies ~3×.** English 34.2 tokens/sentence vs Khmer 103.5, Armenian 105.7,
  Lao 97.8. At a fixed tok/s that is a 3× latency difference. Byte-fallback is ~0, so this is real
  subword fragmentation, not an encoding bug.

## Reading the result honestly

- **n ≈ 30 per pair is noisy.** A BLEU gap under ~2 points is not evidence. Read chrF too, and look
  at the hypotheses when a gap is small.
- **The board models are quantized (INT8/INT16); the reference is bf16.** That is the right
  *product* comparison — it is what actually runs on `roma` — but it is not an architecture-only
  comparison. If the gap is small, quantization may be part of it.
- **Prompt wording can dominate the result.** Measured: prompting LFM3-1.7B with bare ISO codes
  ("from en to de") made it answer in **Dutch** — BLEU **0.37** on a 4-sentence smoke set. Using full
  language names ("from English into German"), as TranslateGemma's own template does, took the same
  model to **30.23** on the same sentences. `DEFAULT_PROMPT` therefore uses names via `LANG_NAME`.
  The prompt is recorded in the report; change it only deliberately, as a separate experiment.
- **TranslateGemma needs `chat_format: "translategemma"`.** Its template raises `TemplateError` on
  plain string content and requires `{type, source_lang_code, target_lang_code, text}`. Its own
  template supplies the instruction, so `prompt` is ignored for that system — the report says so.
  Every other system gets the identical `DEFAULT_PROMPT`.
- **zh/ja scoring needs the right tokenizer.** If `ja-mecab` is unavailable the harness falls back to
  `13a` and *says so in the report* — such a number is not comparable to published zh/ja results.
- **Latency is part of the decision.** `s/sentence` is measured per system; a small quality gain at
  3× the latency is usually not worth a port.

## Decision rule

Proceed with the TranslateGemma port only if the deployed models are **materially** worse on the
pairs that matter. Otherwise stop, and record the negative result in `../PLAN.md` — that is a
successful outcome of this experiment, not a failure.

## Result (2026-11-24)

Executed: 120 samples, 4 systems, 0 errors. Full table and decision in
[`../PLAN.md`](../PLAN.md) § Phase A-1 RESULT; raw evidence in [`results/`](results/).
Short version: the board is competitive on en-de/en-fr, behind on en-zh, and **collapses on en-cs**
(BLEU 4.82 / 2.92 vs 21.50). The gate is conditionally passed — it depends on which languages
matter.

To re-run everything from scratch: `./start_board_gateway.sh` on the dev host, then
`./reproduce.sh` here.
