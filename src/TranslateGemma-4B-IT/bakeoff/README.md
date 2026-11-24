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
| Scoring, reporting, negative control | **Tested.** `--self-test` passes: perfect 100.00 / garbled 5.24 / empty 0.00 BLEU |
| Sample builder (`make_sample.py`) | **Tested** against a synthetic line-aligned FLORES-shaped fixture |
| `openai` backend (board daemons) | **Untested** — written, not yet run against a live endpoint |
| `hf` backend (GPU reference) | **Untested** — no CUDA on the development host; first run is on the 3090 box |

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

## Setup (once, on the GPU box)

```bash
python3 -m venv ~/bakeoff-venv && source ~/bakeoff-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match the box's driver
pip install transformers accelerate sacrebleu sentencepiece protobuf
# optional, only for Japanese/Korean targets:
pip install mecab-python3 unidic-lite && python -m unidic.download

# gated models only: accept the Gemma licence on HF, then
export HF_TOKEN=hf_xxx
```

`transformers` must be recent enough to know `gemma3_text` (5.x is known to work). The harness
records the exact versions it used in `report.json`.

## Data (no licence needed)

FLORES-200 is public under CC-BY-SA. Download `flores200_dataset.tar.gz` from Meta's public release,
extract it, and build a sample:

```bash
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

The board daemons are not always running. Start them on `roma`, then reach them from the GPU box:

```bash
ssh -L 8088:127.0.0.1:8088 -L 8089:127.0.0.1:8089 roma
curl -s http://127.0.0.1:8088/v1/models    # confirm before a long run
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

## Reading the result honestly

- **n ≈ 30 per pair is noisy.** A BLEU gap under ~2 points is not evidence. Read chrF too, and look
  at the hypotheses when a gap is small.
- **The board models are quantized (INT8/INT16); the reference is bf16.** That is the right
  *product* comparison — it is what actually runs on `roma` — but it is not an architecture-only
  comparison. If the gap is small, quantization may be part of it.
- **Prompt wording matters** for the general models. It is recorded in the report; keep it identical
  across systems and change it only deliberately, as a separate experiment.
- **zh/ja scoring needs the right tokenizer.** If `ja-mecab` is unavailable the harness falls back to
  `13a` and *says so in the report* — such a number is not comparable to published zh/ja results.
- **Latency is part of the decision.** `s/sentence` is measured per system; a small quality gain at
  3× the latency is usually not worth a port.

## Decision rule

Proceed with the TranslateGemma port only if the deployed models are **materially** worse on the
pairs that matter. Otherwise stop, and record the negative result in `../PLAN.md` — that is a
successful outcome of this experiment, not a failure.
