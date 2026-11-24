# TranslateGemma-4B-IT Dual-Die NPU Porting Plan (ESWIN EIC7700X / EIC7702)

> **Target**: [`litert-community/TranslateGemma-4B-IT`](https://huggingface.co/litert-community/TranslateGemma-4B-IT)
> (weight-only INT8 LiteRT `.task`, 3.9 GB) or its upstream
> [`google/translategemma-4b-it`](https://huggingface.co/google/translategemma-4b-it) SafeTensors.
> **Silicon**: `roma` (DeepComputing FML13V03), dual EIC7702 NPU, 8× SiFive P550 @ 1.4 GHz,
> MMZ **11.0 GiB/die** (22 GiB total; 27 GiB reconfiguration is possible — `findings/VRAM_RECONFIGURATION.md`).
> **Status (2026-11-24)**: **No NPU code built yet.** Two things are now measured rather than
> assumed: (a) the **target checkpoint itself** — the user cloned `google/translategemma-4b-it` to
> the reference GPU box, so §2 is read from the real weights, not a proxy; and (b) the **Phase A-1
> bake-off harness**, which runs end to end on the RTX 3090 against the live board systems.
> Throughput figures remain transferred from `LFM3-1.7B` / `LFM2.5-8B-A1B` on this same board and
> are labelled as such — no TranslateGemma token has ever run on the NPU.
> **Reference plans**: [`../LFM2.5-8B-A1B/PLAN.md`](../LFM2.5-8B-A1B/PLAN.md) (structure and gates),
> [`../LFM3/PLAN.md`](../LFM3/PLAN.md) (dense-model lessons).
> **Errata that govern this port**: [`../../findings/HARDWARE_BUGS.md`](../../findings/HARDWARE_BUGS.md) HW-01…HW-07.

---

## 0. What Changed From the Previous Draft, and Why

The previous draft was written before the LFM3/LFM2.5 bring-up and before the errata catalog
existed. Six of its load-bearing claims are wrong or unsafe. They are corrected here rather than
quietly edited, because each one changes a design decision:

| Previous claim | Reality | Consequence |
| :--- | :--- | :--- |
| 32 layers, 16 Q heads, 8 KV heads, vocab 256,000 | **Measured from the target checkpoint**: 34 layers, 8 Q heads, 4 KV heads, vocab 262,208 (§2.1) | Layer split, QKV geometry, KV sizing and LM-head slicing all change |
| No sliding-window attention | **29 of 34 layers are SWA (window 1024), 5 global**, `sliding_window_pattern = 6` | Without this, attention is simply wrong; with it, KV is ~4× cheaper than assumed |
| "INT8 per-channel / symmetric" for the whole model | The published `.task` is **INT8 weights + float activations** (weight-only) | Do **not** quantize activations to INT8 — see §5, this is the single biggest accuracy decision |
| 5.0–9.0 tok/s, 3.5–6.0 s per sentence | Calibrated from two models on this board: **~4 tok/s**, **~12 s per 40-token sentence** (§1.2) | Sets expectations and the acceptance gate |
| "~2.43 GiB committed per die" as one allocation | **HW-03**: kernel truncates `mmap` ≥ 2.0 GiB — a 2.43 GiB blob silently maps 0.43 GiB | Weights must be split into < 2.0 GiB chunks (§3.2) |
| 32 per-layer `.model` files + 2 heads | Works, but wastes driver slots and re-streams nothing shareable | Route D shared Class B archetypes: **~10–14/die** (§4) |

Two things the old draft got right and are kept: the `(1 + γ)` Gemma RMSNorm fold, and
`gelu_pytorch_tanh` as the FFN activation. The second one has a consequence the draft missed —
**Gemma's FFN is GeGLU, not SwiGLU**, so the proven LFM3/LFM2.5 `mlp` archetype cannot be reused (§5.3).

---

## 1. Executive Summary

### 1.1 Feasibility: HIGH for correctness, MODERATE for speed — and slower than what already runs

TranslateGemma-4B is a dense Gemma-3-4B fine-tune. It fits this board comfortably and every
primitive it needs is already proven here. But it is **dense**, so it pays the full weight-stream
cost on every token, and it is ~2.3× the bytes/token of LFM3-1.7B and ~3.2× the *active* bytes of
LFM2.5-8B-A1B:

| Model (all on this board) | Bytes streamed / token | Measured decode | Status |
| :--- | ---: | ---: | :--- |
| LFM2.5-8B-A1B (MoE, EP=2) | ~1.22 GB | **11.3–12.7 tok/s** | shipped |
| LFM3-1.7B (dense, post-§47) | ~1.71 GB | **8.96 tok/s** | shipped |
| **TranslateGemma-4B (dense)** | **~3.88 GB** | **~4.0 tok/s (projected)** | this plan |

**Be explicit about the trade**: this port buys translation quality (55-language instruction-tuned
MT, presumably better than prompting a general model) at roughly **2–3× the latency of models
already running on the board**. If the goal is "translate text on `roma`", prompting LFM2.5-8B-A1B
is faster today and costs nothing to try. This plan is worth executing if *dedicated MT quality*
is the requirement — that is a product decision, not a hardware one, and it is worth making
before Phase B.

There is also no smaller sibling to fall back to: TranslateGemma ships at 4B/12B/27B, so ~4 tok/s
is the floor for this family on this SoC.

### 1.2 Calibrated throughput — derived from measured system bandwidth, not DRAM specs

Two independent models on this board converge on the same **effective end-to-end** streaming rate:

- LFM3-1.7B: `1.71 GB/token × 8.96 tok/s` = **15.3 GB/s**
- LFM2.5-8B-A1B: `1.22 GB/token × 12.67 tok/s` = **15.5 GB/s**

That agreement is the useful calibration — it already contains per-submit overhead, CPU attention,
cache maintenance and D2D cost, which raw-bandwidth projections omit. (Do **not** project from the
14 GB/s CPU-side STREAM figure or the 27–36 GB/s driver-side figure in isolation; §24 and §40.1 of
`FINDINGS.md` explain why both mislead in opposite directions.)

$$\text{TranslateGemma-4B decode} \approx \frac{15.4\text{ GB/s}}{3.88\text{ GB/token}} \approx \mathbf{3.97\text{ tok/s}}$$

| Metric | Projection | Basis |
| :--- | :--- | :--- |
| Decode, `PP=2` baseline | **3.5 – 4.2 tok/s** | 15.4 GB/s ÷ 3.88 GB/token |
| Decode, hybrid `TP=2` (§50) | **5.0 – 6.5 tok/s** *(target, unmeasured)* | MLP + LM head are ~85% of bytes and can aggregate; small ops must stay single-die (HW-05) |
| Prefill, `T=8` batched | **24 – 31 tok/s** | LFM3 measured 55.5–72.1 tok/s at 1.71 GB/token, scaled by 2.3× bytes |
| 40-token sentence, 60-token source | **~12 – 14 s** | ~2.2 s prefill + ~10 s decode — **Latin only, see below** |
| Non-Latin sentence (lo/km/hy/am) | **~20 – 28 s** | measured 1.9–3.1× the tokens/sentence of English (Phase F.2) |
| Weight footprint (INT8) | **~3.88 GB total**, ~1.94 GB/die | §2.2 |
| KV at 8K context | **~290 MB** (FP16) / ~150 MB (INT8) | §3.3 — SWA makes this small |

**These are projections, not results.** The gate in Phase E is a measurement, and if it lands
below 3.0 tok/s the hybrid `TP=2` work moves from optional to required.

**Per-script latency is not a detail.** tok/s is roughly script-independent, but *tokens per
sentence* is not: measured on FLORES, Lao/Khmer/Armenian sentences carry ~3× the tokens of English
ones (Phase F.2). Any user-facing latency promise, UI timeout, or batch ETA must be computed from
the target language's measured token count, not from a single Latin-derived constant.

---

## 2. Architecture — Measured from the Target Checkpoint

### 2.1 Provenance of every number (read this before trusting the table)

**Status changed 2026-11-24: the target checkpoint is now available and every row below is measured,
not proxy.** The gate that made this section speculative is cleared.

- The user cloned the real repo to the reference GPU box: `inukai@192.168.1.157:~/git/translategemma-4b-it`
  (HF `google/translategemma-4b-it`, commit `10042cb`). Both safetensors shards are real payloads,
  not LFS pointers: 4,961,251,752 + 3,639,026,128 bytes.
- Every number here is reproducible with
  [`bakeoff/inspect_model.py`](bakeoff/inspect_model.py) → `model_facts.json`:
  ```bash
  python bakeoff/inspect_model.py --model ~/git/translategemma-4b-it --out model_facts.json
  ```
  It parses the safetensors headers directly (no torch needed) and probes the chat template.
- **The proxy was right on every architectural row.** That is a useful result, not a wasted step:
  the Gemma-3-4B mirror was a sound stand-in. What the proxy could *not* tell us — tied embeddings,
  the surviving vision tower, and the prompt contract — is now settled below.
- Still from the LiteRT model card (unchanged, and still the Phase A0 export candidate):
  `translategemma-4b-it-int8-web.task`, **3.9 GB**, *"int8 weights and float activations"*,
  reference benchmarks at **KV cache size 1280**.

| Parameter | Value | Source | Hardware consequence |
| :--- | :--- | :--- | :--- |
| `architectures` | `Gemma3ForConditionalGeneration` | **measured** | Multimodal wrapper, **not** a plain causal LM (§2.3) |
| `model_type` | `gemma3` / text `gemma3_text` | **measured** | Load with `AutoModelForImageTextToText`; `AutoModelForCausalLM` rejects this config |
| `num_hidden_layers` | **34** | **measured** | Split 17/17 across dies |
| `hidden_size` | 2560 | **measured** | 10 × 256 — clean CMAC alignment |
| `intermediate_size` | 10240 | **measured** | 40 × 256; GeGLU gate/up `2560→10240`, down `10240→2560` |
| `num_attention_heads` | **8** | **measured** | Q dim = 8 × 256 = **2048**, not 4096 |
| `num_key_value_heads` | **4** | **measured** | KV dim = 4 × 256 = **1024**; GQA 2:1 |
| `head_dim` | 256 | **measured** | `query_pre_attn_scalar = 256` → scale 1/16 |
| `sliding_window` / `pattern` | **1024 / 6** | **measured** | `layer_types` counted: **29 sliding + 5 full** |
| `rope_theta` (global) | 1e6, linear factor **8.0** | **measured** | `rope_parameters.full_attention`; 131072 max position |
| `rope_local_base_freq` (SWA) | 1e4 | **measured** | Two RoPE tables, selected per layer |
| `attn_logit_softcapping` | **null** | **measured** | **Gemma-3 removed soft-capping** — do not port the Gemma-2 tanh caps |
| `final_logit_softcapping` | **null** | **measured** | No output cap either |
| `hidden_activation` | `gelu_pytorch_tanh` | **measured** | **GeGLU**, not SwiGLU (§5.3) |
| `rms_norm_eps` | 1e-6 | **measured** | Gemma norm is `(1 + γ) · x / RMS(x)` — fold the `+1` at export |
| `vocab_size` | **262208** | **measured** | **Not** a multiple of 256 → LM-head slicing needs padding (§4.2) |
| `max_position_embeddings` | 131072 | **measured** | Compile KV for a chosen budget, not 128K (§3.3) |
| QK-norm (`q_norm`/`k_norm`) | **present** | **measured** | `self_attn.{q,k}_norm.weight` exist per layer; RMSNorm per head before RoPE |
| `tie_word_embeddings` | **tied (confirmed)** | **measured** | **No `lm_head.weight` in the checkpoint**; only `embed_tokens [262208, 2560]`. LM head reuses `embedding.bin` |
| Attention biases | **absent in the text tower** | **measured** | 13 tensors/layer, all `.weight`. The `q/k/v_proj.bias` in the file belong to SigLIP — do not fuse them |
| Tokenizer | `GemmaTokenizer`, len **262145** | **measured** | 63 unused pad slots below `vocab_size` 262208; slice arithmetic must use 262208 |
| EOS | `[1, 106]` (`<eos>`, `<end_of_turn>`) | **measured** | Stop on **both**; `generation_config.json` |
| Sampling default | `do_sample=true, top_k=64, top_p=0.95` | **measured** | Must be overridden to greedy for reproducible comparison |
| Chat template | structured content **required** | **measured** | See §2.4 — a plain string raises `TemplateError` |

### 2.2 Parameter budget — measured from the safetensors headers

| Component | Params | BF16 size |
| :--- | ---: | ---: |
| `language_model.*` (34 layers + tied embedding) | **3.880 B** | 7.228 GiB |
| `vision_tower.*` (SigLIP, 27 layers) | **0.417 B** | 0.776 GiB |
| `multi_modal_projector.*` | 0.003 B | 0.005 GiB |
| **Total checkpoint** | **~4.30 B** | ~8.01 GiB |

The earlier ~3.88 B arithmetic estimate for the text tower was exact. INT8 text weights ≈ **3.88 GB**;
per die ≈ **1.94 GB**. Embedding lookup stays on the host (mmap), but the **LM head still streams
0.67 GB per token** — tied does not mean free.

### 2.3 Vision tower — present, and must be dropped

**Confirmed present**, contrary to the earlier "TranslateGemma is text-only" assumption. The
checkpoint ships the full Gemma-3 multimodal wrapper:

- `vision_tower`: SigLIP, 27 layers, hidden 1152, intermediate 4304, image 896, patch 14 → **0.417 B
  params / 0.776 GiB BF16**.
- `multi_modal_projector`: 2 tensors, plus `image_token_index` 262144, `mm_tokens_per_image` 256,
  `boi/eoi_token_index` 255999/256000.

Translation never exercises it. **Skip both at export**: carrying them wastes ~0.78 GiB of MMZ and
shifts the layer index mapping. Note the tensor-name trap this creates: both towers have a
`.layers.0.`, so an exporter that matches on that substring alone will silently pick up SigLIP
weights. Scope to `language_model.model.layers.N.`.

### 2.4 Prompt contract — measured, and load-bearing

TranslateGemma's `chat_template.jinja` **rejects plain string content**. It requires exactly one
structured item:

```python
{"role": "user", "content": [{"type": "text", "source_lang_code": "en",
                              "target_lang_code": "de", "text": "..."}]}
```

Verified by probe on all four bake-off pairs: plain string → `TemplateError` 4/4; structured → OK 4/4.
Bare codes (`en`, `de`, `fr`, `zh`, `cs`) resolve; the template maps `_`→`-` and looks up a language
*name*, emitting "You are a professional English (en) to German (de) translator…". The port must
reproduce this prompt byte-for-byte or the fine-tune's behaviour will not transfer.

**This is not a cosmetic detail.** In a 4-sentence smoke run, prompting the board's LFM3-1.7B with
bare codes ("from en to de") made it answer in **Dutch** — BLEU **0.37**. Spelling out full language
names, as TranslateGemma's own template does, took the same model to BLEU **30.23** on the same four
sentences. Any bake-off number obtained with a lazy prompt measures the prompt, not the model.

---

## 3. Memory Layout — Designed Around HW-02 and HW-03

### 3.1 Topology (11 GiB/die MMZ, 9.4 GiB host RAM)

```
[ NUMA 0 / Die 0 ]                                  [ NUMA 1 / Die 1 ]
 MMZ 11.0 GiB                                        MMZ 11.0 GiB
 • layers 00–16 weights, INT8   ~1.60 GiB            • layers 17–33 weights, INT8  ~1.61 GiB
 • LM head slices (half vocab)  ~0.34 GiB            • LM head slices (half vocab) ~0.34 GiB
 • KV: 15 SWA rings + 2–3 global ~0.15 GiB           • KV: 14 SWA rings + 2–3 global ~0.15 GiB
 • activation/logit surfaces    ~0.02 GiB            • activation/logit surfaces   ~0.02 GiB
 ─────────────────────────────────────────           ─────────────────────────────────────────
 committed ≈ 2.11 GiB / 11.0 GiB                     committed ≈ 2.12 GiB / 11.0 GiB

[ Host RAM 9.4 GiB ]
 • embedding.bin mmap FP16  262208 × 2560 × 2 = 1.34 GiB (zero-copy lookup)
 • SentencePiece tokenizer  ~20 MiB
 • engine + workers          ~150 MiB
```

### 3.2 HW-03 is a hard constraint on this model, not a footnote

`eswin_rsvmem_heap_mmap` sign-extends `vma_size` at `0xffffffff80d00f86` (`sext.w a3, s2`).
A **2.11 GiB** per-die allocation is above the 2.0 GiB boundary and would **silently map only
0.11 GiB**. The previous draft's "2.43 GiB committed" would have hit this exactly.

Required, copied from the LFM2.5 mitigation:
1. Split each die's weights into **chunks < 2.0 GiB** (`m_w_blob[2][2]` is sufficient here:
   ~1.94 GiB of layer weights + ~0.34 GiB of head, or 2 × ~1.1 GiB), addressed via `w_slice(die, off, size)`.
2. **Abort on any MMZ allocation or `mmap` failure** — never fall back to `posix_memalign`.
3. `POSIX_FADV_DONTNEED` every 64 MiB **while reading `weights_die*.bin` only**, never on `.kvb`
   prefix-cache files (that rule is what keeps ~8.8 GiB of host RAM free).

### 3.3 KV cache — SWA changes the budget completely

Per layer per token: `4 KV heads × 256 dim × 2 (K,V) × 2 B` = **4096 B**.

| Plane | Geometry | FP16 bytes |
| :--- | :--- | ---: |
| 29 SWA layers, ring of 1024 | 29 × 1024 × 4096 | **121.6 MB (fixed, context-independent)** |
| 5 global layers @ 8K | 5 × 8192 × 4096 | 167.8 MB |
| 5 global layers @ 32K | 5 × 32768 × 4096 | 671 MB |

So 8K costs ~290 MB total, not the ~0.5 GiB/die the old draft assumed for a *smaller* context.
INT8 KV (the LFM3 SWAR path) halves it again. **Compile the global KV for a declared budget**
(8K working assumption, decision deferred to Phase A per §7) and clamp `prompt + generation` to it — the Issue #47 corruption class is exactly
what happens when this is left implicit (`FINDINGS.md` §5, §11).

### 3.4 HW-02: flush is whole-allocation and NUMA-local

`ES_SYS_MemFlushCache(fd)` takes **no range**. Above 1 MiB it flushes only the target `nid`'s CPU
caches. Therefore:
- **Pin the filling thread to Core 0 (Die 0) / Core 4 (Die 1)** around every weight `memcpy` +
  `flush_cache()` in `init()`, then restore OpenMP affinity.
- **Size activation/logit surfaces to the measured write extent**, not to the driver's reported
  entry. `ModelInfo.output_sizes[0]` returns a **2 MiB bucket** for any tensor > 4 KiB (§41.1) and
  is not a tensor size. Getting this wrong cost LFM3 **58.7 ms/token** (§47.1).
- Zero-prime DMA surfaces on reset (HW-06): NVDLA reads stale tail bytes between tensor end and
  descriptor end, which breaks run-1 determinism (§45.3).

---

## 4. Loadable Inventory — Route D Archetypes (HW-04)

### 4.1 Why not 34 per-layer models

The driver ceiling is **62 resident loadables/die**, and the 63rd load followed by unload/submit
**Oopses the kernel** (`destroy_frame` dereferencing `ERR_PTR(-EINVAL)`), requiring a reboot.
Per-layer models would fit (17 + head slices), but they buy nothing: identical geometries can share
one Class B loadable and select weights by `DevBuf.offset` — proven bit-exact on this board
(§26, §27, §32, §35).

### 4.2 Proposed inventory (per die)

| Archetype | Geometry | Count |
| :--- | :--- | ---: |
| `attn_qkv_t1` / `_t8` | `[1,2560,1,1] → [1,4096,1,1]` (q 2048 + k 1024 + v 1024) | 2 |
| `attn_out_t1` / `_t8` | `[1,2048,1,1] → [1,2560,1,1]` | 2 |
| `geglu_t1` / `_t8` | `[1,2560,1,1] → [1,2560,1,1]`, gate/up 10240 + GELU-tanh + mul + down | 2 |
| `lm_head_16k` slices | `[1,2560,1,1] → [1,16384,1,1]` | 8–9 |
| **Total** | | **~14–15 / 62** |

Gate at **< 55**, never near 62.

**Vocab alignment**: 262208 is **not** a multiple of 256 (262208 = 1024×256 + 64). Sixteen
16,384-wide slices cover 262,144; the remaining 64 rows need a 17th slice padded to 256 channels,
or pad the vocab to 262,400 up front. Either is fine — but decide it explicitly and record it in
`manifest.json`, because a silently truncated vocab drops the last tokens (which include the
`<end_of_turn>` region in some Gemma tokenizers).

### 4.3 Prefill batching and HW-01

`T=1` prefill re-streams all weights per prompt token — for a 60-token source that is ~233 GB and
~15 s before generation even starts. Batched prefill is mandatory.

**But HW-01 constrains the batch shape**: at 1.50 GHz / 1050 mV, Die 0 shows an array-wide dynamic
IR-drop / Fmax droop when **8/8 token slots switch simultaneously** on `W16A16 down_proj`, striking
both PEC column #0 (`t%8 ∈ {0,1}`) and #2 (`t%8 ∈ {4,5}`). Verified mitigations, in order of preference:

1. **`kT8SafeSlots = {0,1,2,3,6,7}`** — pack ≤ 6 tokens per `T=8` dispatch, zero-pad slots {4,5}.
   `0 / 51,200` submits across 16 randomized + worst-case toggle seeds at full clock.
2. Cap Die 0 to 1.04 GHz @ 900 mV (`0/2,000`, but ~30% throughput loss).

**Do not assume TranslateGemma inherits LFM3's immunity.** LFM3's `mlp_t64`/`mlp_t8` scored
`0/25,600`, but TranslateGemma's FFN is **10240 wide vs 7680**, i.e. a larger simultaneous switching
load, and HW-01 is pattern- and geometry-dependent. **Phase D must run `stress_hw01_probe` over
every TranslateGemma archetype on both dies before any long generation is trusted.** Also avoid
`*_t64` MLP on Die 0 entirely: HW-07 records a 4-pass M-loop compiler bug there.

---

## 5. Quantization Strategy — the Decision That Decides Accuracy

### 5.1 What `FINDINGS.md` §46 proved (and it is directly transferable)

Full attribution on LFM3-1.7B, host-simulated against the same golden:

| Configuration | Min-layer cosine | Logits cosine |
| :--- | ---: | ---: |
| FP32 baseline | 1.00000000 | 1.00000000 |
| **INT8 weights only** (per-channel + INT16 `w2`) | **0.99727** | **0.99890** |
| **INT8 activations/boundaries only** | **0.71388** | **0.83899** |
| Both (= the deployed all-INT8 package) | 0.69336 | 0.85852 |

**Weight quantization is innocent. Activation/boundary quantization is the entire problem.**
Two mechanisms were isolated: cubed input kurtosis on a gated projection (84–90% of INT8 input
channels rounding to zero), and static input scaling clipping position `t=0` — which then poisons
the whole prompt through the attention sink.

### 5.2 Therefore: W8A16, not W8A8

The published `.task` is already **INT8 weights + float activations**, which is exactly the regime
§46 shows is safe. Adopt the recipe that LFM2.5 Phase E verified on silicon
(`0.99837211` logits cosine, `4/4` greedy):

- Weights **INT8 per-channel** (`quantized_method = "per_channel"`; `per_tensor` **SIGSEGVs** EsAAC).
- `/Conv.data_type = "int8"`, **`model_info.output_data_type = ["int16"]`** — setting
  `/Conv.data_type="int16"` also SIGSEGVs (HW-07).
- **`dyntok` INT16** boundaries with calibrated `truncate` shifts; watch `CvtPrecision_QuantM`
  **±32,767 saturation** (HW-07) — that is what forced `sh=25/27` on LFM2.5.
- **Never exclude BOS/`t=0` from calibration.** §46.3 shows `skip_bos=True` produced a threshold
  that clips position 0 by up to 2× and destroyed the prompt. If a BOS sink outlier must be
  excluded, use the DropBOS *RMS* treatment from LFM2.5 Phase E (exclude >3× median outliers from
  `s_x`/`in_t` while bounding `y_norm_max`), not a blanket position skip.
- Calibrate on **real activations from a real corpus**, not 512 tokens and not synthetic noise,
  and **evaluate on held-out text** — the LFM3 calibrator scored PPL on its own calibration
  sentences and reported a pass that did not exist (§46.3.2).

### 5.3 GeGLU is not SwiGLU — a new archetype is required

Gemma's FFN is `down( gelu_tanh(gate(x)) * up(x) )`. The proven LFM3/LFM2.5 `mlp` archetype is
`down( silu(gate(x)) * up(x) )` = `Sigmoid` + `Mul`. **They are not interchangeable**, and the
weight blobs cannot be reused across them.

- `eswin_compiler`'s `lut_generator.py` already emits Tanh/SiLU/Sigmoid SDP LUTs (688-byte
  `_lut_dev`), so GELU-tanh is expressible — but the fused graph and its `CvtPrecision_QuantM`
  layout must be built and **verified against a PyTorch GeGLU golden**, not assumed.
- Gemma's `(1 + γ)` RMSNorm fold is a weight-side transform at export; keep it out of the runtime.
- **No soft-capping** (both caps are `null` in Gemma-3) — do not port Gemma-2's tanh caps.

### 5.4 Reuse the published INT8 weights instead of re-quantizing *(decided: this is the path)*

The `.task` already contains per-channel INT8 weights and scales. Our NVDLA weight tiler is proven
byte-exact against EsAAC's own output (`maxdiff = 0`, §39), so the cheap path is:

**extract LiteRT INT8 weights + scales → tile into NVDLA layout → calibrate only the activation
boundaries.** That skips weight re-quantization entirely and gives a third-party cross-check on our
scales. Fall back to SafeTensors + our own per-channel quantization only if the `.task` layout
proves awkward — and if so, §46 says per-channel INT8 weights are safe, so the risk is low.

---

## 6. Roadmap

Each phase has a gate that can fail. Following the LFM3 lesson (§42), **gates must be able to
fail**: assert on counts and log contents, never on exit status alone.

### Phase A-1 — Quality bake-off (GATE: decides whether this port happens at all)

The point is to find out whether a dedicated MT model actually beats what already runs, **before**
spending weeks on a ~3× slower one. It does not need TranslateGemma's weights, so the HF gating
does not block it.

- **References, not the gated model**: score against **human references** from a public test set —
  FLORES-200 devtest (CC-BY-SA, 200 languages) or a WMT test set. This measures absolute translation
  quality, which is the question that matters; agreement with TranslateGemma would not.
- **Systems under test**, both already deployed on `roma`: `LFM2.5-8B-A1B` and `LFM3-1.7B`,
  prompted for translation with the same instruction wording. **Reach them through the OpenAI
  gateway (`:8000`), not the engine ports** — `:8088`/`:8089` speak JSON-lines and will not answer
  `/v1/chat/completions`. `bakeoff/start_board_gateway.sh` brings up the whole chain.
- **Sample**: ~20–50 sentences per pair across ≥4 pairs, deliberately including a mid/low-resource
  pair — that is where a dedicated MT model should earn its keep, and where a general model is
  most likely to fail.
- **Metrics**: `sacrebleu` BLEU + chrF, one signature for every system, recorded in the report.
  Per-language tokenizers (`zh`, `ja-mecab`) with a **loud** fallback if unavailable. Add COMET
  (`Unbabel/wmt22-comet-da`, public) only if BLEU is ambiguous — a ~2 GB download, so a second step.
- **Comparison bar — run the reference locally, do not quote published numbers.** Cross-paper BLEU
  is not comparable (test set, split, detokenization and scoring signature must all match), so the
  reference runs on a **CUDA box (RTX 3090, 24 GB)** in bf16 under the identical protocol. The user
  supplied `inukai@192.168.1.157` and cloned the real `google/translategemma-4b-it` there, so the
  actual target runs as the reference — no ungated stand-in needed.
  `facebook/nllb-200-distilled-600M` is the dedicated-MT yardstick. bf16 avoids adding a
  quantization confound to the reference side.
- **Harness**: [`bakeoff/`](bakeoff/) — `reproduce.sh` runs the whole thing; individually,
  `setup_gpu_box.sh` (venv + GPU smoke test), `fetch_flores.py` (data + SHA-256 manifest),
  `make_sample.py` (FLORES-200 → JSONL), `inspect_model.py` (measured model facts),
  `start_board_gateway.sh` (board chain, run on the dev host), and `run_bakeoff.py` (hf + openai
  backends, one scorer, recorded protocol). `systems.bakeoff.json` pins the run.
  `--self-test` is a negative control and must pass first
  (verified on the 3090: perfect 100.00 / garbled 5.24 / empty 0.00 BLEU).
- **Known confound, recorded not hidden**: the board systems are quantized INT8/INT16 while the
  reference is bf16. That is the correct *product* comparison, but it is not architecture-only.
- **Also record wall-clock per sentence** for each system, so the quality delta is weighed against
  the ~3× latency cost rather than in isolation.

**Gate / decision rule**: proceed to Phase A only if the existing models are *materially* worse on
the pairs we care about. If they are close, **stop** — the honest outcome is that this board already
translates well enough at 3× the speed, and the plan stays as reference. Write the result into this
file either way, including the negative result.

#### A-1 RESULT — executed 2026-11-24, 120 samples, 0 errors on every system

Run: FLORES-200 devtest, 30 sentences/pair, evenly spaced (stride 33.73 of 1012), greedy everywhere,
sacrebleu 2.6.0. Reference in bf16 on the RTX 3090; board systems INT8/INT16 on `roma` through the
OpenAI gateway. Evidence: [`bakeoff/results/`](bakeoff/results/) (`report.md`, `report.json`,
`hypotheses.json`). Reproduce with `bakeoff/reproduce.sh`.

| pair | TranslateGemma-4B (bf16, 3090) | NLLB-600M (bf16, 3090) | LFM3-1.7B (roma) | LFM2.5-8B-A1B (roma) |
| :--- | ---: | ---: | ---: | ---: |
| en-de | 28.84 | 33.01 | **34.39** | 32.28 |
| en-fr | 36.00 | **38.45** | 30.04 | 34.40 |
| en-zh | **34.24** | 20.57 | 26.74 | 17.32 |
| en-cs | **21.50** | 21.66 | 4.82 | 2.92 |
| s/sentence | 0.30 | 0.05 | 5.43 | 6.14 |

(BLEU. **chrF confirms the large gaps but reorders the close ones** — on en-fr it puts
TranslateGemma first (63.45 vs NLLB 62.48) where BLEU puts NLLB first, and on en-zh it ranks LFM2.5
above NLLB. Treat the sub-2-point orderings as unresolved; see `report.md` for both metrics.)

**The answer is pair-dependent, not a single verdict:**

- **en-de / en-fr: the board is already competitive.** LFM3 *beats* TranslateGemma on en-de by
  5.6 BLEU (34.39 vs 28.84) and edges NLLB by 1.4 (within noise). On en-fr LFM2.5 is within noise
  of TranslateGemma (34.40 vs 36.00, −1.6), though both board models trail NLLB by 4–8. Porting a
  ~3× slower model for these pairs buys little or nothing.
- **en-zh: material gap.** 34.24 vs 26.74 (LFM3) / 17.32 (LFM2.5) — 7.5 to 16.9 BLEU.
- **en-cs: the board collapses.** 21.50 vs **4.82 / 2.92**. This is not a scoring artifact — the
  hypotheses were read. LFM3 emits malformed Czech (`4 měsícových malých myšů`, `nejsou diabety`,
  `u policích`, `Turke`); LFM2.5 emits near-gibberish with encoding damage
  (`ek mamy muzy, které do návodu nezaříčené`). TranslateGemma and NLLB are fluent. Exactly the
  mid-resource failure the plan predicted.

**Two harness bugs found and fixed before these numbers were trusted** (both would have produced
confidently wrong conclusions):

1. **Prompt language codes.** With "from en to de", LFM3 answered in **Dutch**: BLEU **0.37**.
   Full language names took it to **30.23** on the same 4 sentences (§2.4). The final en-de score
   of 34.39 is the honest one.
2. **Wrong port.** `systems.example.json` pointed the OpenAI backend at `:8088`/`:8089`, which are
   JSON-lines engines. Corrected to the `:8000` gateway.

**Confound, recorded not hidden**: reference is bf16 on a 3090, board is quantized on the NPU. This
is the correct *product* comparison. The `s/sentence` column is **not** the port projection — a
TranslateGemma port to this board is estimated at ~12 s per 40-token sentence (§1.2), i.e. slower
than either board system, not faster.

**Decision**: the gate is **conditionally passed** — proceed only if Czech-class mid-resource
languages or Chinese are in scope. For Western-European translation the honest answer is **stop**.
Which languages matter is a product question for the user, not something to assume.

### Phase A0 — Access (partly cleared 2026-11-24)
- [x] **HF safetensors checkpoint obtained.** The user cloned `google/translategemma-4b-it` to
      `inukai@192.168.1.157:~/git/translategemma-4b-it` (commit `10042cb`, both shards real payloads).
      The PyTorch path is no longer blocked.
- [ ] Accept the licence for `litert-community/TranslateGemma-4B-IT` — the **LiteRT `.task` is still
      gated** and is a separate download. Only needed if Phase B chooses the pre-quantized route
      (§5.1) instead of quantizing the safetensors ourselves.
- [ ] Confirm an HF token is available to the download tooling (only for the LiteRT artifact).

### Phase A — Architecture validation & golden oracle (host only)
- [x] Read the **target's own** `config.json` and diff every row of §2.1 against the proxy.
      **Result: no architectural differences**; all rows now measured. See §2.1.
- [x] Confirm vision tower (**present**, 0.417 B — drop it), `tie_word_embeddings` (**tied**, no
      `lm_head.weight`), QK-norm (**present**), exact vocab (**262208**, tokenizer len 262145),
      special tokens (EOS `[1, 106]`), and the prompt template (**structured content required**, §2.4).
- [x] Parameter census, layer-type schedule (**29 SWA / 5 global** counted from `layer_types`),
      per-tensor shapes — done by [`bakeoff/inspect_model.py`](bakeoff/inspect_model.py) →
      `model_facts.json`, rather than a separate `inspect_translategemma.py`.
- [ ] `inspect_and_golden.py`: PyTorch FP32 forward on a fixed translation prompt; save
      `golden_ref.bin` with per-layer hidden states, final logits and 4 greedy tokens.
- **Gate**: census matches §2.2 within rounding; golden reproduces across two runs bit-identically.

### Phase B — Export & compile
- [ ] **Drop the vision tower at export.** Select `language_model.model.layers.N.*` only. Both
      towers have a `.layers.0.`, so a substring match on that alone silently exports SigLIP (§2.3).
      Assert the exported tensor count is **444** = `34 × 13` layer tensors + `embed_tokens` +
      final `model.norm`, out of 883 in the file (437 SigLIP + 2 projector are dropped).
- [ ] Export static 4D opset-13 ONNX archetypes (`T=1`, `T=8`) per §4.2; **GeGLU** graph, not SwiGLU.
      `opset_version=13, dynamo=False, do_constant_folding=True`; no external `.data` (HW-07 SIGSEGV).
- [ ] **Tied LM head**: there is no `lm_head.weight` (§2.1). Bind the LM-head slices to the *same*
      `embedding.bin` bytes via `DmaBufferSlice` offsets rather than materialising a second
      0.67 GB copy — this is the single biggest MMZ saving available in this port.
- [ ] Fold Gemma's `(1 + γ)` RMSNorm at export; QK-norm is a **separate** per-head RMSNorm before
      RoPE and must not be folded into the QKV projection.
- [ ] Weights: prefer **W8A16 from the SafeTensors** (§5.1, revised decision 3). If the LiteRT
      `.task` is used instead, extract its per-channel INT8 scales and verify `maxdiff = 0` against
      a vendor-compiled reference where one exists.
- [ ] Calibrate activation boundaries on real text (§5.2), held-out eval set, **per script** — see
      Phase F; a Latin-only calibration set will mis-scale CJK/Indic boundaries.
- [ ] Compile in the `simulator` container via `/ipc` (zero-copy). **Grep every log for
      `has no graph` and count outputs** — EsAAC exits 0 on failure (HW-07). `-o` is ignored;
      outputs land in `<cwd>/model_files/`.
- **Gate**: EsSimulator cosine ≥ 0.999 per archetype vs PyTorch golden; resident count < 55/die;
      exported tensor census exactly 444.

### Phase C — Runtime engine
- [ ] Reuse `src/eswin_runtime` rather than re-implementing: `WorkerPool` (per-die process
      isolation, HW-04/HW-05), `DmaBufferSlice` weight-offset binding (§32), `prefix_cache.hpp`
      (`LFMKVB01`, WAL, GDSF eviction) if persistent translation memory is wanted, and the
      existing sampler/tokenizer.
- [ ] SWA ring + global KV with **two RoPE tables** (1e4 local / 1e6 global ×8 linear).
- [ ] `set_device` **once** per worker at init; `SCHED_OTHER` + explicit NUMA affinity (HW-05).
- [ ] Chunked weights < 2 GiB + `POSIX_FADV_DONTNEED` on weight reads only (HW-03).
- [ ] NUMA-pinned fill+flush; exact-geometry surfaces; zero-prime on reset (HW-02/HW-06).
- **Gate**: host build clean; `--verify-golden` plumbing runs end to end in fallback mode.

### Phase D — Silicon bring-up & errata sweep
- [ ] Deploy; run `--verify-golden` with **DETERMINISM / SENSITIVITY / RESTORE** integrity checks
      (the LFM3 gate: re-run must be bit-identical; corrupting 1 MiB of weights must move the
      metrics; restoring must reproduce). A gate that cannot fail is worthless.
- [ ] **`stress_hw01_probe` over every TranslateGemma archetype, both dies, ≥16 seeds**, `slots=all`
      vs `safe6`, at 1.50 GHz. This is mandatory: the FFN is wider than anything swept so far.
- [ ] Long-context determinism at 4K/8K, `dmesg` clean, `setDevice` count zero in `journalctl`.
- **Gate**: min-layer ≥ 0.95, logits ≥ 0.995, 4/4 greedy, `0` HW-01 failures under the chosen slot
      policy, no kernel Oops.

### Phase E — Throughput
- [ ] Measure decode/prefill; compare against §1.2. Instrument master-vs-driver time per submit
      (the §40.1 method) so any shortfall is attributable, not guessed.
- [ ] If decode < 3.0 tok/s, implement **hybrid `TP=2`** (§50): parallelize only GeGLU + LM head,
      keep small ops single-die (cross-die ioctl lock ≈ 0.35 ms, HW-05).
- **Gate**: ≥ 3.5 tok/s decode `PP=2`, or ≥ 5.0 tok/s with hybrid `TP=2`; sentence latency recorded.

### Phase F — Multilingual capability matrix (the "many languages" requirement)

The user's scope is **many languages**, which makes this a first-class phase rather than a final
sanity check. Two measured facts drive it:

**F.1 — The template accepts 581 language codes; the model was trained on 55.**
Measured by [`bakeoff/probe_language_coverage.py`](bakeoff/probe_language_coverage.py):
**581 accepted, 0 rejected**, with a bogus-code negative control correctly rejected. The model card
says an unsupported code "will raise an error" — in practice it only raises for codes absent from
its name dictionary, which is far larger than the trained set. **The template will happily accept a
language the model cannot translate and return fluent-looking garbage.** Acceptance is therefore
*not* a capability signal, and the web UI must never derive its language list from it.

**F.2 — Decode cost is per token, and scripts differ by ~3×.** Measured fertility on FLORES devtest
(20 sentences/language, `language_coverage.json`):

| script | tokens/char | mean tokens/sentence | vs English |
| :--- | ---: | ---: | ---: |
| en (Latin) | 0.218 | 34.2 | 1.0× |
| de (Latin) | 0.237 | 45.6 | 1.3× |
| zh (Han) | 0.660 | 39.5 | 1.2× |
| ja (Jpan) | 0.554 | 42.2 | 1.2× |
| ko (Hangul) | 0.559 | 45.9 | 1.3× |
| he (Hebrew) | 0.474 | 62.0 | 1.8× |
| am (Ethiopic) | 0.607 | 65.7 | 1.9× |
| lo (Lao) | 0.527 | 97.8 | **2.9×** |
| km (Khmer) | 0.472 | 103.5 | **3.0×** |
| hy (Armenian) | 0.547 | 105.7 | **3.1×** |

Byte-fallback pieces are ~0 everywhere (3 in Khmer), so the tokenizer covers these scripts properly
— the cost is genuine subword fragmentation, not encoding failure. **At the projected ~4 tok/s, an
Armenian or Khmer sentence is ~26 s, not ~12 s.** Latency claims and UI timeouts must be per-script.

Tasks:
- [ ] Extend the bake-off to a **language matrix**: ≥20 target languages spanning every script above
      (Latin, Cyrillic, Greek, Han, Kana, Hangul, Arabic, Hebrew, Devanagari, Bengali, Tamil, Thai,
      Lao, Khmer, Ethiopic, Georgian, Armenian), en→X and X→en, n≥30/pair, same scorer/signature.
- [ ] Produce `languages.json` — a **measured capability manifest**: per pair, BLEU/chrF, mean
      tokens/sentence, projected seconds/sentence, and a `supported: true/false` verdict against an
      explicit quality bar. Suggested bar: chrF ≥ 45 **and** BLEU ≥ 15 vs the bf16 reference on the
      same sample; below that, mark `degraded` and do not advertise it as supported.
- [ ] **Script correctness checks beyond BLEU**: Unicode NFC normalisation, no mojibake (the board's
      LFM2.5 Czech output showed encoding damage), correct RTL handling for ar/he/fa, no stray
      `<0xNN>` byte-fallback tokens in output, and no leakage of the instruction preamble.
- [ ] Re-run activation calibration (§5.2) with a **script-balanced** corpus; verify per-script
      cosine does not degrade relative to Latin.
- **Gate**: every language advertised in the UI has a measured pass in `languages.json`; no
      language is advertised on template acceptance alone; per-script latency recorded.

### Phase G — Board web server (final milestone)

Expose the translation engine on `roma` as a LAN web service, modelled on
[`src/lfm3_harness/`](../lfm3_harness/) (zero-build SPA + FastAPI + systemd), not on a new framework.

**G.0 — Platform constraint, measured.** `roma` has **FastAPI 0.101 / pydantic 1.10.14**. The LFM
harness runs there because it **never declares pydantic models** — it handles plain dicts. By
contrast `src/LFM3/lfm3_openai_server.py` uses v2 `ConfigDict` and therefore *cannot* run on the
board (that is why the bake-off gateway runs on the dev host). **The translation server must follow
the harness pattern: no pydantic v2 APIs.** Do not "fix" this by upgrading the board's pydantic —
that would break the existing harness.

- [ ] **CLI first**: `translategemma_v2 --source en --target cs --input file.txt`, batch file mode
      and a REPL, so the engine is usable and debuggable before any HTTP exists.
- [ ] **Engine daemon**: `translategemma_v2 --daemon <port>`, JSON-lines, weights resident in
      dual-die MMZ, mirroring `lfm3_v2`'s daemon contract (turn telemetry, cache stats, clean
      `SIGINT` teardown, no leaked KV files).
- [ ] **Relationship to the existing gateway**: the translation daemon speaks the same JSON-lines
      contract as `lfm3_v2`, so it can *also* be registered as a backend in
      `src/LFM3/lfm3_openai_server.py` for free OpenAI compatibility on the dev host. The board-side
      server below is the product surface; the gateway shim is a convenience, not a duplicate
      implementation.
- [ ] **Server** `src/TranslateGemma-4B-IT/server.py`: FastAPI, zero-build SPA, no pydantic models.
      Endpoints:
      - `GET  /healthz`, `GET /v1/models`
      - `GET /v1/languages` → serves the **measured** `languages.json` from Phase F, including
        `degraded` entries flagged as such. Capability-gated exactly like the harness gates `look`.
      - `POST /v1/translate` `{text, source, target}` → `{text, tokens, seconds, cache}`; rejects
        unsupported pairs with `400` and a clear reason rather than emitting garbage.
      - `POST /v1/translate/stream` → SSE token stream with abort-on-disconnect.
      - `POST /v1/translate/batch` → document/line batch with per-line progress.
      - OpenAI-compatible `POST /v1/chat/completions` shim so existing clients (and the bake-off
        harness) can drive it unchanged.
- [ ] **Prompt construction server-side**: build the structured TranslateGemma template (§2.4)
      exactly, including full language names. Never let the caller supply a raw prompt that bypasses
      it — the en-de Dutch incident (§2.4) is what happens when the instruction is loose.
- [ ] **Web UI** (`web/index.html`, `app.js`, `styles.css`, zero build): source/target selectors
      populated from `/v1/languages`, swap button, live token stream, per-request latency and
      token counts, and a visible warning when a pair is `degraded`. **Fonts must cover every
      advertised script** (CJK, Indic, Khmer/Lao, Ethiopic, Armenian, RTL) — verify rendering, do
      not assume the browser default font covers them.
- [ ] **Deploy**: `deploy/translategemma.service` + `start_roma_translategemma.sh`, following the
      harness deploy pattern; document `sudo`/udev requirements for `/dev/npu*`.
- [ ] **Tests**: host-side offline suite with a mock daemon (the harness's
      `test_openai_prefix_telemetry.py` pattern) **plus a live `roma` suite** covering every
      advertised language, SSE abort, backend-death `502/504`, and clean teardown
      (`PORTS_FREE`, `setDevice=0`, clean `dmesg`).
- **Gate**: live LAN verification on `roma` for ≥20 languages; UI renders every advertised script;
      unsupported pair rejected cleanly; no kernel Oops; teardown leaves no resident models.

---

## 7. Decisions Taken (2026-11-24)

1. **Bake-off first — done, and the gate is passed.** Phase A-1 ran on 2026-11-24 (120 samples,
   4 systems, 0 errors). The board is competitive on en-de/en-fr but collapses on Czech and trails
   on Chinese. The user's scope is **many languages**, so the port **proceeds**. Result and evidence
   in § Phase A-1 RESULT and [`bakeoff/results/`](bakeoff/results/).
2. **Context budget: 8K working assumption, unchanged but now justified.** The target's
   `max_position_embeddings` is 131072, but translation is sentence/paragraph-scoped and 29 of 34
   layers are SWA-1024 rings whose cost is fixed regardless of context. 8K ≈ 290 MB KV; 32K ≈ 671 MB
   is affordable if document translation becomes the use case. Must be settled before Phase B —
   KV length is compiled into the graphs, and `manifest.json` must declare it honestly.
3. **Weight source: revised — SafeTensors + our own W8A16, not the LiteRT `.task`.** Two reasons.
   (a) The SafeTensors checkpoint is **already on the reference box**, while the `.task` is still
   gated; choosing it removes the last access blocker. (b) §46 established that INT8 *weights* are
   innocent (logits cosine 0.99890) while **activation/boundary quantization** is what collapses
   accuracy (0.83899). The `.task` is weight-only INT8 with float activations, so its weights buy
   us little that we cannot reproduce, and the accuracy work is on the activation side either way.
   The proven recipe here is **W8A16 + INT16 dyntok**. Revisit only if the `.task` layout turns out
   to carry calibration data we cannot regenerate.
4. **Multilingual is a measured capability, not an assumption.** The template accepts 581 codes but
   the model was trained on 55 (Phase F.1). Nothing may be advertised to a user without a measured
   pass in `languages.json`. This mirrors the harness rule: never advertise an unavailable tool.
5. **The board web server follows the LFM harness pattern, not the OpenAI gateway pattern.**
   `roma` has pydantic 1.10; the harness works because it declares no pydantic models. Upgrading the
   board's pydantic to run the gateway would break the existing harness — so the new server avoids
   v2 APIs instead (Phase G.0).
6. **No longer blocked on the user for access.** The HF checkpoint is present. Only the optional
   LiteRT `.task` remains gated, and decision 3 makes it non-essential.

---

## 8. References

- Errata: [`../../findings/HARDWARE_BUGS.md`](../../findings/HARDWARE_BUGS.md) (HW-01…HW-07)
- `FINDINGS.md`: §24 (calibration), §26/§27/§32/§35 (Class B + offset binding), §40–§45
  (surfaces, determinism, gate integrity), **§46 (INT8 attribution — the key accuracy input)**,
  §47 (decode/prefill optimizations), §50 (hybrid TP=2), §51 (T=8 + PLD), §52 (kernel mmap bug)
- Reference implementations: [`../LFM2.5-8B-A1B/`](../LFM2.5-8B-A1B/), [`../LFM3/`](../LFM3/)
- Runtime: [`../eswin_runtime/`](../eswin_runtime/) — `WorkerPool`, `DmaBufferSlice`, `prefix_cache.hpp`
