# TranslateGemma-4B-IT Dual-Die NPU Porting Plan (ESWIN EIC7700X / EIC7702)

> **Target**: [`litert-community/TranslateGemma-4B-IT`](https://huggingface.co/litert-community/TranslateGemma-4B-IT)
> (weight-only INT8 LiteRT `.task`, 3.9 GB) or its upstream
> [`google/translategemma-4b-it`](https://huggingface.co/google/translategemma-4b-it) SafeTensors.
> **Silicon**: `roma` (DeepComputing FML13V03), dual EIC7702 NPU, 8× SiFive P550 @ 1.4 GHz,
> MMZ **11.0 GiB/die** (22 GiB total; 27 GiB reconfiguration is possible — `findings/VRAM_RECONFIGURATION.md`).
> **Status**: **PLAN ONLY — nothing built, nothing measured.** Every number below is either a
> measurement transferred from `LFM3-1.7B` / `LFM2.5-8B-A1B` on this same board, or arithmetic
> from a config that is **not yet the target model's own** (see §2.1).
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
| 32 layers, 16 Q heads, 8 KV heads, vocab 256,000 | Gemma-3-4B text config: **34 layers, 8 Q heads, 4 KV heads, vocab 262,208** (§2.1) | Layer split, QKV geometry, KV sizing and LM-head slicing all change |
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
| 40-token sentence, 60-token source | **~12 – 14 s** | ~2.2 s prefill + ~10 s decode |
| Weight footprint (INT8) | **~3.88 GB total**, ~1.94 GB/die | §2.2 |
| KV at 8K context | **~290 MB** (FP16) / ~150 MB (INT8) | §3.3 — SWA makes this small |

**These are projections, not results.** The gate in Phase E is a measurement, and if it lands
below 3.0 tok/s the hybrid `TP=2` work moves from optional to required.

---

## 2. Architecture — Verified, Proxy, and Unknown

### 2.1 Provenance of every number (read this before trusting the table)

- The target repos are **gated** (Gemma licence). `google/translategemma-4b-it/raw/main/config.json`
  returns **HTTP 401** without an accepted licence and a token. This is a hard prerequisite (§6, Phase A0).
- The architecture below is therefore taken from a **public Gemma-3-4B mirror**
  (`unsloth/gemma-3-4b-it/config.json`, fetched 2026-11-24), on the basis that TranslateGemma-4B is a
  Gemma-3-4B fine-tune. **A fine-tune can change vocab size and special tokens.** Every row marked
  *(proxy)* must be re-read from the target's own `config.json` in Phase A before any export.
- Verified directly from the LiteRT model card: the artifact is `translategemma-4b-it-int8-web.task`,
  **3.9 GB**, described as *"int8 weights and float activations"*, targeted at MediaPipe Web, with
  reference benchmarks run at **KV cache size 1280**.

| Parameter | Value | Source | Hardware consequence |
| :--- | :--- | :--- | :--- |
| `model_type` | `gemma3_text` | proxy | Decoder-only; vision tower must be confirmed absent (§2.3) |
| `num_hidden_layers` | **34** | proxy | Split 17/17 across dies |
| `hidden_size` | 2560 | proxy | 10 × 256 — clean CMAC alignment |
| `intermediate_size` | 10240 | proxy | 40 × 256; GeGLU gate/up `2560→10240`, down `10240→2560` |
| `num_attention_heads` | **8** | proxy | Q dim = 8 × 256 = **2048**, not 4096 |
| `num_key_value_heads` | **4** | proxy | KV dim = 4 × 256 = **1024**; GQA 2:1 |
| `head_dim` | 256 | proxy | `query_pre_attn_scalar = 256` → scale 1/16 |
| `sliding_window` / `pattern` | **1024 / 6** | proxy | **29 SWA + 5 global** (global at layer idx 5, 11, 17, 23, 29) |
| `rope_theta` (global) | 1e6, `rope_scaling` linear ×8 | proxy | 131072 max position |
| `rope_local_base_freq` (SWA) | 1e4 | proxy | Two RoPE tables, selected per layer |
| `attn_logit_softcapping` | **null** | proxy | **Gemma-3 removed soft-capping** — do not port the Gemma-2 tanh caps |
| `final_logit_softcapping` | **null** | proxy | No output cap either |
| `hidden_activation` | `gelu_pytorch_tanh` | proxy | **GeGLU**, not SwiGLU (§5.3) |
| `rms_norm_eps` | 1e-6 | proxy | Gemma norm is `(1 + γ) · x / RMS(x)` — fold the `+1` at export |
| `vocab_size` | **262208** | proxy | **Not** a multiple of 256 → LM-head slicing needs padding (§4.2) |
| `max_position_embeddings` | 131072 | proxy | Compile KV for a chosen budget, not 128K (§3.3) |
| QK-norm (`q_norm`/`k_norm`) | expected present | **unverified** | Gemma-3 applies RMSNorm per head before RoPE; confirm in `modeling_gemma3.py` |
| `tie_word_embeddings` | expected true | **unverified** | Decides whether the LM head reuses `embedding.bin` |
| Chat template / language list | `<start_of_turn>` … `<end_of_turn>` | **unverified** | TranslateGemma uses a task-specific prompt; read it from the repo, do not invent it |

### 2.2 Parameter budget (arithmetic from the proxy config — recheck in Phase A)

| Component | Params |
| :--- | ---: |
| Attention / layer: q 2560×2048 + k 2560×1024 + v 2560×1024 + o 2048×2560 | 15.73 M |
| GeGLU / layer: gate + up + down, each 2560×10240 | 78.64 M |
| Norms / layer (~5 × 2560) | ~0.013 M |
| **× 34 layers** | **3.21 B** |
| Tied embedding / LM head: 262208 × 2560 | 0.671 B |
| **Total** | **~3.88 B** |

INT8 weights ≈ **3.88 GB**; per die ≈ **1.94 GB**. Embedding lookup stays on the host (mmap), but the
**LM head still streams 0.67 GB per token** — it is not free just because the table is shared.

### 2.3 Vision tower

Gemma-3-4B ships a SigLIP tower (27 layers, hidden 1152, ~0.4 B params). TranslateGemma is text-only.
**Confirm whether the checkpoint still contains `vision_tower.*` / `multi_modal_projector.*` and skip
them** — carrying them would waste ~0.4 GB of MMZ and confuse the layer index mapping.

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
- **Systems under test**, both already deployed on `roma` with OpenAI endpoints:
  `LFM2.5-8B-A1B` (`:8089`, 11–12 tok/s) and `LFM3-1.7B` (`:8088`, 8.96 tok/s), prompted for
  translation with the same instruction wording.
- **Sample**: ~20–50 sentences per pair across ≥4 pairs, deliberately including a mid/low-resource
  pair — that is where a dedicated MT model should earn its keep, and where a general model is
  most likely to fail.
- **Metrics**: `sacrebleu` BLEU + chrF, one signature for every system, recorded in the report.
  Per-language tokenizers (`zh`, `ja-mecab`) with a **loud** fallback if unavailable. Add COMET
  (`Unbabel/wmt22-comet-da`, public) only if BLEU is ambiguous — a ~2 GB download, so a second step.
- **Comparison bar — run the reference locally, do not quote published numbers.** Cross-paper BLEU
  is not comparable (test set, split, detokenization and scoring signature must all match), so the
  reference runs on a **CUDA box (RTX 3090, 24 GB)** in bf16 under the identical protocol:
  `google/translategemma-4b-it` if the licence is accepted, else `unsloth/gemma-3-4b-it` (same base,
  ungated) plus `facebook/nllb-200-distilled-600M` as a dedicated-MT yardstick. bf16 avoids adding a
  quantization confound to the reference side.
- **Harness**: [`bakeoff/`](bakeoff/) — `run_bakeoff.py` (hf + openai backends, one scorer, recorded
  protocol), `make_sample.py` (FLORES-200 → JSONL), `systems.example.json`, and `bakeoff/README.md`
  with the full setup for the GPU box. `--self-test` is a negative control and must pass first
  (verified: perfect 100.00 / garbled 5.24 / empty 0.00 BLEU).
- **Known confound, recorded not hidden**: the board systems are quantized INT8/INT16 while the
  reference is bf16. That is the correct *product* comparison, but it is not architecture-only.
- **Also record wall-clock per sentence** for each system, so the quality delta is weighed against
  the ~3× latency cost rather than in isolation.

**Gate / decision rule**: proceed to Phase A only if the existing models are *materially* worse on
the pairs we care about. If they are close, **stop** — the honest outcome is that this board already
translates well enough at 3× the speed, and the plan stays as reference. Write the result into this
file either way, including the negative result.

### Phase A0 — Access (blocker, needs the user; only if A-1 says proceed)
- [ ] Accept the Gemma licence on HF for `google/translategemma-4b-it` **and**
      `litert-community/TranslateGemma-4B-IT`; both are gated (confirmed: raw config → **401**).
- [ ] Confirm an HF token is available to the download tooling.

### Phase A — Architecture validation & golden oracle (host only)
- [ ] Read the **target's own** `config.json`; diff every row of §2.1 against the proxy. Record
      differences in this file before writing any exporter.
- [ ] Confirm: vision tower present/absent, `tie_word_embeddings`, QK-norm, exact vocab, special
      tokens, and the **TranslateGemma prompt template** (do not invent one).
- [ ] `inspect_translategemma.py`: parameter census, layer-type schedule (29 SWA / 5 global),
      per-tensor shapes.
- [ ] `inspect_and_golden.py`: PyTorch FP32 forward on a fixed translation prompt; save
      `golden_ref.bin` with per-layer hidden states, final logits and 4 greedy tokens.
- **Gate**: census matches §2.2 within rounding; golden reproduces across two runs bit-identically.

### Phase B — Export & compile
- [ ] Export static 4D opset-13 ONNX archetypes (`T=1`, `T=8`) per §4.2; **GeGLU** graph, not SwiGLU.
- [ ] Extract LiteRT INT8 weights/scales; tile with the proven NVDLA tiler; verify `maxdiff = 0`
      against a vendor-compiled reference where one exists.
- [ ] Calibrate activation boundaries on real text (§5.2), held-out eval set.
- [ ] Compile in the `simulator` container. **Grep every log for `has no graph` and count outputs** —
      EsAAC exits 0 on failure (HW-07). `-o` is ignored; outputs land in `<cwd>/model_files/`.
- **Gate**: EsSimulator cosine ≥ 0.999 per archetype vs PyTorch golden; resident count < 55/die.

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

### Phase F — Product surface
- [ ] CLI: `--source/--target/--input`, batch file mode, REPL.
- [ ] Register in `src/LFM3/lfm3_openai_server.py` (the existing gateway already handles cache
      telemetry, SSE aborts, `502/504` on backend death) rather than writing a new server.
- [ ] Translation quality check on a held-out WMT/Flores subset — **BLEU/COMET, not perplexity**;
      this is an MT model and PPL will not tell you whether translations are good.

---

## 7. Decisions Taken (2026-11-24)

1. **Bake-off first.** The port does **not** start until Phase A-1 shows a material quality gap
   between TranslateGemma and the models already running here. This is a gate, not a suggestion.
2. **Context budget: deferred to Phase A.** Decide after reading the target's own config and prompt
   template; 8K (~290 MB KV) is the working assumption, 32K (~671 MB) is affordable if document
   translation is the use case. Must be settled before Phase B, since KV length is compiled in.
3. **Weight source: the LiteRT `.task`.** Reuse Google's per-channel INT8 weights and scales; we
   calibrate only activation boundaries (§5.4). SafeTensors remains the fallback if the `.task`
   layout proves awkward.
4. **Still blocked on the user**: HF Gemma licence acceptance + token. Note this blocks *the port*,
   **not** the bake-off — Phase A-1 needs neither (see below).

---

## 8. References

- Errata: [`../../findings/HARDWARE_BUGS.md`](../../findings/HARDWARE_BUGS.md) (HW-01…HW-07)
- `FINDINGS.md`: §24 (calibration), §26/§27/§32/§35 (Class B + offset binding), §40–§45
  (surfaces, determinism, gate integrity), **§46 (INT8 attribution — the key accuracy input)**,
  §47 (decode/prefill optimizations), §50 (hybrid TP=2), §51 (T=8 + PLD), §52 (kernel mmap bug)
- Reference implementations: [`../LFM2.5-8B-A1B/`](../LFM2.5-8B-A1B/), [`../LFM3/`](../LFM3/)
- Runtime: [`../eswin_runtime/`](../eswin_runtime/) — `WorkerPool`, `DmaBufferSlice`, `prefix_cache.hpp`
