# YOLO26 Dual-Die NPU Vision Plan (ESWIN EIC7700X / EIC7702)

> **Target**: Ultralytics **YOLO26** (`n` and `s` first), **detection + instance segmentation**,
> static `1×3×640×640`, INT8.
> **Silicon**: `roma` (DeepComputing FML13V03), dual EIC7702 NPU, 8× SiFive P550, MMZ **11.0 GiB/die**.
> **Status (2026-11-24)**: **No NPU code built yet.** What *is* measured: the exported ONNX op
> inventory of every candidate, their arithmetic counted from the graph, the vendor YOLOv3
> performance anchor, and the DSP kernel catalogue. Everything else is labelled a projection.
> **Supersedes**: the YOLO11 draft. Directory renamed `src/yolov11/` → `src/yolo26/` on user decision.
> **Reference plans**: [`../LFM2.5-8B-A1B/PLAN.md`](../LFM2.5-8B-A1B/PLAN.md) (structure/gates),
> [`../TranslateGemma-4B-IT/PLAN.md`](../TranslateGemma-4B-IT/PLAN.md) (evidence-first discipline).
> **Errata that govern this port**: [`../../findings/HARDWARE_BUGS.md`](../../findings/HARDWARE_BUGS.md) HW-01…HW-07.

---

## 0. What Changed From the YOLO11 Draft, and Why

The previous draft was written before the LFM3/LFM2.5 bring-up, before the errata catalog, and
before any vision graph was actually exported and inspected. Eleven load-bearing claims were wrong
or unanchored. They are corrected here rather than quietly edited, because each changes a decision.

| Previous claim | Reality (source) | Consequence |
| :--- | :--- | :--- |
| Target YOLO11 | **YOLO26**: +1.4 mAP (n) / +1.6 (s) at **fewer** FLOPs, DFL-free, NMS-free path (§1.1) | Better accuracy *and* less work; user chose the switch |
| "130–180 FPS single-die, >70% compute utilization" | **Unanchored.** Only measured vision point: full YOLOv3 @416 = 65.86 GFLOPs in 15.93 ms = **4.13 TFLOP/s = 41.4%** of one die (§1.2) | Nano models are overhead-bound, not TOPS-bound. FPS becomes a measurement gate |
| "DFL → CMAC" | DFL is a **softmax** over 16 bins + integral projection. **Softmax is DSP-only** (`NPU_OPERATIONS.md` §4) | YOLO26 removes DFL entirely — a real lowering win, not a cosmetic one |
| "C2PSA → CMAC + SDP Softmax" | The NPU has **no softmax**. Measured: 2 Softmax nodes fall to DSP in every candidate | Attention blocks cost DSP dispatches; budget them |
| Export `opset=17` | EsAAC SIGSEGVs above opset 13 and on external `.data` (HW-07) | **opset 13, static, folded constants** — already verified to export cleanly |
| "`es_nn_runtime` ioctl driver" | Real ABI: `ES_NPU_*` in `libedla_runtime.so.1.0`, `ES_SYS_*` in **`libes_memory.so`**, `/dev/npu0`,`/dev/npu1` | Use `src/eswin_runtime`, not an invented API |
| Dual-die "zero mutual contention" | Vendor runtime keeps **process-global** device state; two dies in one process → `0xA00F6046`. Cross-die ioctl lock ≈ **0.35 ms** (HW-05) | One `WorkerDaemon` **process per die**, NUMA-pinned |
| No errata awareness | HW-01 IR-drop, HW-02 cache maintenance, HW-04 residency, HW-06 stale tails all apply | Each gets an explicit gate below |
| "NMS on RISC-V RVV" | DSP NMS kernels exist (`libes_nms_v2.so`); **YOLO26 e2e removes NMS altogether** | The e2e head deletes the entire host post-processing stage |
| "500 COCO images, KL divergence" | FINDINGS §46: **activation boundary** quantization is what destroys accuracy; `per_tensor` quant-stats **SIGSEGVs EsAAC** | Per-channel symmetric weights, `int8_step = threshold/127`, calibration validated by mAP not by KL alone |
| No residency budget | **62 models/die ceiling**; the 63rd load fails and the next unload **Oopses the kernel** (HW-04) | Loadable count is a hard design constraint (§6) |

---

## 1. Executive Summary

### 1.1 Why YOLO26 — measured, not asserted

Published COCO val @640 (Ultralytics docs, fetched 2026-11-24) and **our own graph-counted arithmetic**:

| Model | mAP 50-95 | Params | GFLOPs (counted) | Nodes | NPU ops | DSP ops | Output |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| YOLO11n | 39.5 | 2.6 M | **6.512** | 320 | 303 | 4 | `[1,84,8400]` |
| **YOLO26n** | **40.9** (40.1 e2e) | 2.4 M | **5.419** | 368 / 384 | 350 / 351 | 4 | `[1,84,8400]` / **`[1,300,6]`** |
| YOLO26s | **48.6** (47.8 e2e) | 9.5 M | **20.749** | 368 / 384 | 350 / 351 | 4 | same |
| YOLO12n | 40.6 | 2.6 M | 7.5 (pub.) | 484 | 459 | **11** | `[1,84,8400]` |
| **YOLO26n-seg** | — | — | **8.979** | 416 / 436 | 395 / 396 | 6 | `[1,300,38]` + `[1,32,160,160]` |
| YOLO11n-seg | — | — | 9.561 | 355 | 337 | 4 | `[1,116,8400]` + `[1,32,160,160]` |

Reproduce: [`bakeoff/export_and_inventory.py`](bakeoff/export_and_inventory.py) → `bakeoff/inventory.json`.
Our counted GFLOPs agree with the published figures to ~2%, which validates the counter.

**YOLO12 was rejected on measurement**: 9 Softmax nodes vs 2, all DSP-only. Ultralytics themselves
recommend YOLO11 or YOLO26 for production and keep YOLO12 for benchmarking. RT-DETR/D-FINE were not
pursued for the same reason — a transformer decoder is softmax + Gather, neither of which the NPU has.

### 1.2 Performance — an honest floor, not a promise

The only measured vision throughput on this board is the vendor end-to-end YOLOv3 loadable:

- `end2endyolov3s416_batch1_int8_npu_b1.model`, **15.93 ms** Die 0 / 16.15 ms Die 1 (FINDINGS §1).
- Its ONNX (`EIC7x_Release_20250730_nn/sample/yolov3/model/`, 247.7 MB FP32 ≈ 61.9 M params, i.e.
  **full YOLOv3**, not tiny) counts **32,932,037,632 MACs = 65.864 GFLOPs**, 0 unresolved nodes.
- ⇒ **4.13 TFLOP/s effective, 41.4% of one die's ~9.995 TOPS INT8 peak.**

Applying that same effective rate gives a **compute-only floor**:

| Model | GFLOPs | Compute floor @4.13 TFLOP/s | Implied FPS (floor) |
| :--- | ---: | ---: | ---: |
| YOLO26n | 5.419 | **1.31 ms** | 763 |
| YOLO26s | 20.749 | **5.02 ms** | 199 |
| YOLO11n | 6.512 | 1.58 ms | 632 |

**These floors are not predictions, and Phase 0 has now tested the reasoning behind them.** The
original worry was that fixed per-submit costs would dominate a nano graph. **That mechanism was
wrong**: EsAAC fuses a 167-node trunk into **2 submodels** (FINDINGS §53.4), so dispatch count is
small. What actually limits a nano detector here is **compiler op coverage and DSP placement** —
stock exports do not compile at all, and a DSP op in an SRAM task will not load (§53.2–53.5).

The measured small-graph point is now available: yolov8n backbone, FP16 @640, **4.5721 ms =
218.72 FPS** at **13.8% of one die's FP16 peak** — far below the large INT8 model's 41.5%, yet ample
in absolute terms. **Do not carry a utilization percentage across model size or precision.**

### 1.3 Feasibility verdict

**HIGH for the backbone/neck, MODERATE for the end-to-end tail.** 351 of 384 nodes map to NPU
engines. The 4 DSP ops (2 Softmax, 2 Resize) have kernels. Of the 24 "unlisted" ops, **22 have a
verified DSP kernel** (§2.3); only `Split` and `Expand` are unresolved and both are usually
metadata/broadcast. Nothing here resembles the LLM ports' hard problems — no KV cache, no RoPE, no
2 GiB weight blobs, no bandwidth wall.

---

## 2. Measured Architecture & Hardware Lowering

### 2.1 YOLO26n end-to-end graph, by engine (opset 13, static 640, simplify=True)

| Engine | Ops | Count |
| :--- | :--- | ---: |
| **NPU** | Conv 102, Mul 90, Sigmoid 88, Concat 24, Add 21, Reshape 12, Transpose 5, MatMul 4, MaxPool 3, Sub 1, Flatten 1 | **351** |
| **DSP** | Softmax 2, Resize 2 | 4 |
| **Unlisted** | Split 12, GatherElements 3, Slice 2, TopK 2, Expand 2, ReduceMax 1, Mod 1, Div 1 | 24 |
| **Metadata** | Unsqueeze 4, Cast 1 | 5 |

Two things worth noting:

- **SiLU is decomposed into `Sigmoid` + `Mul`** (88 + 90 nodes). Both are NPU SDP — LUT and eltwise.
  This is the good case: no `GELU`, which *is* DSP-only. The activation story is entirely on-array.
- **Only 102 Convs behind 384 nodes.** Loadable count after EsAAC fusion — not node count — is what
  drives submit overhead and residency. Phase 0 must report it.

### 2.2 What the NPU cannot do (from `findings/NPU_OPERATIONS.md` §4)

`Softmax`, `LayerNormalization`, `RMSNormalization`, `Gather`, `ScatterND`, `GELU` → **DSP only**.
`Resize` → HAE or DSP. Everything else in this graph is native.

### 2.3 DSP kernel availability — verified against the actual catalogue

Checked in `deep/rootfs-esssim/home/eswin/dsp_kernels/` (372 plugins):

| Op needed | Kernel present | File |
| :--- | :--- | :--- |
| Softmax | yes | `libes_onnx_softmax_*.so` |
| Resize | yes | `libes_crop_and_resize_f16f16_{bilinear,nearest}_{chw,hwc}.so` |
| TopK | **yes** | `libes_onnx_topk_f16f16.so`, `libes_onnx_topk_s8s8.so`, `libes_topk_s16*.so` |
| GatherElements | **yes** | `libes_onnx_gather_elements.so` |
| ReduceMax | yes | `libes_onnx_reduce_max_s8s8.so`, `_s16s16.so` |
| Mod | yes | `libes_onnx_mod_f16f16.so`, `_i32i32.so` |
| Slice | yes | `libes_onnx_slice.so` |
| Div | yes | `libes_onnx_div_s8s8.so`, `_f16f16.so` |
| **Split** | **no kernel found** | Likely RUBIK/metadata (zero-copy). **Verify in Phase B.** |
| **Expand** | **no kernel found** | Likely broadcast fold. **Verify in Phase B.** |

**Detection-output kernels exist for YOLOv3/v4/v5/v6/v7/v8/v9/v11, damo_yolo, ppyoloe, yolo5face,
ssd — but not for YOLO26.** `libes_detection_out_{f16f16,f16f32,s16f16,s16f32}_yolov11.so` are
present. This matters for head choice (§3).

---

## 3. Head Choice — the Decision That Shapes the Whole Port

YOLO26 ships two heads. This is the single most consequential design choice in the plan.

| | one-to-many (default) | **one-to-one (end-to-end, `nms=False`)** |
| :--- | :--- | :--- |
| Output | `[1, 84, 8400]` | **`[1, 300, 6]`** |
| Elements read back per frame | **705,600** | **1,800** (**392× less**) |
| Host work | anchor decode + confidence filter + NMS | threshold filter only |
| mAP (n) | 40.9 | 40.1 (−0.8) |
| Extra ops | — | TopK 2, GatherElements 3, ReduceMax 1, Expand 2, Mod 1 |
| Vendor DSP post-proc kernel | none for YOLO26; YOLO11's expects **DFL**, which YOLO26 removed | **not needed** |

**Decision: build the end-to-end head first.** Reasoning:

1. **HW-02 makes readback expensive.** MMZ `NoCache` reads are 10–60 MB/s; `Cached` is 1.74–2.89 GB/s
   with explicit invalidate/flush. 705,600 elements is ~0.7 MB (INT8) to ~2.8 MB (FP32) *per frame*,
   plus cache maintenance over the whole allocation. At 60 FPS that is a real bandwidth and CPU
   budget. 1,800 elements is ~7 KB and effectively free.
2. **It deletes the host NMS stage entirely** — the stage the YOLO11 draft spent a whole section
   optimising with RVV. Not needing it beats optimising it.
3. **The one-to-many fallback is worse than it looks**: there is no YOLO26 detection-out DSP kernel,
   and the YOLO11 kernel cannot be assumed compatible because **YOLO26 removed DFL**, changing the
   box encoding the kernel decodes. Reusing it would need reverse-engineering the kernel's ABI.
4. Cost: −0.8 mAP and 5 extra selection ops, all of which have DSP kernels except `Expand`.

**Fallback**: if EsAAC cannot lower the selection tail, compile the **backbone+neck only** and run
the one-to-many head's decode+NMS on the host (or via `libes_nms_v2.so`). Keep this as an explicit
branch, not a silent degradation.

### 3.2 Segmentation — measured, and it reverses the readback advantage

Segmentation is in scope (user request). Exported and inventoried the same way
(`bakeoff/inventory_seg.json`):

| Variant | GFLOPs | Outputs | Elements read back / frame |
| :--- | ---: | :--- | ---: |
| YOLO26n det **e2e** | 5.419 | `[1,300,6]` | **1,800** |
| YOLO26n-seg **e2e** | **8.979** | `[1,300,38]` + `[1,32,160,160]` | **830,600** |
| YOLO26n-seg default | 8.979 | `[1,116,8400]` + `[1,32,160,160]` | 1,793,600 |
| YOLO11n-seg (either) | 9.561 | `[1,116,8400]` + `[1,32,160,160]` | 1,793,600 |

**The proto tensor dominates everything**: `[1,32,160,160]` = 819,200 elements = **98.6%** of the
e2e seg readback, ~3.2 MB FP32 or ~0.8 MB INT8 **per frame**. Segmentation e2e reads back **461×**
more than detection e2e. The end-to-end head still helps (830,600 vs 1,793,600, 2.16× less), but it
can no longer make readback "effectively free" — HW-02 is back in play for seg.

Two new lowering facts, both verified against the catalogue:

- **`ConvTranspose` ×1** appears (proto upsampling). It is **not in the NPU op matrix**, but DSP
  kernels exist: `libes_conv_transpose_s8s8_clip.so`, `libes_conv_transpose_s8s8_lut.so`.
  **Both are `s8s8` only — no FP16 variant found.** So the proto upsample must be INT8, or be
  re-expressed as `Resize` + `Conv`. Decide in Phase G, do not assume.
- **`Resize` count rises 2 → 4** in seg (extra proto upsampling), so DSP dispatch count grows.
- Mask assembly (`coeffs @ proto`) is a MatMul; `libes_onnx_matmul_{f16f16,s8s8}.so` exist, so it
  can go to DSP rather than the P550. On the CPU it is `N_keep × 32 × 25600` MACs — ~16 M for 20
  kept instances, which is not free at video rates.

**Design consequence**: for segmentation, prefer **INT8 proto + DSP mask assembly**, keep the proto
buffer `Cached`, and threshold detections *before* assembling masks so the matmul is over kept
instances only. Do not port the FP32 mask path from a GPU reference implementation.

---

## 4. Memory Layout — Much Easier Than the LLM Ports

| Item | Size | Note |
| :--- | ---: | :--- |
| YOLO26n INT8 weights | **~2.4 MB** | 2.4 M params. **HW-03 (2 GiB mmap truncation) is irrelevant here** |
| YOLO26s INT8 weights | ~9.5 MB | Still three orders of magnitude below the LLM blobs |
| Input frame `1×3×640×640` | 1.23 MB uint8 / 4.9 MB FP32 | Prefer uint8 into SDP input normalisation |
| Peak feature maps | tens of MB | 640×640 stride-2 stem is the largest; budget in Phase B from the compiled surfaces |
| Output (e2e) | **7.2 KB** FP32 | vs 2.8 MB for one-to-many |
| Seg proto `[1,32,160,160]` | **3.2 MB** FP32 / 0.8 MB INT8 | **per frame** — dominates seg readback (§3.2) |

Consequences:
- **No weight chunking, no `POSIX_FADV_DONTNEED` streaming, no bandwidth wall.** The entire model
  fits in a fraction of one die's 4 MiB SPRAM-adjacent budget and trivially in MMZ.
- **Activations, not weights, are the memory story.** Size surfaces from the compiled loadable, and
  keep them **entry-sized** — HW-06 and the LFM3 buffer-sizing experiment showed that shrinking
  output buffers to the measured write extent breaks first-run determinism because the graph reads
  stale bytes between tensor end and descriptor end.
- **Any buffer the CPU reads must be `Cached`** with explicit invalidate (HW-02). The e2e output is
  tiny, so this is cheap — another reason to prefer it.

---

## 5. Quantization Strategy

Vision is the NPU's home turf: **W8A8** is the intended target, unlike the LLM ports where §46
forced W8A16 + INT16 dyntok. But §46's *lesson* transfers even though its *recipe* does not:

> INT8 **weights** were innocent (logits cosine 0.99890); **activation/boundary** quantization was
> guilty (0.83899). Calibration quality, not weight precision, decided accuracy.

- [ ] Weights: **per-channel symmetric**. `per_tensor` in a quant-stats table **SIGSEGVs EsAAC**.
- [ ] Table format: `int8_step == threshold / 127` (strict symmetric absmax, no zero-point) —
      verified across all 247 blobs of the vendor YOLOv3 sample. Generate with the existing
      `make_quant_table.py` approach rather than EsQuant.
- [ ] Calibration: representative COCO `val2017` images, **≥500**, spanning small/large objects,
      night/day, dense/sparse. Not a handful of frames — the LFM3 INT8 failure traces partly to a
      512-token calibration set.
- [ ] **Validate by mAP, not by KL divergence alone.** The acceptance metric is task accuracy.
- [ ] If W8A8 loses too much: fall back to INT16 activations on the sensitive layers (SDP/PDP and
      several DSP kernels support `s16`), keeping INT8 weights. The `s16f32` detection kernels exist.
- **Gate**: mAP50-95 drop **< 1.0** vs the FP32 golden on a fixed COCO val subset; per-layer cosine
  ≥ 0.99 on the backbone.

---

## 6. Loadable Inventory & Residency (HW-04)

- **62 models/die is a hard ceiling**; the 63rd load fails and the next unload/submit **Oopses
  `eic7700_npu`**, requiring a reboot. Design for **< 55/die** with margin.
- 102 Convs does **not** mean 102 loadables — EsAAC fuses. **Phase 0 must report the actual loadable
  count and per-submit cost**; that number, not GFLOPs, decides whether nano is viable.
- Dual-die: one **`WorkerDaemon` process per die** (vendor state is process-global), NUMA-pinned
  (Die 0 → cores 0–3, Die 1 → cores 4–7). Never allocate cross-NUMA.
- Two deployment topologies, both legitimate:
  - **2-stream**: each die runs its own full model on its own camera. Verified **2.00× linear
    scaling** on YOLOv3 (124.5 FPS aggregate). Simplest, no cross-die traffic.
  - **Pipelined**: split backbone/neck across dies for single-stream latency. Costs D2D transfers
    (ceiling 21.85 GB/s) and the ~0.35 ms cross-die ioctl lock (HW-05). Only worth it if
    single-frame latency is the requirement.
- **Default to 2-stream.** It is the measured, contention-free configuration.

---

## 7. Roadmap

Model-tier guidance follows the standing convention: **flash** for mechanical steps, **max** where a
subtle error costs silicon time.

### Phase 0 — Overhead characterisation (the gate the old plan lacked) — **max**
- [x] Re-measure the vendor YOLOv3 anchor: **15.8695 ms / 63.01 FPS** (recorded 15.93) — holds.
- [x] Compile a real detector trunk and count **loadables/submodels**: 167 ONNX nodes → **2 submodels**.
- [x] Measure absolute latency of an open-compiled loadable on silicon (below).
- **Gate**: a written cost model with every term measured. **Only then** publish an FPS target.

#### PHASE 0 RESULT — executed 2026-11-24, and it refuted this phase's own hypothesis

Full evidence: **`FINDINGS.md` §53**. Summary of what changed:

1. **Stock Ultralytics ONNX does not compile with EsAAC — at any version.** Three independent
   failures: Detect-head **broadcast** (`EhloLowerPass.cc:33 input_shape[dim] > 1`, named
   `/model.22/Mul_2` on v8 and `/model.23/Mul_2` on 26 via `--enable-uosp`); **C2PSA attention
   tiling** (`curr_w_limit:200 > first_shape[3]=32`, from `[1,2,400,32]`); and **TopK** shape
   inference (`tensor<*xf32>`, YOLO26 e2e only). The vendor's YOLOv3 ONNX compiles because it is
   pre-processed — its filename literally says *extract, notranspose, noreshape*.
2. **The nano model is NOT dispatch-bound.** Cutting the Detect head lets yolov8n's 167-node trunk
   compile (exit 0, 12.59 s, `has no graph` = 0) into **2 submodels**. So §1.2's warning that fixed
   per-submit costs would dominate was **wrong in its mechanism**: EsAAC fuses aggressively. The
   real constraints are *compiler op coverage* and *DSP placement*.
3. **New blocker: resolution is a hard gate, not a speed knob.** The head-cut trunk **loads and runs
   at 416** (**2.9023 ms = 344.55 FPS**) but **fails to load at 512 and 640** with
   `dla_get_sram_address fail` / `dsp_tensor_unfold bad memory type 1`. Two mechanisms were
   hypothesised and **both falsified**: "DSP op in an SRAM task" (416 keeps both Resizes in SRAM and
   works) and "Resize split across tasks" (512 keeps both in SRAM and still fails). The trigger is
   **not isolated**; `--first-level`, `--en-must-run-csc=no`, `--insert-blit-ops` all compile but
   none fixes it. Not FP16 either — a control FP16 compile of the vendor graph loads (38.514 ms).
   **This likely explains the vendor's own choice of 416.**
4. **First open-compiled YOLO loadables on silicon**: the **full backbone+neck at 416 → 344.55 FPS**,
   and backbone-only at 640 → 4.5721 ms / 218.72 FPS (99 nodes, 27 Conv, **3.156 GFLOPs**, 0
   unresolved ⇒ **13.8% of one die's FP16 peak**, vs the large INT8 model's 41.5% of INT8 peak).
   **Utilization does not transfer across size or precision; absolute latency does.**

**Revised critical path**: with the head cut, a **complete backbone+neck already runs**. The
remaining work is (a) the detection head off-NPU, (b) isolating the resolution gate so 640 becomes
available, and (c) for YOLO26 specifically, moving C2PSA attention off the NPU path — it is one
blocker more than YOLOv8. `bakeoff/cut_graph.py` is the first tool for this (and must prune
unreachable nodes, or censuses inflate).

### Phase A — Golden data on the RTX 3090 — **flash**
- [x] Export opset-13 static ONNX for YOLO26n/s, both heads (`bakeoff/export_and_inventory.py`).
- [x] `fetch_coco.py`: COCO val2017 (5000 images) + annotations, SHA-256 manifest, deterministic
      32-image subset (stride 156.25). One download serves Phases A, B (calibration) and F (mAP).
- [x] `make_golden.py`: FP32 **onnxruntime CPU EP, single-threaded** on the *cut* graphs — the exact
      graphs compiled to the NPU, not the full detector. Saves input + all outputs + 12 intermediate
      Conv outputs per image, with shapes and ranks asserted.
- [x] **Check array ranks before wrapping** — asserted `ndim == 4` on every input.
- **Gate**: golden reproduces bit-identically across two runs; detections match Ultralytics
      `model.predict()` on the same images.

#### PHASE A RESULT — executed 2026-11-24, gate PASSED

Golden built for all three loadables that actually run on silicon (8 images each, 12 intermediates):

| Graph | Input | Arrays | Manifest |
| :--- | ---: | ---: | :--- |
| `yolov8n_416_trunk` (full backbone+neck) | 416 | 128 | `bakeoff/golden/golden_yolov8n_416_trunk.json` |
| `yolo26n_416_bb` (backbone, C2PSA cut) | 416 | 112 | `bakeoff/golden/golden_yolo26n_416_bb.json` |
| `yolov8n_bb` | 640 | 112 | `bakeoff/golden/golden_yolov8n_bb.json` |

- **Cross-process determinism: 128/128 arrays bit-identical**, worst cosine 1.0000000000, via
  `compare_arrays.py --require-identical` on a *separately generated* second run. In-process
  determinism was checked too, but cross-process is the stronger claim.
- **Negative control on the generator**: perturbing the input moved *every* output, on all 8 images
  — so the comparison is not blind.
- **Negative control on the comparator**: changing a **single element by 0.01** made it exit 1
  (127/128 identical). That array's cosine was **0.9999999993** — a cosine-only gate at 0.999 would
  have passed it. This is why the gate is bit-identity, not a similarity threshold.
- `.npz` files are 115–252 MB and are **git-ignored**; the committed JSON manifests record every
  array's shape/dtype plus ONNX and image SHA-256s, so a golden can be regenerated and verified.

**Deferred, not skipped**: the "detections match `model.predict()`" half of the gate cannot run yet
— the head is cut, so these graphs emit feature maps, not boxes. It moves to Phase C, when the host
head exists. Recording that explicitly rather than calling the gate fully green.

### Phase B — Compile & functional validation — **max**
- [ ] Build the `--quant-stats` table (§5) and compile in the `simulator` container via `/ipc`.
- [x] **Grep every log for `has no graph` and count outputs** — EsAAC exits 0 on failure (HW-07).
      Output lands in **`<cwd>/model_files/`**, not the `-o` path.
- [ ] Resolve `Split` and `Expand` (§2.3): confirm they lower to RUBIK/metadata or find a DSP path.
- [x] Attempted `eswin-sim` differential — **unavailable**, see below.
- **Gate**: cosine ≥ 0.999 per output; e2e detections match golden within tolerance; resident
      count < 55/die.

#### PHASE B RESULT — partial, 2026-11-24 (FINDINGS §54)

- [x] **Quant table calibrated on the golden's own inputs.** `make_quant_table.py --inputs-from-npz`
      uses the exact preprocessed tensors from Phase A, so calibration and reference cannot drift.
- [x] **New constraint: elementwise `Add` requires equal operand scales**
      (`dla_feature_pass.cc:710`, 0.227261 vs 0.230581). Added `--unify-eltwise`, which widens
      transitively-grouped operands to their max. **Subtlety**: `Add,Sub` alone did *not* fix it;
      `Add,Sub,Concat` did — the compiler's Add operands are **post-fusion** tensors, so ONNX-level
      matching is only approximate.
- [x] **INT8 compiles cleanly**: exit 0, `has no graph` = 0, **3.76 MB vs 6.14 MB FP16** (1.63×).
- [ ] **INT8 is blocked at submit**: it wedges the driver
      (`setup_hw_desc_src invalid input c0`, `edma_tensor_unfold cnt: -22`), and the wedge is
      *global* — the known-good FP16 trunk hung afterwards too. Reboot required and done; board
      verified healthy afterwards (vendor 62.65 FPS, our FP16 trunk 348.77 FPS). Cause not isolated.
- [ ] **The simulator differential cannot be used**: `eswin-sim` prints
      *"does not have direct Conv/GEMM weight blobs; bypassing compute"* and dumps **all-zero**
      outputs. A naive `--compare` would have blamed the model for a tool that never computed.
- [ ] **Board output capture not working**: `es_run_model -i/-o` produced nothing for two guessed
      folder layouts; convention undocumented. Stopped guessing.

**No accuracy claim is made for either precision.** The differential moves to Phase C, where we
submit through `src/eswin_runtime` and control the buffers ourselves — which yields a *silicon*-vs-
golden comparison, stronger than the simulator one. Also learned: vendor INT8 IO is **1 byte per
element at scale 1/127**, and **`/tmp` on `roma` is wiped by reboot** (stage under `~/vision_work/`).

#### PHASE B ACCURACY GATE — MET for FP16, 2026-11-24 (FINDINGS §55.13–§55.18)

The differential was done on **silicon**, not the simulator (§54.5), via `probe_vision_infer`.
Two conventions were wrong and are now fixed and measured:

1. **Conv input staging**: contiguous channel-atom-4 `[C/4,H,W,4]`, output plain NCHW. Six dense conv
   graphs go from 0.17–0.44 to **distance 7.4e-08 … 8.4e-08**. A `C=3` image input stays NCHW.
2. **One output per loadable.** With all three outputs in one build the trunk gave P3 0.998 /
   P4 0.624 / P5 0.044. Split with `split_outputs.py`, each golden regenerated from its own graph,
   **fresh-verified**:

| loadable | cosine | distance | gate ≤0.01 |
| :--- | ---: | ---: | :--- |
| `only_p3` | 0.9982145205 | 1.79e-03 | **PASS** |
| `only_p4` | 0.9956234254 | 4.38e-03 | **PASS** |
| `only_p5` | 0.9900023683 | 1.00e-02 | **PASS, no margin** |

Single-output builds read as **plain NCHW**. **P5 passes at 9.9976e-03 against a 1e-02 gate** — it is
one rounding from failing and must be treated as marginal, not comfortable.

- [x] FP16 differential vs golden on silicon, all trunk outputs within the gate.
- [ ] **Cost of the fix**: the backbone is recomputed per output (3 passes). Measure in Phase E
      before choosing this over a fused build.
- [ ] INT8 still blocked at submit (§54.3); no INT8 accuracy claim.
- [ ] Improve P5's margin (calibration/precision), since 1e-02 is not a safe operating point.

### Phase C — Runtime engine — **max**
- [x] Reuse `src/eswin_runtime` driver/DMA layer — no new NPU binding layer.
      `tools/vision_session.cpp` + `make build/vision_session`.
- [x] Init order: device count before `set_device`/load/prepare.
- [x] `Cached` output buffers, flush after staging before submit, entry-sized surfaces (§4).
- [x] Host post-processing — **implemented as the full Detect head**, not just a threshold filter:
      `src/vision/detect_head.{hpp,cpp}` does cv2/cv3, DFL, anchor decode, sigmoid and class-wise
      NMS, dependency-free. The `[1,300,6]` shortcut only applies to YOLO26's e2e head, which EsAAC
      cannot compile (TopK, §53.2); the yolov8n path needs the real decode.
- **Gate**: host build clean; `--verify-golden` plumbing runs end to end. **MET** — see below.

#### PHASE C RESULT — 2026-11-24 (FINDINGS §56)

- Host and RISC-V builds clean, no warnings.
- **Load and prepare ALL loadables before submitting any.** A `load→submit→unload` loop made only
  the first loadable produce output (rest all-zero), order-independently. Fixed; three loadables
  now verify in one process: p3 1.79e-03, p4 4.38e-03, p5 1.00e-02 — all PASS.
- **End-to-end**: `head(NPU feature maps)` vs FP32 `full_model(image)` = **distance 8.14e-05**.
- **C++ head on the board P550** vs the ONNX head, scored per section: box **1.71e-14**,
  cls **7.59e-12**. 6 detections after NMS on COCO `000000000139`.
- Timing: head is **3.02 s** on the P550 (naive scalar conv). Correctness first; vectorising is
  Phase E. **No real-time claim.**

Still open in C: wiring through the `es_model_*`/`es_session_*` C ABI rather than standalone tools,
and `WorkerPool` per-die isolation (currently single-die, Die 0 only).

### Phase D — Silicon bring-up & errata sweep — **max**
- [x] `--verify-golden` + `--integrity`: DETERMINISM / SENSITIVITY / RESTORE. **RESTORE initially
      failed** as a near-miss with run-varying victims — the §45.3 stale tail. Fixed by re-priming
      and flushing every output before each submit (§57.1). All three now OK, reproduced.
- [x] HW-01-style sweep on the vision conv geometries, **both dies at 1.50 GHz**. The referenced
      `stress_hw01_probe` does not exist here; wrote `tools/stress_hw01_vision.cpp`, adapting the
      *detector* (repeat-identical-input divergence) since the W16A16 slot mechanics do not transfer
      to FP16 convs. **0/6,144 per die** (64 seeds × 32 repeats × 3 loadables), 12,288 total.
- [x] Soak **12,000 submits** in 31.98 s, `dmesg` 0 Oops / 0 driver errors, `setDevice` count **0**
      in `journalctl` (HW-05 guard).
- **Gate**: 0 HW-01 failures; no Oops; deterministic across runs. **MET** for FP16 416 single-die.

**Scope**: the sweep covers these three FP16 geometries at 416 only — not INT8/W16A16 vision, other
resolutions, or segmentation proto shapes. Immunity is per-geometry; re-run for each new one.

### Phase E — Throughput & dual-die — **flash** for runs, **max** for analysis
- [ ] Measure against the Phase 0 cost model; attribute any shortfall to a specific term.
- [ ] 2-stream dual-die scaling; compare to the YOLOv3 2.00× reference.
- [ ] If overhead-bound: reduce dispatch count (fusion, batching frames per submit) before chasing
      TOPS.
- **Gate**: measured FPS recorded with the cost-model breakdown; ≥1.8× dual-die scaling.

#### PHASE E NOTE — head placement unresolved; a measurement bug invalidated the diagnosis

Moving the head's convs to the NPU compiles and is ~240× faster, but is numerically wrong
(FINDINGS §58.4) and is **not adopted**. The CPU head (§58.3, 0.414 s) remains the correct path.

`rescale_branch.py` implements the deployable per-branch rescale (final conv only, exact host
compensation). It does **not** recover accuracy: NPU×10 vs the original golden is still 0.803.

**FINDINGS §59 retracts §§58.5–58.7's diagnosis.** A self-comparison bug — golden staged at the same
path as the dump — made failing probes report `distance 0 PASS`. Re-measured with separate
directories, the 1×1 conv, both head stages, both stage pairs and all chain3 variants **FAIL**. The
"activation magnitude" root cause is therefore unsupported. `vision_session` now refuses
golden-path == dump-path.

Unaffected: the trunk loadables, end-to-end 8.14e-05, the C++ head numbers, integrity/soak/HW-01,
and all timings.

**DECISION (user, 2026-11-24): keep the head on the CPU.** NPU head placement is closed as a
decision, not left as an open investigation. The CPU head is the supported path: 0.414 s/frame,
box 1.71e-14 / cls 7.59e-12 against the ONNX head. Further NPU-head work would need a fresh,
correctly-measured diagnosis first — the previous one is retracted (§59).

### Phase F — Task accuracy — **flash**
- [x] mAP50-95 on a fixed **100-image** evenly-spaced COCO `val2017` subset, board FP16 pipeline vs
      FP32 ONNX reference on identical inputs, `pycocotools` against real annotations.
- [x] Published-number comparison treated as sanity only (34.2 at 416 vs yolov8n's 37.3 at 640).
- **Gate**: mAP drop < 1.0. **MET** — see below.

#### PHASE F RESULT — 2026-11-24 (FINDINGS §60)

| system | mAP50-95 | mAP50 | mAP75 |
| :--- | ---: | ---: | ---: |
| reference (FP32 ONNX) | 34.21 | 48.06 | 36.47 |
| board (NPU trunk + CPU head, FP16) | 34.26 | 49.85 | 36.42 |

**Drop −0.05 points → PASS.** The nominal +0.05 is *not* an improvement claim: FP16 rounding changes
which boxes survive NMS, so small differences both ways are noise.

Two asymmetries were caught before trusting the number: COCO category ids are non-contiguous
(`class_index+1` is wrong), and the reference initially had **no NMS**, which made the board look
11.5 points *better* than its own reference — an impossible direction that exposed the bug.

**Scope**: 100 images, 416 only, FP16, yolov8n. Not the full val set, not YOLO26, not INT8.
Reproduce: `prep_coco_subset.py` → `run_board_subset.sh` → `score_map.py`.

### Phase G — Segmentation (YOLO26n-seg) — **max** for lowering, **flash** for runs

Detection must be green first: seg reuses the whole backbone/neck and adds a proto branch, so it is
an increment, not a second port. Measured basis in §3.2.

**Status 2026-11-24: accuracy gate MET — segmentation runs end-to-end (NPU trunk + CPU
head/proto/masks), mask mAP drop 1.099 < 1.5.** Evidence in FINDINGS §63 (and §61/§61.1 for the
placement decision). The DSP lowering and throughput shape are still outstanding, so this is the
accuracy gate, not the whole phase.

- [x] Export seg e2e at opset 13 (`bakeoff/inventory_seg.json`) and build the golden on the 3090.
      Working graph is **yolov8n-seg**; YOLO26's C2PSA still does not compile (§55).
- [x] Seg trunk on the NPU: p3 1.58e-03, p4 2.96e-03, p5 4.86e-03 vs golden.
- [x] **Resolve `ConvTranspose`** — but not by either route originally proposed. It is a *learned*
      deconv (8410 distinct weights), so `Resize` cannot replace it. The exact identity
      `ConvTranspose(k2,s2,p0) ≡ Conv1x1(Cin→4·Cout) + PixelShuffle(2)` is implemented in
      `bakeoff/deconv_to_convshuffle.py` and host-verified at cosine 0.999998 / max_abs 0.0019.
      All three proto parts compile; the whole-proto submit hangs and wedges the driver.
- [x] **Placement decision: proto on the CPU**, consistent with the head decision. `proto_a` on
      silicon fails at 0.42705 — the same undiagnosed NPU-conv-with-real-weights issue as the head
      (§59 retracts the earlier "activation magnitude" diagnosis; it is still open).
- [x] **Host proto implementation**: cv1 3×3+SiLU → conv1x1/pixel-shuffle → cv2 3×3+SiLU →
      cv3 1×1+SiLU, plus cv4 mask coefficients and mask assembly (coefficients × proto, sigmoid,
      crop to box in proto coords, threshold, column-major RLE). Fed golden maps: proto distance
      **3.39e-08**, all masks **IoU 1.0000**. Fed NPU maps: distance 1.62e-03, identical to the p3
      trunk error feeding it. `--head-from-golden` separates the two.
- [ ] Quantize the proto branch with its own calibration — deferred while it runs on the CPU.
- [ ] Mask assembly on DSP (`libes_onnx_matmul_s8s8.so`) — deferred for the same reason; threshold
      detections *before* assembly so the matmul covers kept instances only.
- [ ] Proto buffer `Cached` + explicit invalidate; entry-sized surfaces (HW-06) — applies once any
      part of the proto returns to the NPU.
- [ ] Re-run `stress_hw01_probe` for the new proto geometries — immunity is per-geometry. Not
      applicable while no proto geometry runs on the NPU; required if any part moves back.
- [x] Accuracy: **mask mAP50-95** on 100 COCO val images, same bins as the box gate —
      reference **23.76**, board **22.66**, drop **1.099**.
- **Gate — accuracy MET, cost attribution NOT MET**: mask mAP drop < 1.5 ✓; per-frame readback and
      cache-maintenance cost measured and attributed ✗ (proto is on the CPU, so there is no proto
      readback to attribute); no HW-01 failures on new NPU geometries — none added.
      Outstanding work is scheduled as **Phase M** (DSP + attribution), which depends on **Phase I**.

### Phase H — Product surface: production API + test web UI + camera — **flash**

Two surfaces, deliberately separated: an **API for production**, and a **web UI for exercising the
functions by hand** (user request). The UI is a test harness, not the product.

**Status 2026-11-24: detection path MET and verified live on `roma`; video/camera/segment deferred.**
Evidence in FINDINGS §62 and `src/yolo26/README.md`.

- [x] **Production API** (board-side, `src/yolo26/server.py`): FastAPI, **no pydantic models** —
      `roma` has pydantic 1.10, which is exactly why `src/lfm3_harness/` runs there and
      `lfm3_openai_server.py` cannot. No PIL either; image work is OpenCV + numpy.
      - [x] `GET /healthz` (with request/failure/latency stats), `GET /v1/models` (tasks and
            loadables actually present on disk)
      - [x] `POST /v1/detect` — multipart image → boxes/classes/scores in **original image pixels**
      - [x] `GET /v1/samples`, `GET /v1/samples/{name}` (basename-only; traversal rejected)
      - [x] Error codes: `400` bad image/thresholds, `502` backend non-zero exit with its log,
            `503` not ready, `504` inference timeout (the driver-wedge signature)
      - [x] One NPU submit at a time (`NPU_LOCK`, HW-05), blocking work in a threadpool so
            `/healthz` stays responsive; startup warmup pays the cold-start cost
      - [x] `POST /v1/segment` — detections plus per-instance RLE masks at original image size,
            with `letterbox`/`proto_size` so boundary precision is derivable
      - [ ] `POST /v1/infer` with a `task` field (the two explicit endpoints cover the need)
      - [ ] video `GET /v1/stream/{id}` MJPEG
      - [ ] per-stage telemetry `n_submits`/`ms_npu`/`ms_dsp`/`ms_readback`/`ms_post`. Today the
            response carries `ms` (inference) and `queued_ms` (lock wait) only; the finer split
            needs `vision_session` to emit it.
- [x] **Test web UI** (`web/index.html`, `app.js`, `styles.css`, zero build, zero CDN):
      - [x] drag-and-drop / file-picker upload → boxes, labels, scores on a canvas
      - [x] *Load sample* button so the flow can be exercised without hunting for an image
      - [x] confidence / IoU sliders, detection table, raw-JSON panel, timing panel naming both
            devices (trunk NPU die N · head CPU)
      - [x] **capability-gated**: tasks come from `/v1/models`; Segment is disabled with a
            *not ready* badge when its loadables/weights are absent
      - [x] mask overlays with per-class colours and an opacity slider
      - [ ] variant selector — needs a second compiled variant
      - [ ] side-by-side golden-vs-NPU mode with per-output cosine
      - [ ] camera/RTSP live view
- [ ] **CLI** `yolo26_app --image/--video/--camera`. `vision_session --head --json` already covers
      the batch path, so this is a convenience wrapper, not new capability.
- [ ] V4L2/RTSP capture into MMZ; zero-copy where the driver allows.
- [x] `deploy/yolo26.service`; `sudo`/udev needs for `/dev/npu*` documented in the unit and README.
- [x] Tests: `test_server.py --offline` (letterbox round-trip + capability gating, no NPU) **and a
      live `roma` suite** (determinism, conf monotonicity, box scale/bounds, error codes, traversal,
      latency spread, 4-way concurrency), plus `ui_smoke.mjs` driving a real Chromium over CDP.
      - [x] segment/mask correctness: RLE round-trip (incl. all-zero/all-one/starts-one masks),
            masks at original size, mask-in-box within a derived one-proto-pixel bound
      - [ ] MJPEG abort — deferred with the feature
- **Gate (detect + segment) — MET**: offline 35/35, live 29/29, browser 13/13 on `roma`;
      unsupported task rejected cleanly; 4 concurrent requests serialized with identical results;
      0 kernel Oops. Still owes video/camera and two concurrent streams — **Phase N**; the panel,
      variants, CLI and cold-start diagnosis are **Phase O**.

---

### Follow-up phases — added 2026-11-24 from the Phase G/H gaps

Phases G and H met their gates, but partly by **routing around** blockers rather than solving them:
the head and proto are on the CPU because NPU convs with real weights diverge for an **undiagnosed**
reason, INT8 and >416 are still closed, and the model actually measured is **yolov8n, not YOLO26**.
These phases exist so that debt is scheduled rather than forgotten.

| Phase | Follow-up | Depends on | Tier |
| :--- | :--- | :--- | :--- |
| **I** | ~~Root-cause the NPU conv divergence~~ **SOLVED — harness bugs, §65** | — (**keystone**) | **max** |
| **J** | INT8 on the vision path (submit wedges the driver) | — | **max** |
| **K** | Resolution gate: load above 416 | — | **max** |
| **L** | YOLO26 proper — C2PSA/TopK off the NPU path | — | **max** |
| **M** | DSP lowering, per-stage telemetry, cost attribution | **I** | **max** lowering, **flash** runs |
| **N** | Video / **USB UVC camera** / stream concurrency | — (N2 needs a webcam) | **flash** (**max** for zero-copy MMZ) |
| **O** | Test-bench & service completeness | — | **flash** (**max** for cold-start diagnosis) |

**Ordering.** I is the keystone: it decides whether the head/proto can ever return to the NPU, and
M is meaningless until it answers. J, K, L are independent compiler/driver investigations and can
run in any order; L is the one that makes the port match its *stated* target. N and O are product
work that does not need any of the above.

Reproduction for everything already built is in [`README.md`](README.md) and the `bakeoff/` scripts;
each phase below names the tool it extends rather than inventing a new one.

### Phase I — Root-cause the NPU real-weight conv divergence — **max**

The single most valuable open question. Short conv subgraphs with **real** weights diverge on the
NPU while the heavily-fused trunk passes: measured cosines **0.16–0.75** (k1 0.361, k3 0.325,
stride-2 0.402/0.398, p01 0.434, p12 0.754, chain3 0.159–0.281, `proto_a` 0.427) against trunk
distances of 1.6e-03–4.9e-03. So it is **not** "convs do not work" — something distinguishes these
graphs, and nobody knows what.

**Status 2026-11-24: SOLVED — gate MET. There is no NPU conv divergence.** Full evidence in
**FINDINGS §65**; tools `bakeoff/probe_staging.py` and `bakeoff/verify_isolate_goldens.py`.
Three harness bugs, zero hardware faults:

1. **Double input atomization.** `npz_to_bins.py --in-atom 4` already writes `[C/A,H,W,A]`; the
      manifests *also* said `in_atom 4`, so `vision_session` permuted it again. Every failing
      isolate (`k3`, `st0`, `chain3`, `proto_a`, all six head branches) was fed twice-staged data.
2. **The atom width is kernel-dependent: 3×3 → 4, 1×1 → 16.** Found by sweep on `k1`, confirmed on
      the held-out real-weight 1×1 `st2` (2.47e-08 at atom-16 vs 0.2274 at atom-4).
3. **A stale golden.** `st1_gold.bin` was not `ORT(st1, st0_gold)`; the NPU agreed with ORT, not
      with the file. Rebuilding the chain fixed `st1` (1.90e-07) and `st2` (2.47e-08).

- [x] Baseline re-established with separate golden/dump dirs and the path-identity guard.
- [x] **Positive and negative control on every probe** — known-good staging passes, perturbed input
      fails. Both ran on every graph tested.
- [x] Layout scored by **cosine**, never tight-tolerance index matching.
- [x] Input staging separated from weight layout: the weight blob was never wrong.
- [x] **Held-out prediction**: all six head branches pass (2.18e-07 … 6.72e-03) where §58.4 measured
      0.78–0.99 FAIL; `in_atom 4` reproduces §58.4's 0.80308 exactly. `proto_a` passes at 1.33e-06.
      Branch goldens independently verified against ORT at 0.99999997.
- [x] Guard: `vision_session` accepts **`in_staged 1`** and logs which staging path it took.
- **Gate — MET**: a mechanism that predicts pass/fail on held-out geometries, with controls.

**Consequence, and it is a decision for the user, not a silent change.** The head and proto are on
the CPU because of evidence that is now falsified. They still *run* there — nothing was moved. The
NPU head was measured at **~1.72 ms vs 414 ms** on the CPU (§58.4), so re-placement is worth roughly
two orders of magnitude on the head. That work is **Phase M**, now unblocked.

### Phase J — INT8 on the vision path — **max**

**Status 2026-11-24: NOT met, but the recorded blocker was wrong (§79, §80).** INT8 does **not** wedge
the driver — that claim is withdrawn. The real fault was `vision_session` sizing INT8 surfaces as
FP16 (exactly 2×; the driver said `io_tensor_size 224 != tensor_size 112`). **INT8 IO is now
implemented and verified**: `io_bytes 1` + `in_scale` + per-out `scale`, finite output, and the FP16
control on the same graph/input/golden passes at 8.01e-08. A **separate** accuracy gap remains
(rel-L2 0.806 on one conv, atom sweep does not fix it); cause not isolated.


INT8 compiles but **submitting wedges the driver globally**, requiring a reboot (§54). Weights are
not the suspect: on the LLM path INT8 weights were innocent and activation/boundary quantization
was what collapsed accuracy.

- [ ] Determine whether the wedge is quantization-specific or geometry-specific: submit an INT8
      **identity/1×1 probe** with the same surface sizes as the failing trunk.
- [ ] Capture `dmesg` and the ioctl sequence at the wedge; identify the last accepted operation.
- [ ] Check whether the synthesized `--quant-stats` route (no EsQuant) applies to CNN graphs, and
      whether §54's "AddOp requires equal scales" is satisfied by the exported graph.
- [ ] Only after submits are stable: calibration on real images, then mAP.
- **Gate**: N repeated INT8 submits with no wedge and box mAP drop < 1.0 vs the FP16 board path,
      **or** a documented driver-level cause with a minimal reproducer. No accuracy number may be
      quoted from a board that wedged.

### Phase K — Resolution gate: load above 416 — **max**

**Status 2026-11-24: SOLVED — gate MET (§77).** ">416 does not load" was the **three-output fused
build**, not resolution. Identical 167-node graphs: fused loads at 416 **and 480**, fails at 512;
the **one-output-per-loadable split loads, runs and PASSES at 512 and 640** (640 distances
2.21e-04 / 7.18e-04 / 2.34e-03 — 4–8× *better* than 416). Depth bisect confirmed it: 512 prefixes with
one output all load. **Still owed**: re-run the F and G accuracy gates at 640, and rebuild the head
branches / rescale chains at 640.


The head-cut trunk loads and runs at **416** but fails at **512 and 640** with
`dla_get_sram_address fail` / `dsp_tensor_unfold bad memory type 1`. Two mechanisms were
hypothesised and **both falsified** (DSP-op-in-SRAM, Resize-split-across-tasks); `--first-level`,
`--en-must-run-csc=no`, `--insert-blit-ops` all compile and none fixes it. This likely explains the
vendor's own choice of 416.

- [ ] Bisect the graph by depth at 512 to find the **first** node whose inclusion breaks the load.
- [ ] Diff EsAAC's SRAM/DDR placement decisions between the 416 and 512 compiles of the same graph.
- [ ] Sweep 448 / 480 / 512 to find whether the threshold is a size, an alignment, or a tile count.
- [ ] Test a variant with both `Resize` nodes removed to see whether they are implicated at all.
- **Gate**: the trigger isolated to a node or attribute, plus either a flag/rewrite that loads at
      640 or a documented limit. If 640 opens, **re-run the Phase F and G accuracy gates at 640** —
      the 416 mAP does not transfer.

### Phase L — YOLO26 proper: C2PSA and TopK off the NPU path — **max**

**Status 2026-11-24: NOT met — NPU route blocked with minimal reproducers (§78).** YOLO26n has **two**
attention blocks (backbone `/model.10/` and one **inside the head** `/model.22/`). EsAAC cannot compile
**Softmax alone** (SIGSEGV 139) or **MatMul alone with the weight as an initializer** (abort 134,
`MemoryAllocator.cc:212 type != NONE_TYPE`), while **Transpose alone compiles** (positive control).
TopK is not involved on the one-to-many export. The host/DSP-attention split route is identified and
the split points are known (`isolate_attention.py`), but it is **unimplemented work**, not a flag.


**Scope honesty**: every measured result so far is **yolov8n / yolov8n-seg**. YOLO26 is the chosen
target (§8.1) and still does not compile: C2PSA attention tiling
(`curr_w_limit:200 > first_shape[3]=32` from `[1,2,400,32]`) and, for the e2e export, `TopK` shape
inference (`tensor<*xf32>`).

- [ ] Cut C2PSA out of the NPU graph and run it on DSP/host — its `Softmax` is DSP-only anyway, so
      the block was never a good NPU citizen.
- [ ] For the e2e head, replace `TopK` with host-side selection (the host head already does
      NMS-free top-k), or fall back to the one-to-many export plus host NMS (§3 fallback).
- [ ] Re-run the op inventory on the rewritten graph and count what falls off the NPU.
- **Gate**: YOLO26n **detect and seg** running end-to-end with box mAP drop < 1.0 and mask mAP drop
      < 1.5 against **its own** FP32 reference on the same 100 images. Until then, results must keep
      saying "yolov8n", not "YOLO26".

### Phase M — DSP lowering, per-stage telemetry, cost attribution — **max** lowering, **flash** runs

The plan's DSP mask matmul was never built; proto and masks run on the P550, so there is currently
**no proto readback to attribute** and no per-stage timing. Depends on **Phase I — now SOLVED (§65)**,
so this is unblocked.

**Status 2026-11-24: CLOSED — accuracy, attribution and HW-01 gates MET (§75, §76). The rescaled NPU
head reproduces the CPU head's detections (max score delta 0.00036, max box delta 0.0215 px). It is
opt-in via `--head-npu`; the shipped server still uses the CPU head, which is a deployment choice,
not a correctness limit.** The DSP mask-matmul item is resolved by a measured decision (§76.2): mask
assembly is 3.14 ms of a 162.7 ms host cost, so the proto convs (159.5 ms) are the real target.

- [x] **Chained session**: `chain NAME MODEL C H W from SRC atom A`, two-pass submit, all loadables
      resident before any submit; `--head-npu` feeds the host decoder from NPU branch outputs.
      Verified mechanically: an independent Python DFL+NMS decode of the dumps reproduces the C++
      result exactly, and trunk maps are byte-identical across runs. Head convs cost **~2.5 ms**.
- [ ] **Re-place the head — BLOCKED on a new residual.** Against ORT fed the *same* NPU trunk map,
      scale 0 (Ci=64) is exact (rel-L2 6.5e-04) but scale 1 (Ci=128) is **12.4%** with **39.2**
      max logit error, and scale 2 (Ci=256) 3.5%. The TV detection is lost entirely.
- [x] **Bisected the Ci hypothesis (§67) — it is not Ci.** Single 3×3 convs at Ci=128/256/512 are
      exact with **plain NCHW** and fail at atom-4, i.e. the atom rule *inverts* above Ci=64. But
      feeding the real branches NCHW makes them **worse** (0.213 vs 0.124 at scale 1), so layout
      does not explain the residual. `chain ... atom 0` is now supported.
- [ ] **Next: fusion/depth, not channels.** Every exact large-Ci probe is a *single* conv; the
      failing branches are *three fused convs + SiLU*. Compile `br_cv3.1` stage 0 alone, then 0+1,
      and score each against ORT on that stage's correct input — like-for-like with the exact
      scale-0 `st0/st1/st2`.
- [ ] **Tighten the placement gate**: whole-tensor cosine ≤0.01 passed a tensor with 12% rel-L2 and
      39-unit logit error (§66.3). Anything feeding a sigmoid/softmax must be gated on **max_abs
      and rel-L2 against a reference on the same input**.
- [ ] Use `in_staged 1` (or feed NCHW) for every isolate; 1×1 graphs need atom-16, 3×3 need atom-4.

- [ ] Emit per-stage telemetry from `vision_session`: `n_submits`, `ms_npu`, `ms_dsp`, `ms_readback`,
      `ms_post`; surface it in the API response and the UI timing panel (today only `ms`/`queued_ms`).
- [ ] Move mask assembly to DSP (`libes_onnx_matmul_s8s8.so`), thresholding detections **before**
      assembly so the matmul covers kept instances only.
- [ ] If any proto stage returns to the NPU: `Cached` buffer + explicit invalidate, entry-sized
      surfaces (HW-02/HW-06), and its own INT8 calibration.
- [ ] Budget the readback honestly: at 640 the proto is **98.6%** of seg e2e readback — **461×**
      detection e2e (`inventory_seg.json`). At 416 it is 346112 elements. The e2e head's readback
      advantage does **not** transfer to seg.
- [ ] Re-run `stress_hw01_vision` for every **new** NPU geometry — immunity is per-geometry and does
      not carry over from the detection sweep.
- **Gate**: an attribution table where every millisecond is measured, mask mAP still within 1.5,
      0 HW-01 failures, and a **recorded decision on whether DSP actually beats 8× P550 here** —
      it may not, and "we assumed it would" is not a result.

### Phase N — Video, USB camera, stream concurrency — **flash** (**max** for zero-copy MMZ)

**Status 2026-11-24: N1 DONE (§81); N2/N3, concurrency and UI live view NOT built.** `GET /v1/streams`
and `GET /v1/stream/{name}` serve MJPEG from a file/directory source with per-frame telemetry
(`X-Frame-Ms/-Detections/-Queued-Ms`), verified on roma: 3 frames, 752.9/743.7/744.6 ms, 6/1/6
detections, correct terminator, unknown source 404, and server healthy after a client abort. Board
readiness was checked and is favourable (USB host live, `uvcvideo.ko` ships for the running kernel,
cv2 built with v4l/v4l2, kernel headers present so `v4l2loopback-dkms` is viable) — but **no camera is
attached**, so N2 cannot close on hardware. N1 (file/directory source) and N3 (RTSP) are testable
today and are the right starting point. Nothing in this phase has been built.


"Camera" here means **a live capture source feeding the same pipeline**, as opposed to one uploaded
image. The earlier wording lumped two different things together; they are separated below.

**Board facts, checked 2026-11-24 — no camera is attached:**
- `/dev/video*` does **not** exist and no media modules are loaded. Nothing is plugged in.
- USB host is live (USB2 + USB3 root hubs, external hubs enumerated).
- **`uvcvideo.ko` ships for the running kernel** `6.6.92-eic7x-2025.07`
  (`/lib/modules/.../kernel/drivers/media/usb/uvc/uvcvideo.ko`), so a USB UVC webcam is a
  plug-in-and-`modprobe` away — **not** a kernel rebuild.
- Board `cv2 4.6.0` is built with **v4l/v4l2 YES**, FFMPEG YES, GStreamer 1.24.1 — so both V4L2
  capture and RTSP ingest are available without new dependencies.
- `linux-headers-6.6.92-eic7x-2025.07` **is installed** and `v4l2loopback-dkms` is available in apt,
  so a synthetic V4L2 device can be built for hardware-free testing.

**Capture sources, in the order they should be built:**
- [ ] **N1 — file/directory source (no hardware, no kernel module).** `cv2.VideoCapture(<path>)` or
      a looping image directory. This exercises streaming, telemetry, backpressure and abort
      end-to-end today; every later source is then just a different `open()`.
- [ ] **N2 — USB UVC via V4L2** (`/dev/videoN`). Enumerate devices and their formats; pick the
      closest native resolution and let the existing letterbox handle the rest. Prefer MJPEG over
      YUYV at higher resolutions — YUYV often caps USB2 bandwidth. **Requires a physical webcam.**
- [ ] **N3 — RTSP/network camera** via the FFMPEG/GStreamer backend. Optional; no hardware needed to
      test against a synthetic server, but it adds latency/jitter behaviour the USB path does not.
- [ ] `GET /v1/stream/{id}` MJPEG out, with per-frame telemetry (needs Phase M to be attributable).
- [ ] Two concurrent streams, clean client abort, backend-death handling.
- [ ] UI live view with FPS and latency, **capability-gated**: with no `/dev/video*` the camera
      option must be absent or disabled, never a button that fails on click.
- [ ] MMZ zero-copy capture where the driver allows — only after the simple path is measured, since
      it is the part most likely to cost silicon time.
- **Gate**: two streams sustained on `roma` with per-frame attribution, abort leaves no leaked
      session, `PORTS_FREE` / `setDevice=0` / clean `dmesg` after teardown. **No FPS claim without
      measurement** — the NPU lock serializes submits, so streams interleave rather than parallelise.
- **Hardware gate (N2 only)**: cannot be closed until a USB webcam is attached. N1 and N3 are
      fully testable now; do not mark N2 done on a loopback device alone, because loopback proves
      the V4L2 plumbing but not UVC format negotiation or USB bandwidth behaviour.

### Phase O — Test-bench & service completeness — **flash** (**max** for the cold-start diagnosis)

**Status 2026-11-24: PARTIAL (§82).** `POST /v1/infer` (task field, unknown task 400) and the
`yolo26_app` CLI are **built and verified** on roma (detect 734.5 ms, segment 917.6 ms with masks).
The golden-vs-NPU panel and variant selector are unbuilt, and the first-request cold-start stall is
still an **observation, not a diagnosis** — warmup and the 504 timeout only hide it. The existing detect/segment API and UI from
Phase H are unchanged and still pass their suites.


- [ ] **Golden-vs-NPU side-by-side panel**: upload once, show the 3090 FP32 reference beside the
      board result with per-output cosine, making the differential gate visible instead of a log line.
- [ ] Variant selector (n / s) — needs a second compiled variant; mind the **62-model/die** residency
      ceiling (HW-04) when adding loadables.
- [ ] `yolo26_app` CLI (`--image/--video/--camera`, `--task`), a wrapper over `vision_session`.
- [ ] `POST /v1/infer` with a `task` field for callers wanting one entry point.
- [ ] **Cold-start root cause (max)**: the first request stalled past 120 s while the same image ran
      in 0.878 s from the shell. This is an **observation, not a diagnosis** — warmup and a 504
      timeout only hide it. Instrument the first submit, compare a cold vs warm process, and check
      the DSP power-domain transitions seen in `dmesg` around it.
- **Gate**: the panel shows real measured cosines; an unsupported variant is rejected cleanly; and
      the cold start is either **explained** or bounded by a measured worst case with the bound
      stated in the README.

---

## 8. Decisions Taken (2026-11-24)

1. **Switch YOLO11 → YOLO26.** User decision, on measured evidence: better mAP at fewer FLOPs,
   DFL-free, and an end-to-end head. Directory renamed `src/yolov11/` → `src/yolo26/`.
2. **End-to-end (one-to-one) head first**, one-to-many as an explicit fallback (§3). 392× less
   readback and no host NMS; −0.8 mAP is an acceptable trade.
3. **2-stream dual-die by default**, not pipelined. It is the measured 2.00× configuration with no
   cross-die traffic.
4. **W8A8 target, per-channel symmetric weights**, validated by mAP; INT16 activations as the
   fallback for sensitive layers (§5).
5. **No FPS claim until Phase 0 measures per-submit overhead.** The 41.4%-utilization anchor comes
   from a large model and does not transfer to a nano one.
6. **Detection first, then segmentation** (user request 2026-11-24). Seg is an increment on the same
   backbone, not a second port, but it is *not* free: the proto tensor makes readback 461× larger
   than detection e2e (§3.2) and introduces an INT8-only `ConvTranspose`. Pose/OBB remain deferred.
7. **Two surfaces: a production API and a separate test web UI.** The UI exists to exercise
   detect/segment by hand on uploaded images and to show golden-vs-NPU side by side; the API is what
   production callers use. Both board-side, both on the `lfm3_harness` pattern.
8. **Reuse `src/eswin_runtime` and the `lfm3_harness` server pattern.** No new NPU binding layer,
   no new web framework.

---

## 9. References & Reproduction

| Artifact | How to regenerate |
| :--- | :--- |
| `bakeoff/inventory.json` | `python bakeoff/export_and_inventory.py --models yolo26n yolo26s yolo11n --opset 13` (on the 3090) |
| `bakeoff/inventory_seg.json` | `python bakeoff/export_and_inventory.py --models yolo26n-seg yolo11n-seg --opset 13` |
| `bakeoff/vendor_anchor.json` | `python bakeoff/export_and_inventory.py --models --inspect <vendor yolov3 onnx>` (any host with `onnx`) |
| GPU box setup | `bakeoff/setup_vision_box.sh` → `~/vision-venv` (torch cu130 + torchvision + ultralytics 8.4.218) |

- Hardware engines & op matrix: [`../../findings/NPU_OPERATIONS.md`](../../findings/NPU_OPERATIONS.md)
- Errata: [`../../findings/HARDWARE_BUGS.md`](../../findings/HARDWARE_BUGS.md)
- Measured benchmarks: [`../../FINDINGS.md`](../../FINDINGS.md) §1, §24, §40.1, §46
- NUMA/bandwidth: [`../../findings/NUMA_MEMORY_AND_HARDWARE_BENCHMARK.md`](../../findings/NUMA_MEMORY_AND_HARDWARE_BENCHMARK.md)
- Reference GPU box usage (golden data, exports): `deep/AGENTS.md` § "Reference GPU box (RTX 3090)"
