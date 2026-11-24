# Phase H — board detection service + test web UI

Runs on `roma` (192.168.1.151). Production JSON API plus a zero-build browser bench for
exercising it by hand.

```
http://roma.local:8090/          test bench (upload → boxes)
http://roma.local:8090/v1/...    JSON API
```

## What actually runs where

| Stage | Device | Evidence |
|-------|--------|----------|
| Trunk p3/p4/p5 (3 loadables) | **NPU die 0** | FINDINGS §56, per-output cosine 1.79e-03 / 4.38e-03 / 1.00e-02 |
| Detect head (DFL + NMS) | **CPU** | decision recorded in PLAN Phase E; box 1.71e-14, cls 7.59e-12 vs ONNX |
| Letterbox / decode / box un-map | CPU (OpenCV) | `test_server.py --offline` geometry round-trip |
| Seg proto + mask assembly | **CPU** | FINDINGS §63: proto distance 3.4e-08 golden-fed, mask mAP drop 1.099 |

The head is on the CPU by decision, not because it was never tried: NPU head convs with real
weights diverge (FINDINGS §59 retracts the earlier diagnosis). Do not re-litigate that here.

## Running

```bash
# on the board, from the directory holding vision_session + libes_runtime.so + loadables
cd ~/vision_work/yolo26_server
python3 -u server.py --work-dir ~/vision_work --port 8090
```

`--work-dir` must contain `vision_session`, `libes_runtime.so`, the manifest's loadables, and
`headw/head_weights.bin`. Options: `--manifest`, `--head`, `--size`, `--die`, `--timeout`,
`--no-warmup`.

Boot-persistent:

```bash
sudo cp deploy/yolo26.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now yolo26
```

The unit needs `/dev/npu*` accessible to `User=chri` — install the udev rule from
`findings/CPU_NPU_PROTOCOL.md` or change the unit to root.

## API

| Endpoint | Behaviour |
|----------|-----------|
| `GET /healthz` | `{status, ready, stats}` — stats carries request/failure counts, last inference ms, warmup ms |
| `GET /v1/models` | capability report: `tasks`, present/missing loadables, `head_weights`, `img`, `die`, `head_device` |
| `POST /v1/detect` | multipart `file` + optional `conf` (0.25) / `iou` (0.45) → detections in **original image pixels** |
| `POST /v1/segment` | same inputs → detections **plus** per-instance `segmentation`, uncompressed RLE at original image size |
| `GET /v1/samples` | list images in `<work>/samples` |
| `GET /v1/samples/{name}` | one sample image; basename-only, traversal rejected |

```bash
curl -s -X POST http://roma.local:8090/v1/detect \
  -F file=@image.jpg -F conf=0.25 -F iou=0.45
```

```json
{"detections":[{"category_id":62,"bbox":[5.48,165.36,150.27,97.53],"score":0.908782}],
 "n":6,"ms":1283.0,"queued_ms":0.0,"image":{"w":640,"h":426},
 "conf":0.25,"iou":0.45,"head_device":"cpu"}
```

`category_id` is the **0-based 80-class index**, not a COCO category id — COCO ids are
non-contiguous. Map through `class_to_category` from `prep_coco_subset.py` before scoring
(`score_map.py` does this). `ms` is inference only; `queued_ms` is time waiting for the NPU lock.

Segment responses also carry `letterbox` (ratio/pads) and `proto_size`. Masks are cropped at
**proto** granularity, so an edge can sit up to one proto pixel — `(size/proto_h)/ratio`, about
6 px here — outside its box. That is expected, not a bug; the test bounds it by that quantity
rather than by one pixel.

Masks are column-major uncompressed RLE whose first run counts zeros and may be length 0.
`maskgeom.py` is shared by the server and `bakeoff/score_segm.py` so the UI and the mAP number
cannot describe different masks.

Errors: `400` undecodable image or bad thresholds · `502` non-zero exit from `vision_session`
(with its stdout/stderr) · `503` task not available · `504` inference timed out, which is the
driver-wedge signature rather than a slow model.

## Design constraints worth keeping

- **No pydantic models.** roma ships pydantic 1.10 / FastAPI 0.101; declaring v2 models is what
  keeps `lfm3_openai_server.py` off the board. This follows the `src/lfm3_harness/` pattern.
- **No PIL.** Image work is OpenCV + numpy only.
- **One NPU submit at a time.** `NPU_LOCK` serializes inference; the vendor runtime keeps device
  state in process-global statics and takes a cross-die lock per `setDevice` (HW-05). The blocking
  work runs in a threadpool so `/healthz` stays responsive while the NPU is busy.
- **Warmup at startup.** The first submit after a driver cold start stalled far longer than the
  steady state; paying it before the first request keeps it out of the request path.
- **Zero build, zero CDN.** The UI is three static files; the board has no internet route.

## Tests

```bash
python3 test_server.py --offline                      # geometry + capability gating, no NPU
python3 test_server.py --n 10                         # live suite against a running server
node ui_smoke.mjs --out docs/phase_h_ui_detect.png    # real browser click-through + screenshot
```

The live suite asserts determinism, conf monotonicity, box scale/bounds, score ordering, error
codes, sample traversal rejection, 10-run latency spread, and that 4 concurrent requests
serialize instead of wedging.

`ui_smoke.mjs` drives Chromium over CDP using node's built-in WebSocket (node ≥ 22, no npm
install). It clicks *Load sample* → *Run on NPU*, then asserts the table is populated with real
class names, the timing panel names both devices, and the canvas has actually been painted
(an undrawn canvas is uniformly transparent, so row count alone would not prove rendering).
Set `CHROME=` if Chromium is not in the Playwright cache or on `PATH`.

## Measured on roma (2026-11-24)

- offline suite **35/35 PASS**; live suite **29/29 PASS** (detect + segment)
- detect inference p50 **699 ms** (min 686, max 767 over 10 runs); segment ~950 ms end-to-end
- 4 concurrent requests: all 200, identical results, serialized by the NPU lock
- COCO val2017 `000000000139.jpg` → 6 detections: tv 0.909, chair 0.803, chair 0.687,
  person 0.634, vase 0.451, clock 0.311; segment returns 6 masks, worst box overshoot 3.4 px
  against a 7.2 px bound
- mask mAP over 100 COCO val images: reference 23.76, board 22.66, **drop 1.099** (gate < 1.5)
- browser end-to-end (Chromium/CDP): **13/13 PASS**, no page errors, boxes and masks rendered on
  the correct objects; toggling mask opacity recolours **34370** canvas pixels —
  `docs/phase_h_ui_detect.png`, `docs/phase_h_ui_detect_segment.png`
- 0 kernel Oops throughout

Reproduce the browser capture with `node ui_smoke.mjs`.
