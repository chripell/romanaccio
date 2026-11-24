#!/usr/bin/env python3
"""Board-side detection service: production JSON API + a zero-build test web UI.

Runs on `roma`. **No pydantic models are declared** — the board ships pydantic 1.10 and FastAPI
0.101, which is exactly why `src/lfm3_harness/` works there while `lfm3_openai_server.py` (v2
`ConfigDict`) cannot. Follow that pattern; do not "fix" it by upgrading the board's pydantic.

Pipeline per request: decode upload with cv2 → letterbox to the network size → FP16 NCHW bin →
`vision_session` (NPU trunk loadables + CPU Detect head) → COCO-style detections → map boxes back to
original image pixels. The head runs on the CPU by decision (FINDINGS §58.7 / plan Phase E).

Capability-gated: `/v1/models` reports only what is actually present on disk, and `/v1/detect`
refuses with 400/503 rather than emitting nonsense when a loadable or the head is missing.

Run:
    python3 server.py --work-dir ~/vision_work --port 8090
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

HERE = Path(__file__).resolve().parent
app = FastAPI(title="roma vision", version="0.1")

from maskgeom import decode_rle, encode_rle_counts, to_original

CFG = {"work": Path.home() / "vision_work", "size": 416, "die": 0,
       "manifest": "vision_manifest.txt", "head": "headw", "conf": 0.25, "iou": 0.45,
       "timeout": 60, "seg_manifest": "segm_manifest.txt", "seg_head": "segw", "seg_masks": 32}

# One NPU submit at a time. The vendor runtime keeps device state in process-global statics and
# the driver takes a cross-die lock per setDevice (HW-05); two concurrent vision_session
# processes on one die is the contention shape that wedges it. Serialize rather than find out.
NPU_LOCK = threading.Lock()
STATS = {"requests": 0, "failures": 0, "last_ms": None, "warmup_ms": None}


def _task_caps(manifest_key: str, head_key: str) -> dict:
    w = CFG["work"]
    man = w / CFG[manifest_key]
    head_ok = (w / CFG[head_key] / "head_weights.bin").is_file()
    loadables, missing = [], []
    if man.is_file():
        for line in man.read_text().splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] == "out":
                (loadables if (w / p[2]).is_file() else missing).append(p[2])
    return {"ready": bool(loadables) and not missing and head_ok and man.is_file(),
            "loadables": loadables, "missing_loadables": missing,
            "head_weights": head_ok, "manifest": str(man)}


def capabilities() -> dict:
    det = _task_caps("manifest", "head")
    seg = _task_caps("seg_manifest", "seg_head")
    tasks = ([("detect")] if det["ready"] else []) + (["segment"] if seg["ready"] else [])
    return {"ready": bool(tasks), "tasks": tasks,
            "loadables": det["loadables"], "missing_loadables": det["missing_loadables"],
            "head_weights": det["head_weights"], "manifest": det["manifest"],
            "segment": seg, "img": CFG["size"], "die": CFG["die"], "head_device": "cpu",
            "proto_device": "cpu"}


def letterbox(img, size, pad=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    rz = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top, left = (size - nh) // 2, (size - nw) // 2
    out = cv2.copyMakeBorder(rz, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(pad,) * 3)
    return out, {"ratio": r, "pad_left": left, "pad_top": top, "orig_w": w, "orig_h": h}


@app.get("/healthz")
def healthz():
    c = capabilities()
    return {"status": "ok" if c["ready"] else "degraded", "ready": c["ready"], "stats": STATS}


@app.get("/v1/models")
def models():
    return capabilities()


def run_pipeline(x: np.ndarray, conf: float, iou: float, task: str = "detect") -> dict:
    """Blocking NPU trunk + CPU head (and CPU proto/masks for seg).

    Returns a result dict or an {"error", "status"} dict.
    """
    w = CFG["work"]
    seg = task == "segment"
    manifest = CFG["seg_manifest"] if seg else CFG["manifest"]
    head = CFG["seg_head"] if seg else CFG["head"]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "in.bin").write_bytes(x.astype(np.float16).tobytes())
        # Rewrite only the `input` line's path token; a substring replace would also corrupt an
        # `out` loadable whose filename happens to contain "input.bin".
        lines = []
        for line in (w / manifest).read_text().splitlines():
            p = line.split()
            if p and p[0] == "input":
                p[1] = str(td / "in.bin")
                line = " ".join(p)
            lines.append(line)
        mpath = td / "m.txt"
        mpath.write_text("\n".join(lines) + "\n")
        (td / "dumps").mkdir()
        cmd = [str(w / "vision_session"), str(mpath), "--out-dir", str(td / "dumps"),
               "--head", str(w / head), "--json", str(td / "det.json"),
               "--img", str(CFG["size"]), "--die", str(CFG["die"]),
               "--conf", str(conf), "--iou", str(iou)]
        if seg:
            # cls_sigmoid=1: the C++ computes cv3 itself and emits logits (FINDINGS §63.3).
            cmd += ["--seg", str(CFG["seg_masks"]), "--cls-sigmoid", "1"]
        env = dict(os.environ, LD_LIBRARY_PATH=str(w))
        tq = time.time()
        with NPU_LOCK:
            queued = (time.time() - tq) * 1000
            t0 = time.time()          # inference only; queue wait is reported separately
            try:
                r = subprocess.run(cmd, cwd=str(w), env=env, capture_output=True, text=True,
                                   timeout=CFG["timeout"])
            except subprocess.TimeoutExpired as e:
                # A submit that never returns is the driver-wedge signature, not a slow model.
                # Surface it as 504 with the partial log instead of an unhandled 500.
                return {"error": "inference timed out (possible NPU driver wedge)", "status": 504,
                        "timeout_s": CFG["timeout"],
                        "stdout": (e.stdout or b"")[-2000:].decode("utf-8", "replace")
                        if isinstance(e.stdout, bytes) else (e.stdout or "")[-2000:]}
        ms = (time.time() - t0) * 1000
        if r.returncode != 0 or not (td / "det.json").is_file():
            return {"error": "inference failed", "status": 502, "returncode": r.returncode,
                    "stderr": r.stderr[-2000:], "stdout": r.stdout[-2000:]}
        dets = json.loads((td / "det.json").read_text())
    return {"detections": dets, "ms": ms, "queued_ms": queued}


async def _infer(request: Request, file: UploadFile, task: str):
    c = capabilities()
    if task not in c["tasks"]:
        return JSONResponse({"error": f"task '{task}' not available", "capabilities": c},
                            status_code=503)
    form = await request.form()
    try:
        conf = float(form.get("conf", CFG["conf"]))
        iou = float(form.get("iou", CFG["iou"]))
    except ValueError:
        return JSONResponse({"error": "conf/iou must be numbers"}, status_code=400)
    if not (0.0 < conf <= 1.0 and 0.0 < iou <= 1.0):
        return JSONResponse({"error": "conf/iou must be in (0,1]"}, status_code=400)
    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "cannot decode image"}, status_code=400)
    lb, geo = letterbox(img, CFG["size"])
    x = np.ascontiguousarray(
        np.transpose(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None])

    STATS["requests"] += 1
    res = await run_in_threadpool(run_pipeline, x, conf, iou, task)
    if "error" in res:
        STATS["failures"] += 1
        status = res.pop("status")
        return JSONResponse(res, status_code=status)
    dets = res["detections"]
    proto_size = next((d["segmentation"]["size"] for d in dets if "segmentation" in d), None)
    for d in dets:
        bx, by, bw, bh = d["bbox"]
        d["bbox"] = [(bx - geo["pad_left"]) / geo["ratio"], (by - geo["pad_top"]) / geo["ratio"],
                     bw / geo["ratio"], bh / geo["ratio"]]
        if "segmentation" in d:
            # Masks arrive at proto resolution; map them to original pixels here, with the same
            # shared geometry the offline scorer uses, so the UI and the mAP agree.
            m = to_original(decode_rle(d["segmentation"]), geo, CFG["size"])
            d["segmentation"] = encode_rle_counts(m)
    STATS["last_ms"] = round(res["ms"], 1)
    return {"detections": dets, "n": len(dets), "ms": round(res["ms"], 1),
            "queued_ms": round(res["queued_ms"], 1), "task": task,
            "image": {"w": geo["orig_w"], "h": geo["orig_h"]},
            # Geometry is returned so a client can reason about boundary precision: a mask is
            # cropped at proto granularity, so its edge can sit up to one proto pixel outside the
            # box, which is (size/proto_h)/ratio original pixels.
            "letterbox": geo, "proto_size": proto_size,
            "conf": conf, "iou": iou, "head_device": "cpu", "proto_device": "cpu"}


@app.post("/v1/detect")
async def detect(request: Request, file: UploadFile = File(...)):
    return await _infer(request, file, "detect")


@app.post("/v1/segment")
async def segment(request: Request, file: UploadFile = File(...)):
    return await _infer(request, file, "segment")


@app.post("/v1/infer")
async def infer(request: Request, file: UploadFile = File(...)):
    """Single entry point: `task` form field selects detect|segment (default detect)."""
    form = await request.form()
    task = str(form.get("task", "detect"))
    if task not in ("detect", "segment"):
        return JSONResponse({"error": f"unknown task '{task}'",
                             "tasks": capabilities()["tasks"]}, status_code=400)
    return await _infer(request, file, task)


@app.get("/v1/samples")
def samples():
    d = CFG["work"] / "samples"
    if not d.is_dir():
        return {"samples": []}
    return {"samples": sorted(p.name for p in d.iterdir()
                              if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))}


@app.get("/v1/samples/{name}")
def sample(name: str):
    d = (CFG["work"] / "samples").resolve()
    p = (d / name).resolve()
    # `name` comes from the URL, so keep it a plain basename inside the samples dir.
    if p.parent != d or not p.is_file():
        return JSONResponse({"error": "no such sample"}, status_code=404)
    return FileResponse(p)


def warmup() -> None:
    """Pay the cold-start cost before the first user request.

    The very first submit after a driver cold start was observed to stall far longer than the
    steady-state ~0.9 s; doing it here keeps that out of the request path and logs it honestly.
    """
    if not capabilities()["ready"]:
        print("warmup skipped: pipeline not ready", flush=True)
        return
    s = CFG["size"]
    x = np.full((1, 3, s, s), 114.0 / 255.0, dtype=np.float32)
    t0 = time.time()
    res = run_pipeline(x, 0.25, 0.45)
    dt = (time.time() - t0) * 1000
    STATS["warmup_ms"] = round(dt, 1)
    if "error" in res:
        print(f"warmup FAILED after {dt:.0f} ms: {res.get('error')}", flush=True)
    else:
        print(f"warmup ok in {dt:.0f} ms ({len(res['detections'])} detections on a flat image)",
              flush=True)


def _stream_sources() -> dict:
    """N1: a file/directory capture source. No camera and no kernel module needed.

    A source is a video file, or a directory of images played in sorted order. This exercises
    streaming, per-frame telemetry, backpressure and client abort end-to-end; a V4L2 or RTSP source
    later is only a different way to produce frames.
    """
    d = CFG["work"] / "streams"
    out = {}
    if d.is_dir():
        for p in sorted(d.iterdir()):
            if p.is_dir():
                n = len([q for q in p.iterdir()
                         if q.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
                if n:
                    out[p.name] = {"kind": "images", "frames": n}
            elif p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
                out[p.name] = {"kind": "video"}
    return out


@app.get("/v1/streams")
def streams():
    return {"sources": _stream_sources(), "camera": None,
            "note": "no /dev/video* on this board; N1 file sources only"}


def _frames(name: str, limit: int):
    d = (CFG["work"] / "streams").resolve()
    p = (d / name).resolve()
    if p.parent != d or not p.exists():
        return
    if p.is_dir():
        fs = sorted(q for q in p.iterdir()
                    if q.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        for q in fs[:limit]:
            img = cv2.imread(str(q), cv2.IMREAD_COLOR)
            if img is not None:
                yield q.name, img
    else:
        cap = cv2.VideoCapture(str(p))
        try:
            n = 0
            while n < limit:
                ok, img = cap.read()
                if not ok:
                    break
                yield f"frame{n}", img
                n += 1
        finally:
            cap.release()


def _annotate(img, dets):
    for d in dets:
        x, y, w, h = [int(v) for v in d["bbox"]]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 255), 2)
        cv2.putText(img, f'{d["category_id"]}:{d["score"]:.2f}', (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1, cv2.LINE_AA)
    return img


@app.get("/v1/stream/{name}")
def stream(name: str, frames: int = 8, conf: float = 0.25, iou: float = 0.45):
    """MJPEG out, one inference per frame, with per-frame telemetry in the part headers."""
    from fastapi.responses import StreamingResponse
    if name not in _stream_sources():
        return JSONResponse({"error": "no such stream source",
                             "sources": list(_stream_sources())}, status_code=404)
    if not capabilities()["ready"]:
        return JSONResponse({"error": "pipeline not ready"}, status_code=503)
    limit = max(1, min(int(frames), 120))
    boundary = "romavision"

    def gen():
        for label, img in _frames(name, limit):
            h, w = img.shape[:2]
            lb, geo = letterbox(img, CFG["size"])
            x = np.ascontiguousarray(np.transpose(
                cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None])
            t0 = time.time()
            res = run_pipeline(x, conf, iou, "detect")
            ms = (time.time() - t0) * 1000
            if "error" in res:
                # Emit the failure as a header rather than silently ending the stream.
                yield (f"--{boundary}\r\nX-Frame-Error: {res['error']}\r\n"
                       f"Content-Length: 0\r\n\r\n").encode()
                return
            dets = res["detections"]
            for d in dets:
                bx, by, bw, bh = d["bbox"]
                d["bbox"] = [(bx - geo["pad_left"]) / geo["ratio"],
                             (by - geo["pad_top"]) / geo["ratio"],
                             bw / geo["ratio"], bh / geo["ratio"]]
            ok, jpg = cv2.imencode(".jpg", _annotate(img.copy(), dets))
            if not ok:
                return
            body = jpg.tobytes()
            yield (f"--{boundary}\r\nContent-Type: image/jpeg\r\n"
                   f"Content-Length: {len(body)}\r\n"
                   f"X-Frame-Label: {label}\r\nX-Frame-Ms: {ms:.1f}\r\n"
                   f"X-Frame-Detections: {len(dets)}\r\n"
                   f"X-Frame-Queued-Ms: {res['queued_ms']:.1f}\r\n\r\n").encode() + body + b"\r\n"
        yield f"--{boundary}--\r\n".encode()

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-dir", type=Path, default=CFG["work"])
    p.add_argument("--manifest", default=CFG["manifest"])
    p.add_argument("--head", default=CFG["head"])
    p.add_argument("--size", type=int, default=CFG["size"])
    p.add_argument("--die", type=int, default=CFG["die"])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--timeout", type=float, default=CFG["timeout"],
                   help="per-inference subprocess timeout in seconds")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--seg-manifest", default=CFG["seg_manifest"])
    p.add_argument("--seg-head", default=CFG["seg_head"])
    a = p.parse_args()
    CFG.update(work=a.work_dir.expanduser(), manifest=a.manifest, head=a.head,
               size=a.size, die=a.die, timeout=a.timeout,
               seg_manifest=a.seg_manifest, seg_head=a.seg_head)
    import uvicorn
    print("capabilities:", json.dumps(capabilities()), flush=True)
    if not a.no_warmup:
        warmup()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
