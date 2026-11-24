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

CFG = {"work": Path.home() / "vision_work", "size": 416, "die": 0,
       "manifest": "vision_manifest.txt", "head": "headw", "conf": 0.25, "iou": 0.45,
       "timeout": 60}

# One NPU submit at a time. The vendor runtime keeps device state in process-global statics and
# the driver takes a cross-die lock per setDevice (HW-05); two concurrent vision_session
# processes on one die is the contention shape that wedges it. Serialize rather than find out.
NPU_LOCK = threading.Lock()
STATS = {"requests": 0, "failures": 0, "last_ms": None, "warmup_ms": None}


def capabilities() -> dict:
    w = CFG["work"]
    man = w / CFG["manifest"]
    head_ok = (w / CFG["head"] / "head_weights.bin").is_file()
    loadables, missing = [], []
    if man.is_file():
        for line in man.read_text().splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] == "out":
                f = w / p[2]
                (loadables if f.is_file() else missing).append(p[2])
    ready = bool(loadables) and not missing and head_ok and man.is_file()
    return {"ready": ready, "tasks": ["detect"] if ready else [],
            "loadables": loadables, "missing_loadables": missing,
            "head_weights": head_ok, "manifest": str(man), "img": CFG["size"],
            "die": CFG["die"], "head_device": "cpu"}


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


def run_pipeline(x: np.ndarray, conf: float, iou: float) -> dict:
    """Blocking NPU trunk + CPU head. Returns a result dict or an {"error", "status"} dict."""
    w = CFG["work"]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "in.bin").write_bytes(x.astype(np.float16).tobytes())
        # Rewrite only the `input` line's path token; a substring replace would also corrupt an
        # `out` loadable whose filename happens to contain "input.bin".
        lines = []
        for line in (w / CFG["manifest"]).read_text().splitlines():
            p = line.split()
            if p and p[0] == "input":
                p[1] = str(td / "in.bin")
                line = " ".join(p)
            lines.append(line)
        mpath = td / "m.txt"
        mpath.write_text("\n".join(lines) + "\n")
        (td / "dumps").mkdir()
        cmd = [str(w / "vision_session"), str(mpath), "--out-dir", str(td / "dumps"),
               "--head", str(w / CFG["head"]), "--json", str(td / "det.json"),
               "--img", str(CFG["size"]), "--die", str(CFG["die"]),
               "--conf", str(conf), "--iou", str(iou)]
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


@app.post("/v1/detect")
async def detect(request: Request, file: UploadFile = File(...)):
    c = capabilities()
    if not c["ready"]:
        return JSONResponse({"error": "pipeline not ready", "capabilities": c}, status_code=503)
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
    res = await run_in_threadpool(run_pipeline, x, conf, iou)
    if "error" in res:
        STATS["failures"] += 1
        status = res.pop("status")
        return JSONResponse(res, status_code=status)
    dets = res["detections"]
    for d in dets:
        bx, by, bw, bh = d["bbox"]
        d["bbox"] = [(bx - geo["pad_left"]) / geo["ratio"], (by - geo["pad_top"]) / geo["ratio"],
                     bw / geo["ratio"], bh / geo["ratio"]]
    STATS["last_ms"] = round(res["ms"], 1)
    return {"detections": dets, "n": len(dets), "ms": round(res["ms"], 1),
            "queued_ms": round(res["queued_ms"], 1),
            "image": {"w": geo["orig_w"], "h": geo["orig_h"]},
            "conf": conf, "iou": iou, "head_device": "cpu"}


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
    a = p.parse_args()
    CFG.update(work=a.work_dir.expanduser(), manifest=a.manifest, head=a.head,
               size=a.size, die=a.die, timeout=a.timeout)
    import uvicorn
    print("capabilities:", json.dumps(capabilities()), flush=True)
    if not a.no_warmup:
        warmup()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
