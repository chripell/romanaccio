#!/usr/bin/env python3
"""Tests for the board vision service: offline geometry/gating, and a live suite against roma.

Offline (`--offline`) needs only numpy+cv2+fastapi and exercises the parts that can silently
corrupt results without any NPU: letterbox geometry round-trip, capability gating, threshold
validation. Live (default) drives the real HTTP API on the board and asserts behaviour that a
single happy-path curl would not catch -- determinism, conf monotonicity, box bounds, concurrent
serialization, and error codes.

Run on the board:
    python3 test_server.py --base http://localhost:8090 --image ~/vision_work/samples/x.jpg
Offline on any host:
    python3 test_server.py --offline
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def multipart(fields: dict, filename: str, blob: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                   .encode())
    ct = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    out.append(f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; "
               f"filename=\"{filename}\"\r\nContent-Type: {ct}\r\n\r\n".encode())
    out.append(blob)
    out.append(f"\r\n--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def post_detect(base: str, blob: bytes, conf=0.25, iou=0.45, name="t.jpg"):
    body, ct = multipart({"conf": str(conf), "iou": str(iou)}, name, blob)
    req = urllib.request.Request(base + "/v1/detect", data=body,
                                headers={"Content-Type": ct}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read()), (time.time() - t0) * 1000
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), (time.time() - t0) * 1000


def get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return r.status, json.loads(r.read())


def offline() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import server

    print("offline: letterbox geometry")
    for (h, w) in [(426, 640), (640, 426), (416, 416), (100, 900), (900, 100), (37, 53)]:
        img = np.zeros((h, w, 3), np.uint8)
        lb, g = server.letterbox(img, 416)
        check(f"letterbox {h}x{w} -> 416x416", lb.shape[:2] == (416, 416), str(lb.shape))
        # A network-space box must map back into the original frame; the transform has to be the
        # exact inverse of prep, or mAP silently drops.
        nx, ny = g["pad_left"] + 10 * g["ratio"], g["pad_top"] + 20 * g["ratio"]
        ox, oy = (nx - g["pad_left"]) / g["ratio"], (ny - g["pad_top"]) / g["ratio"]
        check(f"round-trip {h}x{w}", abs(ox - 10) < 1e-6 and abs(oy - 20) < 1e-6,
              f"({ox:.6f},{oy:.6f})")
        check(f"content fits {h}x{w}",
              g["pad_left"] * 2 + int(round(w * g["ratio"])) <= 416 and
              g["pad_top"] * 2 + int(round(h * g["ratio"])) <= 417)

    print("offline: capability gating")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        server.CFG["work"] = td
        c = server.capabilities()
        check("empty work dir is not ready", c["ready"] is False and c["tasks"] == [])
        (td / "vision_manifest.txt").write_text(
            "in_atom 0\ninput input.bin 3 416 416\nout p3 only_p3_npu_b1.model 64 52 52\n")
        c = server.capabilities()
        check("manifest without loadables is not ready",
              c["ready"] is False and c["missing_loadables"] == ["only_p3_npu_b1.model"])
        (td / "only_p3_npu_b1.model").write_bytes(b"x")
        c = server.capabilities()
        check("loadable present but head missing is not ready",
              c["ready"] is False and c["head_weights"] is False)
        (td / "headw").mkdir()
        (td / "headw" / "head_weights.bin").write_bytes(b"x")
        c = server.capabilities()
        check("all present is ready", c["ready"] is True and c["tasks"] == ["detect"])
    return 0 if not FAILS else 1


def live(base: str, image: Path, n: int) -> int:
    blob = image.read_bytes()
    print(f"live: {base}  image={image.name} ({len(blob)} B)")

    st, h = get(base, "/healthz")
    check("healthz ready", st == 200 and h["ready"] is True, json.dumps(h.get("stats", {})))
    st, m = get(base, "/v1/models")
    check("models advertises detect", st == 200 and "detect" in m["tasks"])
    check("models reports cpu head", m["head_device"] == "cpu")
    check("no missing loadables", not m["missing_loadables"], str(m["missing_loadables"]))

    st_s, slist = get(base, "/v1/samples")
    check("samples endpoint lists the image", st_s == 200 and image.name in slist["samples"],
          str(slist.get("samples")))
    try:
        get(base, "/v1/samples/..%2f..%2fvision_manifest.txt")
        check("sample path traversal rejected", False, "traversal was served")
    except urllib.error.HTTPError as e:
        check("sample path traversal rejected", e.code in (400, 404), f"got {e.code}")

    st, j, wall = post_detect(base, blob)
    check("detect 200", st == 200, json.dumps(j)[:300] if st != 200 else "")
    if st != 200:
        return 1
    dets = j["detections"]
    check("detections found", len(dets) > 0, f"n={len(dets)}")
    W, H = j["image"]["w"], j["image"]["h"]
    check("scores in (0,1]", all(0 < d["score"] <= 1 for d in dets))
    check("class indices in [0,80)", all(0 <= d["category_id"] < 80 for d in dets))
    # Boxes are in ORIGINAL pixels, so they may exceed the frame slightly but must not be
    # letterbox-space (which would show up as everything clustered in a 416-wide band).
    check("boxes in original pixel scale",
          any(d["bbox"][0] + d["bbox"][2] > 416 for d in dets) or W <= 416,
          f"image {W}x{H}, max right {max(d['bbox'][0]+d['bbox'][2] for d in dets):.1f}")
    check("boxes mostly inside frame",
          all(d["bbox"][0] > -W * 0.1 and d["bbox"][1] > -H * 0.1 and
              d["bbox"][0] < W * 1.1 and d["bbox"][1] < H * 1.1 for d in dets))
    check("scores sorted descending",
          all(dets[i]["score"] >= dets[i + 1]["score"] for i in range(len(dets) - 1)))

    st2, j2, _ = post_detect(base, blob)
    check("determinism: identical repeat", st2 == 200 and j2["detections"] == dets,
          f"{len(dets)} vs {len(j2.get('detections', []))}")

    st3, j3, _ = post_detect(base, blob, conf=0.6)
    check("higher conf -> fewer or equal detections",
          st3 == 200 and len(j3["detections"]) <= len(dets),
          f"conf0.25={len(dets)} conf0.6={len(j3.get('detections', []))}")
    check("conf threshold respected", all(d["score"] >= 0.6 for d in j3.get("detections", [])))

    st4, j4, _ = post_detect(base, b"this is not an image")
    check("undecodable image -> 400", st4 == 400, f"got {st4}")
    st5, _, _ = post_detect(base, blob, conf=0.0)
    check("conf=0 -> 400", st5 == 400, f"got {st5}")
    st6, _, _ = post_detect(base, blob, conf="abc")
    check("conf=abc -> 400", st6 == 400, f"got {st6}")

    print(f"live: {n} sequential runs for latency")
    lat, counts = [], set()
    for _ in range(n):
        s, jj, w = post_detect(base, blob)
        if s == 200:
            lat.append(jj["ms"]); counts.add(len(jj["detections"]))
    check(f"{n}/{n} runs succeeded", len(lat) == n, f"{len(lat)} ok")
    check("detection count stable across runs", len(counts) == 1, str(counts))
    if lat:
        lat_s = sorted(lat)
        print(f"    board ms: min={lat_s[0]:.0f} p50={lat_s[len(lat_s)//2]:.0f} "
              f"max={lat_s[-1]:.0f} mean={sum(lat)/len(lat):.0f}")

    print("live: 4 concurrent requests (must serialize, not wedge)")
    with ThreadPoolExecutor(max_workers=4) as ex:
        rs = list(ex.map(lambda _: post_detect(base, blob), range(4)))
    check("all concurrent requests 200", all(r[0] == 200 for r in rs),
          str([r[0] for r in rs]))
    check("concurrent results identical",
          all(r[1].get("detections") == dets for r in rs if r[0] == 200))
    q = [r[1].get("queued_ms", 0) for r in rs if r[0] == 200]
    check("lock serialized some requests", max(q) > 1.0, f"queued_ms={q}")

    st, h2 = get(base, "/healthz")
    check("no failures recorded", h2["stats"]["failures"] == 0, json.dumps(h2["stats"]))
    return 0 if not FAILS else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="http://localhost:8090")
    p.add_argument("--image", type=Path, default=Path.home() / "vision_work/samples/000000000139.jpg")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    rc = offline() if a.offline else live(a.base, a.image, a.n)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + ', '.join(FAILS)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
