#!/usr/bin/env python3
"""yolo26_app — CLI over the board vision service (Phase O).

A thin client, not a second inference path: it talks to the same API the web UI uses, so the CLI and
the UI cannot drift. `--task detect|segment` maps to POST /v1/infer.

Usage (from any host that can reach the board):
    python3 yolo26_app.py --image photo.jpg --task detect --conf 0.25
    python3 yolo26_app.py --image photo.jpg --task segment --json out.json
    python3 yolo26_app.py --list            # tasks, streams and capabilities
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def multipart(fields: dict, filename: str, blob: bytes):
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    ct = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    out.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; '
               f'filename="{filename}"\r\nContent-Type: {ct}\r\n\r\n'.encode())
    out.append(blob)
    out.append(f"\r\n--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="http://roma.local:8090")
    p.add_argument("--image", type=Path)
    p.add_argument("--task", choices=["detect", "segment"], default="detect")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--json", type=Path, help="write the raw response here")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    if a.list:
        for ep in ("/healthz", "/v1/models", "/v1/streams"):
            with urllib.request.urlopen(a.base + ep, timeout=30) as r:
                print(ep, json.dumps(json.loads(r.read())))
        return 0
    if not a.image:
        p.error("--image is required unless --list")
    blob = a.image.read_bytes()
    body, ct = multipart({"task": a.task, "conf": str(a.conf), "iou": str(a.iou)},
                         a.image.name, blob)
    req = urllib.request.Request(a.base + "/v1/infer", data=body,
                                headers={"Content-Type": ct}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            j = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:800]}", file=sys.stderr)
        return 1
    if a.json:
        a.json.write_text(json.dumps(j, indent=2))
    print(f'{j["task"]}  {j["n"]} detections  {j["ms"]} ms  '
          f'image {j["image"]["w"]}x{j["image"]["h"]}  head={j["head_device"]}')
    for d in j["detections"]:
        x, y, w, h = d["bbox"]
        extra = "  +mask" if "segmentation" in d else ""
        print(f'  cls {d["category_id"]:2d}  {d["score"]:.4f}  '
              f'[{x:.1f},{y:.1f},{w:.1f},{h:.1f}]{extra}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
