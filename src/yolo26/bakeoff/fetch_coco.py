#!/usr/bin/env python3
"""Fetch COCO val2017 reproducibly and select a deterministic image subset.

One download serves three phases: Phase A golden data, Phase B INT8 calibration, Phase F mAP.
The manifest records URL, byte count and SHA-256 so a re-run rejects a corrupt cache, and the
subset is chosen by sorted-name stride so the same images are used every time.

Usage:
    python fetch_coco.py --dest ~/data
    python fetch_coco.py --dest ~/data --subset 32 --subset-out golden_images.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

FILES = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=Path("~/data").expanduser())
    p.add_argument("--subset", type=int, default=32)
    p.add_argument("--subset-out", type=Path, default=None)
    p.add_argument("--skip-annotations", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    dest = args.dest.expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "coco_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    entries = manifest.get("files", {})

    for name, url in FILES.items():
        if name.startswith("annotations") and args.skip_annotations:
            continue
        archive = dest / name
        expected = entries.get(name, {}).get("sha256")
        need = args.force or not archive.is_file()
        if archive.is_file() and not need:
            actual = sha256_of(archive)
            if expected and actual != expected:
                print(f"[!] {name} digest mismatch, re-downloading")
                need = True
            else:
                print(f"[=] reusing {name} ({actual[:16]}…)")
        if need:
            print(f"[get] {url}")
            with urllib.request.urlopen(url, timeout=300) as resp, archive.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 20)
            actual = sha256_of(archive)
            if expected and actual != expected:
                archive.unlink()
                raise SystemExit(f"{name}: digest {actual} != expected {expected}; removed")
            print(f"[ok] {archive.stat().st_size} bytes, sha256 {actual}")
        else:
            actual = sha256_of(archive)
        entries[name] = {"url": url, "bytes": archive.stat().st_size, "sha256": actual}

        target = dest / ("val2017" if name == "val2017.zip" else "annotations")
        if not target.is_dir() or args.force:
            print(f"[unzip] {name} -> {dest}")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)

    images = sorted((dest / "val2017").glob("*.jpg"))
    if len(images) < 100:
        raise SystemExit(f"only {len(images)} images found under {dest/'val2017'}")
    n = min(args.subset, len(images))
    stride = len(images) / n
    subset = [images[int(i * stride)] for i in range(n)]

    manifest = {"files": entries, "val2017_images": len(images),
                "subset_n": n, "subset_stride": round(stride, 4),
                "subset": [p.name for p in subset]}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if args.subset_out:
        args.subset_out.write_text("\n".join(str(p) for p in subset) + "\n")
        print(f"[out] {args.subset_out}")
    print(f"[out] {manifest_path}")
    print(f"     {len(images)} images, subset {n} (stride {stride:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
