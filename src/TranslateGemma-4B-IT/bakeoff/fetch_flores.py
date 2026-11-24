#!/usr/bin/env python3
"""Download and extract FLORES-200 reproducibly, recording a digest manifest.

FLORES-200 is public (CC-BY-SA) and needs no HF licence, so the bake-off data can be prepared
before any gated model is available. This script exists so the sample can be regenerated from a
command rather than from "download it manually and point at the folder".

The manifest records URL, byte count and SHA-256. A re-run reuses a cached archive only if its
digest still matches, so a truncated or substituted download cannot silently feed the scorer.

Usage:
    python fetch_flores.py --dest ~/data
    python make_sample.py --flores-dir ~/data/flores200_dataset/devtest \
        --pairs en-de en-fr en-zh en-cs --n 30 --out sample.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

URLS = [
    "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
    "https://tinyurl.com/flores200dataset",
]
ARCHIVE = "flores200_dataset.tar.gz"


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
    p.add_argument("--sha256", default=None,
                   help="expected digest; verified if given, otherwise recorded on first download")
    p.add_argument("--force", action="store_true", help="re-download even if cached")
    args = p.parse_args()

    dest = args.dest.expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / ARCHIVE
    manifest_path = dest / "flores200_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    expected = args.sha256 or manifest.get("sha256")
    need_download = args.force or not archive.is_file()
    if archive.is_file() and not need_download:
        actual = sha256_of(archive)
        if expected and actual != expected:
            print(f"[!] cached archive digest mismatch\n    expected {expected}\n    actual   {actual}")
            need_download = True
        else:
            print(f"[=] reusing cached {archive} ({actual[:16]}…)")

    used_url = manifest.get("url")
    if need_download:
        last_exc = None
        for url in URLS:
            try:
                print(f"[get] {url}")
                with urllib.request.urlopen(url, timeout=120) as resp, archive.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                used_url = url
                break
            except Exception as exc:
                last_exc = exc
                print(f"[!] {type(exc).__name__}: {exc}")
        else:
            raise SystemExit(f"all download URLs failed; last error: {last_exc}")
        actual = sha256_of(archive)
        if expected and actual != expected:
            archive.unlink()
            raise SystemExit(f"downloaded digest {actual} != expected {expected}; archive removed")
        print(f"[ok] {archive.stat().st_size} bytes, sha256 {actual}")
    else:
        actual = sha256_of(archive)

    out_dir = dest / "flores200_dataset"
    if not out_dir.is_dir() or args.force:
        print(f"[untar] -> {dest}")
        with tarfile.open(archive) as tf:
            # filter="data" rejects absolute paths, .. escapes and device nodes.
            tf.extractall(dest, filter="data")
    devtest = out_dir / "devtest"
    if not devtest.is_dir():
        raise SystemExit(f"expected {devtest} after extraction; archive layout changed?")
    n_files = len(list(devtest.glob("*.devtest")))
    if n_files < 200:
        raise SystemExit(f"only {n_files} devtest files found, expected 200 languages")

    manifest = {"url": used_url, "archive": str(archive), "bytes": archive.stat().st_size,
                "sha256": actual, "devtest_dir": str(devtest), "devtest_files": n_files}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[out] {manifest_path}")
    print(f"     {n_files} languages in {devtest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
