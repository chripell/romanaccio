"""Mask geometry shared by the board server and the offline scorer.

Masks come off the board as COCO **uncompressed** RLE at proto resolution (104x104 for a 416
input), column-major. The letterbox undo must happen exactly once and identically wherever it is
done -- if the server resampled differently from the scorer, the UI and the mAP number would
describe different masks. Hence one implementation, imported by both.

Only numpy at import time; cv2 is imported inside the function that needs it.
"""

from __future__ import annotations

import numpy as np


def decode_rle(seg: dict) -> np.ndarray:
    h, w = seg["size"]
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in seg["counts"]:
        flat[pos:pos + c] = val
        pos += c
        val ^= 1
    if pos != h * w:
        raise ValueError(f"RLE covers {pos} of {h*w} pixels")
    return flat.reshape((h, w), order="F")


def to_original(mask: np.ndarray, geo: dict, size: int) -> np.ndarray:
    """Undo letterbox on a proto-resolution mask, in one resampling step."""
    import cv2
    ph, pw = mask.shape
    s = size / ph                                   # network pixels per proto pixel
    x0 = geo["pad_left"] / s
    y0 = geo["pad_top"] / s
    x1 = (geo["pad_left"] + round(geo["orig_w"] * geo["ratio"])) / s
    y1 = (geo["pad_top"] + round(geo["orig_h"] * geo["ratio"])) / s
    ix0, iy0 = int(np.floor(x0)), int(np.floor(y0))
    ix1, iy1 = int(np.ceil(x1)), int(np.ceil(y1))
    crop = mask[iy0:iy1, ix0:ix1]
    if crop.size == 0:
        return np.zeros((geo["orig_h"], geo["orig_w"]), dtype=np.uint8)
    # Shift by the fractional part so the crop boundary is not rounded twice.
    M = np.float32([[1, 0, -(x0 - ix0)], [0, 1, -(y0 - iy0)]])
    shifted = cv2.warpAffine(crop.astype(np.float32), M, (crop.shape[1], crop.shape[0]),
                             flags=cv2.INTER_NEAREST, borderValue=0)
    out = cv2.resize(shifted, (geo["orig_w"], geo["orig_h"]), interpolation=cv2.INTER_NEAREST)
    return (out > 0.5).astype(np.uint8)


def encode_rle_counts(mask: np.ndarray) -> dict:
    """Uncompressed RLE counts, column-major, as plain ints (JSON-friendly).

    The leading run is zeros and may be length 0. `np.diff(idx)` alone drops that first run and
    silently shortens the encoding, which decodes to a shifted mask -- so prepend the 0 boundary.
    """
    flat = np.ascontiguousarray(mask, dtype=np.uint8).flatten(order="F")
    idx = np.flatnonzero(np.diff(np.concatenate(([0], flat, [0]))))
    # Boundaries must include both ends: 0 for the leading zeros run (length 0 if the mask starts
    # at 1) and size for the trailing run. Omitting either silently shortens the encoding, and an
    # all-zero mask has no transitions at all yet still needs one run of `size`.
    counts = np.diff(np.concatenate(([0], idx, [flat.size])))
    if int(counts.sum()) != flat.size:
        raise ValueError(f"RLE covers {int(counts.sum())} of {flat.size} pixels")
    return {"size": [int(mask.shape[0]), int(mask.shape[1])],
            "counts": [int(c) for c in counts]}
