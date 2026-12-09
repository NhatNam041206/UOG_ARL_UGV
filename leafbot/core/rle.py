"""Lossless uncompressed COCO RLE mask encoding/decoding and contour polygon extraction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def encode_mask_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode an `HxW` binary mask into standard uncompressed COCO RLE (column-major).

    `counts` alternates run lengths starting with the number of leading 0s in Fortran order.
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {arr.shape}.")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = arr.ravel(order="F")
    n = int(flat.size)
    if n == 0:
        return {"size": [h, w], "counts": []}

    # Find indices where pixel value flips
    diffs = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], diffs))
    ends = np.concatenate((diffs, [n]))
    lengths = (ends - starts).tolist()

    counts: list[int] = []
    if flat[0]:
        counts.append(0)
    counts.extend(int(v) for v in lengths)
    return {"size": [h, w], "counts": counts}


def decode_mask_rle(rle: dict[str, Any]) -> np.ndarray:
    """Decode an uncompressed COCO RLE dict back into an `HxW` boolean mask."""
    size = rle.get("size")
    counts = rle.get("counts")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError(f"Invalid RLE size: {size!r}")
    if not isinstance(counts, list):
        raise ValueError("Invalid RLE counts: expected list of ints.")
    h, w = int(size[0]), int(size[1])
    total = h * w
    flat = np.zeros(total, dtype=bool)
    pos = 0
    val = False
    for run in counts:
        run_len = int(run)
        if run_len < 0 or pos + run_len > total:
            raise ValueError(f"Invalid RLE run length {run_len} at offset {pos} (total={total}).")
        if val and run_len > 0:
            flat[pos : pos + run_len] = True
        pos += run_len
        val = not val
    if pos != total:
        raise ValueError(f"RLE decoded length {pos} does not match size {h}x{w}={total}.")
    return flat.reshape((h, w), order="F")


def mask_to_polygon(mask: np.ndarray, *, max_points: int = 64) -> list[list[float]]:
    """Extract a simplified outer contour polygon `[[x, y], ...]` from a 2D boolean mask."""
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.ndim != 2 or not np.any(arr):
        return []
    contours, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3:
        return []
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, max(1.0, 0.005 * peri), True)
    pts = approx.reshape(-1, 2)
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
        pts = pts[idx]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
