"""COCO run-length masks (RLE) -> binary mask, polygons and tight box.

Two COCO forms are read, the same way pycocotools reads them:
- uncompressed: `counts` is a list of run lengths;
- compressed: `counts` is the pycocotools string (5-bit groups, delta coded from the second run on).

Both describe one column-major mask of `size = [height, width]`: the runs alternate background
(0) and leaf (1), starting with background. The decoder is checked against pycocotools in the unit
tests (`tests/unit/test_blackgram_soycotton.py`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from leafbot.data.coco_utils import mask_to_polygons_and_bbox


def decode_compressed_counts(text: str) -> list[int]:
    """Decode a pycocotools compressed RLE string into run lengths."""
    counts: list[int] = []
    pos = 0
    while pos < len(text):
        value = 0
        shift = 0
        more = True
        while more:
            if pos >= len(text):
                raise ValueError("compressed RLE counts end inside a run length")
            c = ord(text[pos]) - 48
            value |= (c & 0x1F) << (5 * shift)
            more = bool(c & 0x20)
            pos += 1
            shift += 1
            if not more and (c & 0x10):
                value |= -1 << (5 * shift)  # sign extension of the last group
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def rle_to_mask(segmentation: dict[str, Any]) -> np.ndarray:
    """Binary (height, width) uint8 mask of one COCO RLE segmentation."""
    height, width = (int(v) for v in segmentation["size"])
    counts = segmentation["counts"]
    runs = decode_compressed_counts(counts) if isinstance(counts, str) else [int(v) for v in counts]
    flat = np.zeros(height * width, dtype=np.uint8)
    pos = 0
    value = 0
    for run in runs:
        if run < 0:
            raise ValueError(f"negative run length {run} in RLE")
        if value:
            flat[pos : pos + run] = 1
        pos += run
        value = 1 - value
    if pos != height * width:
        raise ValueError(f"RLE runs cover {pos} pixels, the size says {height * width}")
    # Column-major: flat index = column * height + row.
    return np.ascontiguousarray(flat.reshape((width, height)).T)


def is_rle(segmentation: Any) -> bool:
    return isinstance(segmentation, dict) and "counts" in segmentation and "size" in segmentation


def rle_to_polygons(
    segmentation: dict[str, Any],
) -> tuple[list[list[float]], tuple[float, float, float, float] | None, float]:
    """(polygons, tight [x, y, w, h] or None when the mask is empty, pixel area)."""
    return mask_to_polygons_and_bbox(rle_to_mask(segmentation))
