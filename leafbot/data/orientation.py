"""Which frame the labels use for each image, and how the training copy is written in that frame.

A JPEG has stored pixels and an EXIF orientation tag (274). Viewers and OpenCV's default `imread`
rotate the stored pixels by that tag. Label coordinates were made on one of two frames:

- `stored`: the stored pixels (the tag is ignored by the labels).
- `displayed`: the pixels after the EXIF rotation.
- `none`: orientation 0 or 1, so both frames are the same.
- `ambiguous`: the labels fit neither frame, or the sizes cannot decide. Excluded from training.
- `missing`: the image file is not in the folder.

Decision per image, never guessed:
1. Declared size (VOC XML `<size>`, `size_source == "xml"`): equal to the stored size means
   `stored`; equal to the stored size with width and height swapped, with orientation 5 to 8, means
   `displayed`; anything else is ambiguous.
2. No declared size (the size came from the image itself): every label point fits the stored
   frame and not the displayed frame means `stored`; the reverse means `displayed`;
   otherwise ambiguous.
3. Orientations 2, 3 and 4 keep the size, so sizes cannot decide: ambiguous.

The training copy is written in the frame the labels use. `stored` copies drop the tag and keep
the stored pixels. `displayed` copies have the rotation applied to the pixels. Both are re-encoded
once as JPEG at quality 95 (the only lossy step; labels are never changed). `none` copies are
byte copies.
"""

from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

EXIF_ORIENTATION_TAG = 274
TRAINING_JPEG_QUALITY = 95
POINT_TOLERANCE_PX = 1.0
SWAPPED_ORIENTATIONS = frozenset({5, 6, 7, 8})
NO_ROTATION_ORIENTATIONS = frozenset({0, 1})
FRAMES = ("stored", "displayed", "none", "ambiguous", "missing")


@dataclass(frozen=True)
class FrameDecision:
    frame: str
    orientation: int
    reason: str


def stored_image_info(path: str | Path) -> tuple[int, int, int]:
    """(stored width, stored height, EXIF orientation) without decoding the pixels."""
    from PIL import Image

    with Image.open(path) as im:
        width, height = im.size
        orientation = int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)
    return int(width), int(height), orientation


def read_in_frame(path: str | Path, frame: str) -> Any:
    """BGR pixels in the given frame. `stored` ignores the EXIF tag; others use the default read."""
    flags = cv2.IMREAD_COLOR
    if frame == "stored":
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    return cv2.imread(str(path), flags)


def _fits(points: list[tuple[float, float]], width: int, height: int) -> bool:
    tol = POINT_TOLERANCE_PX
    return all(-tol <= x <= width + tol and -tol <= y <= height + tol for x, y in points)


def decide_frame(
    stored_wh: tuple[int, int],
    orientation: int,
    points: list[tuple[float, float]],
    declared_wh: tuple[int, int] | None = None,
) -> FrameDecision:
    """Decide the label frame of one image (rules in the module docstring)."""
    w, h = stored_wh
    if orientation in NO_ROTATION_ORIENTATIONS:
        if declared_wh is not None and declared_wh != (w, h):
            return FrameDecision(
                "ambiguous", orientation, f"declared {declared_wh} differs from stored {(w, h)}"
            )
        # No rotation, so there is no frame question. Labels outside the image are an annotation
        # matter for the EDA sanity counts; they do not decide the frame here.
        return FrameDecision(
            "none", orientation, "orientation 1: stored and displayed frames are the same"
        )
    if orientation not in SWAPPED_ORIENTATIONS:
        return FrameDecision(
            "ambiguous",
            orientation,
            f"orientation {orientation} keeps the size (mirror or 180 degrees); not decidable",
        )
    if declared_wh is not None:
        if declared_wh == (w, h):
            return FrameDecision(
                "stored", orientation, f"declared size {declared_wh} is the stored frame"
            )
        if declared_wh == (h, w):
            return FrameDecision(
                "displayed", orientation, f"declared size {declared_wh} is the displayed frame"
            )
        return FrameDecision(
            "ambiguous", orientation, f"declared size {declared_wh} matches neither frame"
        )
    if not points:
        return FrameDecision("stored", orientation, "no labels: no frame to match")
    fits_stored = _fits(points, w, h)
    fits_displayed = _fits(points, h, w)
    if fits_stored and not fits_displayed:
        return FrameDecision("stored", orientation, "label points fit the stored frame only")
    if fits_displayed and not fits_stored:
        return FrameDecision("displayed", orientation, "label points fit the displayed frame only")
    if fits_stored and fits_displayed:
        return FrameDecision("ambiguous", orientation, "label points fit both frames")
    return FrameDecision("ambiguous", orientation, "label points fit neither frame")


def _points_of(ann: dict[str, Any]) -> list[tuple[float, float]]:
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and seg[0]:
        flat = seg[0]
        return [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        x, y, bw, bh = (float(v) for v in bbox)
        return [(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]
    return []


def annotate_label_frames(coco: dict[str, Any], images_root: str | Path) -> dict[str, Any]:
    """Set `attributes.label_frame` (and orientation, reason) on every canonical image, in place.

    `width` and `height` of a `displayed` image are set to the displayed size, so the canonical
    COCO describes the frame its labels use. Returns the counts and the ambiguous list.
    """
    root = Path(images_root)
    points_by_image: dict[int, list[tuple[float, float]]] = {}
    for ann in coco.get("annotations", []):
        points_by_image.setdefault(int(ann["image_id"]), []).extend(_points_of(ann))
    counts: Counter[str] = Counter()
    ambiguous: list[dict[str, str]] = []
    for img in coco.get("images", []):
        attrs = img.setdefault("attributes", {})
        path = root / img["file_name"]
        if not path.is_file():
            attrs.update(
                label_frame="missing", exif_orientation=None, frame_reason="file not found"
            )
            counts["missing"] += 1
            continue
        width, height, orientation = stored_image_info(path)
        declared = None
        if attrs.get("size_source") == "xml":
            declared = (int(img["width"]), int(img["height"]))
        decision = decide_frame(
            (width, height), orientation, points_by_image.get(int(img["id"]), []), declared
        )
        attrs.update(
            label_frame=decision.frame,
            exif_orientation=decision.orientation,
            frame_reason=decision.reason,
        )
        counts[decision.frame] += 1
        if decision.frame == "ambiguous":
            ambiguous.append({"file_name": img["file_name"], "reason": decision.reason})
            continue
        if decision.frame == "displayed":
            img["width"], img["height"] = height, width
        else:
            img["width"], img["height"] = width, height
    return {
        "counts": {name: counts.get(name, 0) for name in FRAMES},
        "ambiguous": ambiguous,
    }


def write_training_copy(src: str | Path, dst: str | Path, frame: str, orientation: int) -> str:
    """Write one training image in the frame its labels use. Returns the kind of copy written."""
    if frame == "none" or orientation in NO_ROTATION_ORIENTATIONS:
        shutil.copy2(src, dst)
        return "copied"
    if frame not in {"stored", "displayed"}:
        raise ValueError(f"cannot write a training copy for frame {frame!r}")
    if Path(dst).suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError(f"orientation copy supports JPEG only: {dst}")
    pixels = read_in_frame(src, frame)
    if pixels is None:
        raise ValueError(f"cannot read image: {src}")
    cv2.imwrite(str(dst), pixels, [cv2.IMWRITE_JPEG_QUALITY, TRAINING_JPEG_QUALITY])
    return "restamped" if frame == "stored" else "rotated"
