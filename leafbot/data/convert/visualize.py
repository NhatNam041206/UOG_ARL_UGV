"""Visual sanity-check renderer for converted COCO datasets and labeling guide examples."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data.coco_utils import load_coco


def draw_coco_annotations(
    image: np.ndarray,
    annotations: list[dict[str, Any]],
) -> np.ndarray:
    """Draw COCO bounding boxes, optional polygon masks, and flags onto a copy of `image`."""
    canvas = image.copy()
    overlay = image.copy()

    for ann in annotations:
        ignore = bool(ann.get("ignore", 0))
        truncated = bool(ann.get("truncated", False))
        color = (0, 165, 255) if ignore else ((255, 180, 0) if truncated else (40, 220, 40))

        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 6:
                    pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                    cv2.fillPoly(overlay, [pts], color)

        x, y, w, h = [int(round(v)) for v in ann["bbox"]]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        orig_cls = str((ann.get("attributes") or {}).get("original_class", "leaf"))
        tag = f"leaf ({orig_cls})"
        if ignore:
            tag += " [IGNORE]"
        elif truncated:
            tag += " [TRUNC]"
        cv2.putText(
            canvas,
            tag,
            (x, max(16, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0, canvas)
    return canvas


def render_data_check(
    coco_json: str | Path,
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    num_samples: int = 20,
    seed: int = 42,
) -> list[Path]:
    """Render up to `num_samples` random annotated images for P2.2 visual verification."""
    coco = load_coco(coco_json)
    img_root = Path(images_dir)
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    images = list(coco.get("images", []))
    if not images:
        return []

    rng = np.random.default_rng(seed)
    count = min(int(num_samples), len(images))
    chosen_indices = rng.choice(len(images), size=count, replace=False)

    rendered: list[Path] = []
    for order_idx, img_idx in enumerate(sorted(int(i) for i in chosen_indices)):
        img_meta = images[img_idx]
        img_path = img_root / str(img_meta["file_name"])
        if not img_path.is_file():
            continue
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        vis = draw_coco_annotations(frame, anns_by_img.get(int(img_meta["id"]), []))
        out_path = dest_dir / f"check_{order_idx:03d}_{Path(str(img_meta['file_name'])).stem}.jpg"
        cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        rendered.append(out_path)
    return rendered


def render_labeling_guide_examples(out_dir: str | Path) -> list[Path]:
    """Generate synthetic side-by-side GOOD vs BAD labeling examples on demand (no repo assets)."""
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    def _make_panel(title: str, good: bool) -> np.ndarray:
        panel = np.full((260, 320, 3), (55, 78, 105), dtype=np.uint8)
        border_color = (40, 200, 40) if good else (40, 40, 220)
        cv2.rectangle(panel, (0, 0), (319, 259), border_color, 4)
        cv2.putText(
            panel,
            title,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return panel

    # Example 1: Tight blade box (exclude petiole) vs loose box including petiole
    good1 = _make_panel("GOOD: Tight blade (no petiole)", True)
    bad1 = _make_panel("BAD: Includes petiole & loose", False)
    for img in (good1, bad1):
        cv2.line(img, (75, 150), (130, 145), (30, 120, 40), 5)  # petiole
        cv2.ellipse(img, (185, 140), (55, 32), -10, 0, 360, (35, 175, 45), -1)
    cv2.rectangle(good1, (130, 106), (241, 174), (40, 230, 40), 2)
    cv2.rectangle(bad1, (70, 90), (260, 195), (40, 40, 230), 2)
    p1 = dest_dir / "example_01_blade_vs_petiole.png"
    cv2.imwrite(str(p1), np.hstack([good1, bad1]))
    outputs.append(p1)

    # Example 2: Separate overlapping leaves vs merged box
    good2 = _make_panel("GOOD: Separate boxes", True)
    bad2 = _make_panel("BAD: Merged cluster box", False)
    for img in (good2, bad2):
        cv2.ellipse(img, (130, 130), (50, 28), 20, 0, 360, (35, 165, 45), -1)
        cv2.ellipse(img, (195, 160), (50, 28), -25, 0, 360, (45, 195, 55), -1)
    cv2.rectangle(good2, (80, 98), (180, 162), (40, 230, 40), 2)
    cv2.rectangle(good2, (145, 128), (245, 192), (40, 230, 40), 2)
    cv2.rectangle(bad2, (80, 98), (245, 192), (40, 40, 230), 2)
    p2 = dest_dir / "example_02_overlapping_leaves.png"
    cv2.imwrite(str(p2), np.hstack([good2, bad2]))
    outputs.append(p2)

    # Example 3: Border truncated + small ignore vs missing flags
    good3 = _make_panel("GOOD: TRUNC + IGNORE flags", True)
    bad3 = _make_panel("BAD: Unflagged / tiny as leaf", False)
    for img in (good3, bad3):
        cv2.ellipse(img, (20, 135), (45, 28), 0, 0, 360, (35, 175, 45), -1)  # border cut
        cv2.ellipse(img, (240, 150), (7, 5), 0, 0, 360, (35, 175, 45), -1)  # < 16 px tiny
    cv2.rectangle(good3, (0, 107), (65, 163), (255, 180, 0), 2)
    cv2.putText(good3, "TRUNC", (6, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)
    cv2.rectangle(good3, (233, 145), (247, 155), (0, 165, 255), 2)
    cv2.putText(good3, "IGNORE", (220, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
    cv2.rectangle(bad3, (0, 107), (65, 163), (40, 40, 230), 2)
    cv2.rectangle(bad3, (233, 145), (247, 155), (40, 40, 230), 2)
    p3 = dest_dir / "example_03_truncated_and_ignore.png"
    cv2.imwrite(str(p3), np.hstack([good3, bad3]))
    outputs.append(p3)

    return outputs
