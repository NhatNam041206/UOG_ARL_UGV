"""False-positive rate evaluation on leaf-free negative frames (P3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


def evaluate_negatives(
    cfg: PipelineConfig,
    negatives_dir: str | Path,
    *,
    operating_threshold: float | None = None,
) -> dict[str, Any]:
    """Run the unified `Pipeline` on leaf-free negative images and report FP per image."""
    root = Path(negatives_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Negatives directory not found: {root}")

    img_paths = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not img_paths:
        raise ValueError(f"No negative images found under: {root}")

    eval_cfg = cfg.model_copy(deep=True)
    eval_cfg.sinks = []
    eval_cfg.mode = "sync"
    threshold = (
        float(operating_threshold)
        if operating_threshold is not None
        else float(eval_cfg.confidence.accept_threshold)
    )
    eval_cfg.confidence.accept_threshold = threshold

    pipeline = Pipeline(eval_cfg)
    total_fp = 0
    total_raw = 0
    images_with_fp = 0
    per_image: list[dict[str, Any]] = []

    try:
        for idx, img_path in enumerate(img_paths):
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Failed to decode negative image: {img_path}")
            frame = Frame(
                image=image,
                frame_id=idx,
                timestamp=float(idx),
                session_id="negatives",
                camera_id="eval",
                meta={"source_path": str(img_path)},
            )
            result = pipeline.process_frame(frame)
            raw_count = len(result.detections)
            accepted_fp = sum(1 for d in result.detections if d.status == "accepted")
            total_raw += raw_count
            total_fp += accepted_fp
            if accepted_fp > 0:
                images_with_fp += 1
            per_image.append(
                {
                    "image": img_path.name,
                    "fp_at_op": accepted_fp,
                    "raw_detections": raw_count,
                }
            )
    finally:
        pipeline.close()

    n = len(img_paths)
    return {
        "num_images": n,
        "operating_threshold": threshold,
        "total_fp_at_op": total_fp,
        "fp_per_image": round(float(total_fp / n), 6),
        "images_with_fp": images_with_fp,
        "clean_image_rate": round(float((n - images_with_fp) / n), 6),
        "raw_detections_per_image": round(float(total_raw / n), 6),
        "per_image": per_image,
    }
