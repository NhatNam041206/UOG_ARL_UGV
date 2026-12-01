"""Training/inference preprocessing parity helpers (online transform + pre-rendered copy)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from pydantic import BaseModel

from leafbot.core.config import config_hash
from leafbot.core.registry import PREPROCESSORS, register_builtin_plugins
from leafbot.core.types import Frame

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class PrerenderResult:
    """Summary of a pre-rendered dataset copy produced for training parity."""

    src_dir: Path
    dst_dir: Path
    preprocess_method: str
    preprocess_config_hash: str
    images_transformed: int
    other_files_copied: int
    meta_path: Path


def build_image_transform(
    preprocess_cfg: Mapping[str, Any] | BaseModel,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a reusable BGR `uint8` image transform from any registered preprocess config.

    Guarantees training dataset transforms execute the exact same plugin code as inference.
    """
    register_builtin_plugins()
    raw = (
        preprocess_cfg.model_dump()
        if isinstance(preprocess_cfg, BaseModel)
        else dict(preprocess_cfg)
    )
    method = str(raw.get("method", "none"))
    plugin: Any = PREPROCESSORS.create(method, raw)

    def _transform(image_bgr: np.ndarray) -> np.ndarray:
        if hasattr(plugin, "transform_image"):
            return plugin.transform_image(image_bgr)
        frame = Frame(
            image=image_bgr,
            frame_id=0,
            timestamp=0.0,
            session_id="transform",
            camera_id="transform",
        )
        return plugin.process(frame).image

    return _transform


def prerender_dataset_copy(
    src_dir: str | Path,
    dst_dir: str | Path,
    preprocess_cfg: Mapping[str, Any] | BaseModel,
    *,
    jpeg_quality: int = 95,
) -> PrerenderResult:
    """Write a pre-rendered copy of a YOLO/COCO dataset with identical inference preprocessing.

    - Transforms every image file under `src_dir` using the registered preprocessor plugin.
    - Copies all label, annotation, split, and manifest files verbatim.
    - Updates `dataset.yaml`'s `path` field to point to `dst_dir` if present.
    - Writes `preprocess_meta.json` recording the resolved config and its SHA-256 hash.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("dst_dir must be distinct from src_dir to avoid overwriting raw data.")

    register_builtin_plugins()
    raw = (
        preprocess_cfg.model_dump()
        if isinstance(preprocess_cfg, BaseModel)
        else dict(preprocess_cfg)
    )
    method = str(raw.get("method", "none"))
    validated = PREPROCESSORS.validate_config(method, raw)
    cfg_digest = config_hash(validated)
    transform = build_image_transform(validated)

    dst.mkdir(parents=True, exist_ok=True)
    images_transformed = 0
    other_files_copied = 0

    for src_file in sorted(src.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src)
        dst_file = dst / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        ext = src_file.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            img = cv2.imread(str(src_file), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Failed to read image during pre-rendering: {src_file}")
            out_img = transform(img)
            params: list[int] = (
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                if ext in {".jpg", ".jpeg"}
                else []
            )
            if not cv2.imwrite(str(dst_file), out_img, params):
                raise RuntimeError(f"Failed to write pre-rendered image: {dst_file}")
            images_transformed += 1
        elif src_file.name == "dataset.yaml":
            data = yaml.safe_load(src_file.read_text(encoding="utf-8")) or {}
            if isinstance(data, dict) and "path" in data:
                data["path"] = str(dst.resolve())
                dst_file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            else:
                shutil.copy2(src_file, dst_file)
            other_files_copied += 1
        else:
            shutil.copy2(src_file, dst_file)
            other_files_copied += 1

    meta_path = dst / "preprocess_meta.json"
    meta_payload = {
        "src_dir": str(src.resolve()),
        "dst_dir": str(dst.resolve()),
        "preprocess": validated.model_dump(mode="json"),
        "preprocess_config_hash": cfg_digest,
        "images_transformed": images_transformed,
        "other_files_copied": other_files_copied,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    return PrerenderResult(
        src_dir=src,
        dst_dir=dst,
        preprocess_method=method,
        preprocess_config_hash=cfg_digest,
        images_transformed=images_transformed,
        other_files_copied=other_files_copied,
        meta_path=meta_path,
    )
