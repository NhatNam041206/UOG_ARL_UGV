"""Shared helpers for the guard v2 scripts (detector cache, manifests, locks, metrics)."""

from __future__ import annotations

import csv
import json
import os
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PostprocessConfig
from leafbot.core.types import Detection, Frame
from leafbot.postprocess.filters import apply_postprocess
from scripts.fit_leafness_guard import (
    DEFAULT_DATA_ROOT,
    DEFAULT_NEG_ROOT,
    DEFAULT_OV_CAL,
    DEFAULT_OV_XML,
    DEFAULT_Y11_CAL,
    DEFAULT_Y11_ONNX,
    _load_coco_split,
)
from scripts.fit_leafness_guard import _build_detectors as _build_detectors_v1

ACCEPT = 0.55
POST_CFG = PostprocessConfig(min_box_px=24, nms_iou=0.6)
DEFAULT_OUT = (
    Path(os.environ.get("ARTIFACT_ROOT", str(Path.home() / "leafbot-run" / "artifacts")))
    / "runs"
    / "guard2"
)
DRAW_ROOT = DEFAULT_NEG_ROOT
COCO_MANIFEST = DEFAULT_NEG_ROOT / "manifest.csv"
DRAW_MANIFEST = DEFAULT_NEG_ROOT / "drawings" / "manifest.csv"
MODELS = ("yolo11n_640_ort", "yolo26n_512_ov_int8")

__all__ = [
    "ACCEPT",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_NEG_ROOT",
    "DEFAULT_OUT",
    "DRAW_MANIFEST",
    "COCO_MANIFEST",
    "MODELS",
    "POST_CFG",
    "build_detectors",
    "dets_from_rows",
    "detect_rows",
    "load_manifest_rows",
    "load_coco_split",
    "take_lock",
    "wilson_free_fppi",
]


def build_detectors(threads: int = 4) -> dict[str, tuple[Any, Any]]:
    """Both shipped detectors with their calibrators (same paths as the guard v1 fit script)."""
    dets = _build_detectors_v1(
        DEFAULT_Y11_ONNX, DEFAULT_Y11_CAL, DEFAULT_OV_XML, DEFAULT_OV_CAL, use_cuda_onnx=False
    )
    _ = threads
    return dets


def load_coco_split(path: Path) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    return _load_coco_split(path)


def detect_rows(
    detectors: dict[str, tuple[Any, Any]], image: np.ndarray, frame_id: int = 0
) -> dict[str, list[list[float]]]:
    """Run each detector once; rows are `[x1, y1, x2, y2, score_raw, score_cal]` (conf >= 0.25)."""
    frame = Frame(image=image, frame_id=frame_id, timestamp=0.0, session_id="c", camera_id="c")
    out: dict[str, list[list[float]]] = {}
    for name, (det, cal) in detectors.items():
        dets = apply_postprocess(det.detect([frame])[0], frame, POST_CFG)
        rows = []
        for d in dets:
            cal_v = float(cal.predict_one(d.score_raw))
            rows.append([*[float(v) for v in d.box_xyxy], float(d.score_raw), cal_v])
        out[name] = rows
    return out


def dets_from_rows(rows: list[list[float]], accept: float = ACCEPT) -> list[Detection]:
    """Rebuild Detection objects as the pipeline's confidence stage leaves them."""
    dets: list[Detection] = []
    for r in rows:
        d = Detection(box_xyxy=(r[0], r[1], r[2], r[3]), score_raw=r[4], score_cal=round(r[5], 6))
        if r[5] < accept:
            d.status = "rejected"
            d.reject_reason = "LOW_SCORE"
        dets.append(d)
    return dets


def load_manifest_rows(path: Path, split: str, groups: tuple[str, ...] | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] != split:
                continue
            if groups is not None and r["group"] not in groups:
                continue
            rows.append(r)
    return rows


def take_lock(lock_path: Path, what: str) -> None:
    """Create the one-shot lock file; refuse when it exists (test halves open at most once)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        raise PermissionError(f"Lock exists, refusing a second open of {what}: {lock_path}")
    lock_path.write_text(json.dumps({"what": what}), encoding="utf-8")


def wilson_free_fppi(counts: list[int]) -> float:
    return float(sum(counts)) / float(max(1, len(counts)))


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh, protocol=4)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as fh:
        return pickle.load(fh)


def read_image(path: Path) -> np.ndarray | None:
    return cv2.imread(str(path), cv2.IMREAD_COLOR)
