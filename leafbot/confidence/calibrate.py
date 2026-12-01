"""Temperature scaling and isotonic regression confidence calibrators (P6.3)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from leafbot.postprocess.merge import compute_iou

_EPS = 1e-6


def _clip_probs(scores: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(scores, dtype=np.float64), _EPS, 1.0 - _EPS)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(probs: np.ndarray) -> np.ndarray:
    p = _clip_probs(probs)
    return np.log(p / (1.0 - p))


class Calibrator(Protocol):
    """Protocol implemented by all confidence calibrators."""

    method: str

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray: ...

    def predict_one(self, score: float) -> float: ...

    def to_dict(self) -> dict[str, Any]: ...

    def save(self, path: str | Path) -> Path: ...


class TemperatureCalibrator:
    """Single-parameter temperature scaling on logit scores: `sigmoid(logit(p) / T)`."""

    method: Literal["temperature"] = "temperature"

    def __init__(
        self,
        temperature: float = 1.0,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"Temperature must be positive, got {temperature}")
        self.temperature = float(temperature)
        self.meta: dict[str, Any] = dict(meta or {})

    def fit(
        self,
        scores: Sequence[float] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
        *,
        split: str = "val",
    ) -> TemperatureCalibrator:
        """Fit scalar temperature minimizing binary cross-entropy strictly on `split='val'`."""
        if split != "val":
            raise PermissionError(
                f"Calibrator fitting is only permitted on split='val', got split={split!r}. "
                "Never fit calibration on 'test' or 'train'."
            )
        s = _clip_probs(np.asarray(scores, dtype=np.float64))
        y = np.asarray(labels, dtype=np.float64)
        if s.size == 0 or s.size != y.size:
            raise ValueError("Calibration scores and labels must be non-empty and equal length.")

        logits = _logit(s)

        def _nll(temp: float) -> float:
            p = _clip_probs(_sigmoid(logits / temp))
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize_scalar(_nll, bounds=(0.05, 20.0), method="bounded")
        self.temperature = float(res.x)
        return self

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Map raw scores in `[0, 1]` to calibrated probabilities in `(0, 1)`."""
        arr = np.asarray(scores, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return _sigmoid(_logit(arr) / self.temperature)

    def predict_one(self, score: float) -> float:
        """Calibrate a single scalar detection score."""
        return float(self.predict([float(score)])[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator parameters and metadata to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "temperature": round(self.temperature, 6),
            "meta": dict(self.meta),
        }

    def save(self, path: str | Path) -> Path:
        """Write calibrator JSON to `path`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


class IsotonicCalibrator:
    """Non-parametric monotonic isotonic regression calibrator serialized as JSON knots."""

    method: Literal["isotonic"] = "isotonic"

    def __init__(
        self,
        x_thresholds: Sequence[float] = (0.0, 1.0),
        y_thresholds: Sequence[float] = (0.0, 1.0),
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if len(x_thresholds) < 2 or len(x_thresholds) != len(y_thresholds):
            raise ValueError("Isotonic calibrator requires >= 2 matching (x, y) threshold points.")
        self.x_thresholds = [float(v) for v in x_thresholds]
        self.y_thresholds = [float(v) for v in y_thresholds]
        self.meta: dict[str, Any] = dict(meta or {})

    def fit(
        self,
        scores: Sequence[float] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
        *,
        split: str = "val",
    ) -> IsotonicCalibrator:
        """Fit monotonic isotonic regression strictly on `split='val'`."""
        if split != "val":
            raise PermissionError(
                f"Calibrator fitting is only permitted on split='val', got split={split!r}. "
                "Never fit calibration on 'test' or 'train'."
            )
        s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
        y = np.asarray(labels, dtype=np.float64)
        if s.size == 0 or s.size != y.size:
            raise ValueError("Calibration scores and labels must be non-empty and equal length.")

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(s, y)
        xs = np.asarray(iso.X_thresholds_, dtype=np.float64)
        ys = np.asarray(iso.y_thresholds_, dtype=np.float64)
        if xs.size < 2:
            val = float(ys[0]) if ys.size == 1 else float(np.mean(y))
            self.x_thresholds = [0.0, 1.0]
            self.y_thresholds = [val, val]
        else:
            self.x_thresholds = [round(float(v), 6) for v in xs]
            self.y_thresholds = [round(float(v), 6) for v in ys]
        return self

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate piecewise-linear isotonic mapping clipped to `[0, 1]`."""
        arr = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.clip(np.interp(arr, self.x_thresholds, self.y_thresholds), 0.0, 1.0)

    def predict_one(self, score: float) -> float:
        """Calibrate a single scalar detection score."""
        return float(self.predict([float(score)])[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize knots and metadata to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "x_thresholds": list(self.x_thresholds),
            "y_thresholds": list(self.y_thresholds),
            "meta": dict(self.meta),
        }

    def save(self, path: str | Path) -> Path:
        """Write calibrator JSON to `path`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


def fit_calibrator(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    method: Literal["temperature", "isotonic"] = "temperature",
    split: str = "val",
    out_path: str | Path | None = None,
    meta: dict[str, Any] | None = None,
) -> TemperatureCalibrator | IsotonicCalibrator:
    """Fit a temperature or isotonic calibrator strictly on `split='val'` and optionally save it."""
    if split != "val":
        raise PermissionError(
            f"Calibrator fitting is only permitted on split='val', got split={split!r}. "
            "Never fit calibration on 'test' or 'train'."
        )
    cal_meta = dict(meta or {})
    cal_meta["split"] = split
    cal: TemperatureCalibrator | IsotonicCalibrator
    if method == "temperature":
        cal = TemperatureCalibrator(meta=cal_meta).fit(scores, labels, split=split)
    elif method == "isotonic":
        cal = IsotonicCalibrator(meta=cal_meta).fit(scores, labels, split=split)
    else:
        raise ValueError(f"Unsupported calibration method: {method!r}")

    if out_path is not None:
        cal.save(out_path)
    return cal


def load_calibrator(path: str | Path) -> TemperatureCalibrator | IsotonicCalibrator:
    """Load a saved `TemperatureCalibrator` or `IsotonicCalibrator` from JSON."""
    cal_path = Path(path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibrator file not found: {cal_path}")
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    method = str(data.get("method", ""))
    meta = dict(data.get("meta") or {})
    if method == "temperature":
        return TemperatureCalibrator(temperature=float(data["temperature"]), meta=meta)
    if method == "isotonic":
        return IsotonicCalibrator(
            x_thresholds=data["x_thresholds"],
            y_thresholds=data["y_thresholds"],
            meta=meta,
        )
    raise ValueError(f"Unknown calibrator method {method!r} in {cal_path}")


def match_detections_to_gt_labels(
    gt_coco: dict[str, Any],
    predictions: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Match COCO predictions to GT boxes (respecting `ignore`) and return `(scores, is_tp)`."""
    gt_by_img: dict[int, list[tuple[tuple[float, float, float, float], bool]]] = {}
    for ann in gt_coco.get("annotations", []):
        img_id = int(ann["image_id"])
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        box = (bx, by, bx + bw, by + bh)
        is_ign = int(ann.get("ignore", 0)) == 1 or int(ann.get("iscrowd", 0)) == 1
        gt_by_img.setdefault(img_id, []).append((box, is_ign))

    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for pred in predictions:
        preds_by_img.setdefault(int(pred["image_id"]), []).append(pred)

    scores: list[float] = []
    labels: list[int] = []
    for img_id, img_preds in sorted(preds_by_img.items()):
        img_gts = gt_by_img.get(img_id, [])
        active_gts = [box for box, ign in img_gts if not ign]
        ignore_gts = [box for box, ign in img_gts if ign]
        matched = [False] * len(active_gts)

        for pred in sorted(img_preds, key=lambda p: float(p["score"]), reverse=True):
            bx, by, bw, bh = [float(v) for v in pred["bbox"]]
            pbox = (bx, by, bx + bw, by + bh)
            best_iou = 0.0
            best_idx = -1
            for idx, gbox in enumerate(active_gts):
                if matched[idx]:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0 and best_iou >= iou_threshold:
                matched[best_idx] = True
                scores.append(float(pred["score"]))
                labels.append(1)
            else:
                overlaps_ignore = any(
                    compute_iou(pbox, igbox) >= iou_threshold for igbox in ignore_gts
                )
                if not overlaps_ignore:
                    scores.append(float(pred["score"]))
                    labels.append(0)

    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
