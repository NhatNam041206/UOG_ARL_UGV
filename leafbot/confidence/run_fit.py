"""Fit a confidence calibrator and reject threshold for one finished training run (P6.3, P6.4).

Called by `leafbot.train.queue` after each run's validation evaluation. Inputs are the run's
raw val detections (`detections.json`) and the val COCO ground truth. Everything is fitted on
`split='val'` only; any other split is refused. Metrics written here (ECE before/after, AURC,
selected threshold) are computed from the same val detections, so they are in-sample numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from leafbot.confidence.calibrate import fit_calibrator, match_detections_to_gt_labels
from leafbot.confidence.reject import select_reject_threshold
from leafbot.eval.calibration import compute_ece
from leafbot.eval.risk_coverage import compute_risk_coverage

CALIBRATION_JSON_NAME = "calibration.json"


def fit_run_calibration(
    eval_dir: str | Path,
    coco_val_json: str | Path,
    out_path: str | Path,
    *,
    split: str = "val",
    method: Literal["temperature", "isotonic"] = "temperature",
    max_error_rate: float = 0.05,
    iou_threshold: float = 0.5,
) -> dict[str, Any] | None:
    """Fit a calibrator on a run's val detections, save it to `out_path`, and report metrics.

    Returns `None` (and writes nothing) when the run has no `detections.json` or no detection
    matches anything. Raises `PermissionError` for any `split` other than `'val'`.

    Side effects: saves the calibrator JSON at `out_path` and writes `calibration.json` (ECE bins
    before and after, risk-coverage summary, selected reject threshold) next to `detections.json`.
    The reject threshold is stored in the calibrator metadata as `selected_threshold` only when the
    5% accepted-error target is met; otherwise the pipeline keeps its configured threshold.
    """
    if split != "val":
        raise PermissionError(
            f"Calibration for a run is only fitted on split='val', got split={split!r}."
        )
    eval_path = Path(eval_dir)
    det_path = eval_path / "detections.json"
    gt_path = Path(coco_val_json)
    if not det_path.is_file() or not gt_path.is_file():
        return None

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    predictions = json.loads(det_path.read_text(encoding="utf-8"))
    scores, labels = match_detections_to_gt_labels(gt, predictions, iou_threshold=iou_threshold)
    if scores.size == 0:
        return None

    raw_ece = compute_ece(scores, labels)
    cal = fit_calibrator(scores, labels, method=method, split=split)
    cal_scores = cal.predict(scores)
    cal_ece = compute_ece(cal_scores, labels)
    rc_before = compute_risk_coverage(scores, labels)
    rc_after = compute_risk_coverage(cal_scores, labels)
    reject = select_reject_threshold(cal_scores, labels, max_error_rate=max_error_rate, split=split)

    summary: dict[str, Any] = {
        "method": cal.method,
        "split": split,
        "num_samples": int(scores.size),
        "ece_before": raw_ece["ece"],
        "ece_after": cal_ece["ece"],
        "aurc_before": rc_before["aurc"],
        "aurc_after": rc_after["aurc"],
        "e_aurc_after": rc_after["e_aurc"],
        "reject": reject,
    }
    cal.meta.update(
        {
            "split": split,
            "num_samples": int(scores.size),
            "ece_before": raw_ece["ece"],
            "ece_after": cal_ece["ece"],
            "max_error_rate": float(max_error_rate),
            "reject_target_met": bool(reject["target_met"]),
        }
    )
    if reject["target_met"]:
        cal.meta["selected_threshold"] = float(reject["threshold"])
    cal.save(out_path)

    report = {
        **summary,
        "bins_before": raw_ece["bins"],
        "bins_after": cal_ece["bins"],
        "coverages_after": rc_after["coverages"],
        "risks_after": rc_after["risks"],
    }
    (eval_path / CALIBRATION_JSON_NAME).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return summary
