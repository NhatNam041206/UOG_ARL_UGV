#!/usr/bin/env python
"""Summarise Web Lab held-frame snapshot sidecars (`<snapshots_dir>/*/meta.json`).

Splits saved snapshots by mark (`no-leaf`, `leaf-missed`, `leaf`), prints `score_cal`
distributions (min, p10, median, p90, max) of marked no-leaf boxes versus leaf boxes,
and reports a proposed operating threshold only when at least 20 marked frames exist per
class (otherwise reports `not measured` without inventing numbers).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

MIN_FRAMES_PER_CLASS = 20


def classify_snapshot_mark(meta: dict[str, Any]) -> str:
    """Return `'no-leaf'`, `'leaf-missed'`, or `'leaf'` from a Lab snapshot `meta.json`."""
    tags = {str(t).strip().lower() for t in (meta.get("tags") or [])}
    if meta.get("exported_negative") or "no-leaf" in tags or "negative" in tags:
        return "no-leaf"
    if bool(meta.get("leaf_missed")) or "leaf-missed" in tags:
        return "leaf-missed"
    return "leaf"


def _extract_scores(meta: dict[str, Any]) -> list[float]:
    scores: list[float] = []
    for det in meta.get("detections") or []:
        if not isinstance(det, dict):
            continue
        raw = det.get("score_cal")
        if raw is None:
            raw = det.get("conf")
        if raw is None:
            raw = det.get("score_raw")
        if raw is not None:
            scores.append(float(raw))
    return scores


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
    }


def _propose_operating_point(
    leaf_scores: list[float],
    no_leaf_scores: list[float],
    *,
    leaf_frames: int,
    no_leaf_frames: int,
    min_frames: int = MIN_FRAMES_PER_CLASS,
) -> dict[str, Any]:
    if leaf_frames < min_frames or no_leaf_frames < min_frames:
        return {
            "status": "not measured",
            "reason": (
                f"need >= {min_frames} marked frames per class "
                f"(have leaf={leaf_frames}, no-leaf={no_leaf_frames})"
            ),
        }
    if not leaf_scores or not no_leaf_scores:
        return {
            "status": "not measured",
            "reason": "no box scores present in one of the marked classes",
        }
    pos = np.asarray(leaf_scores, dtype=np.float64)
    neg = np.asarray(no_leaf_scores, dtype=np.float64)
    uniq = np.unique(np.round(np.concatenate([pos, neg]), 4))
    cands = 0.5 * (uniq[:-1] + uniq[1:]) if uniq.size > 1 else uniq
    best_thr = float(cands[0])
    best_key = (-1.0, -1.0)
    for thr in cands:
        recall = float((pos >= thr).mean())
        specificity = float((neg < thr).mean())
        bal_acc = 0.5 * (recall + specificity)
        key = (round(bal_acc, 6), round(recall, 6))
        if key > best_key:
            best_key = key
            best_thr = float(thr)
    return {
        "status": "proposed",
        "accept_threshold": round(best_thr, 4),
        "enter_score": round(best_thr, 4),
        "stay_score": round(max(0.0, best_thr - 0.10), 4),
        "leaf_box_recall": round(float((pos >= best_thr).mean()), 4),
        "no_leaf_box_reject_rate": round(float((neg < best_thr).mean()), 4),
        "frames_used": {"leaf": leaf_frames, "no-leaf": no_leaf_frames},
    }


def summarize_snapshots_dir(
    snapshots_dir: Path,
    *,
    min_frames: int = MIN_FRAMES_PER_CLASS,
) -> dict[str, Any]:
    """Read all `*/meta.json` snapshot sidecars under `snapshots_dir` and return a summary dict."""
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(f"Snapshots directory not found: {snapshots_dir}")

    frame_counts = {"no-leaf": 0, "leaf-missed": 0, "leaf": 0}
    scores_by_mark: dict[str, list[float]] = {"no-leaf": [], "leaf-missed": [], "leaf": []}

    for meta_path in sorted(snapshots_dir.glob("*/meta.json")):
        if meta_path.parent.name.startswith("."):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mark = classify_snapshot_mark(meta)
        frame_counts[mark] += 1
        scores_by_mark[mark].extend(_extract_scores(meta))

    return {
        "snapshots_dir": str(snapshots_dir),
        "frame_counts": frame_counts,
        "score_cal_distribution": {k: _quantiles(v) for k, v in scores_by_mark.items()},
        "operating_point": _propose_operating_point(
            scores_by_mark["leaf"],
            scores_by_mark["no-leaf"],
            leaf_frames=frame_counts["leaf"],
            no_leaf_frames=frame_counts["no-leaf"],
            min_frames=min_frames,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    default_root = Path(os.environ.get("ARTIFACT_ROOT", "artifacts")) / "lab" / "snapshots"
    parser = argparse.ArgumentParser(
        description="Summarise Web Lab held-frame snapshot sidecars (meta.json)."
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=default_root,
        help="Path to Lab snapshots directory (default: $ARTIFACT_ROOT/lab/snapshots).",
    )
    parser.add_argument("--min-frames", type=int, default=MIN_FRAMES_PER_CLASS)
    args = parser.parse_args(argv)
    try:
        summary = summarize_snapshots_dir(args.snapshots_dir, min_frames=args.min_frames)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
