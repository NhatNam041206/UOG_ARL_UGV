"""Video tracking stability evaluation: ID switches / 100 frames, flicker, and jitter (P6.2)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import SOURCES, register_builtin_plugins
from leafbot.core.types import Detection
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.tracking.iou_tracker import greedy_iou_match


def _extract_track_item(
    item: Detection | dict[str, Any],
) -> tuple[int, tuple[float, float, float, float], float] | None:
    if isinstance(item, Detection):
        if item.track_id is None:
            return None
        score = item.score_cal if item.score_cal is not None else item.score_raw
        return int(item.track_id), item.box_xyxy, float(score)
    tid = item.get("track_id")
    if tid is None:
        return None
    box_raw = item["box_xyxy"]
    box = (float(box_raw[0]), float(box_raw[1]), float(box_raw[2]), float(box_raw[3]))
    score = float(item.get("score_cal", item.get("score_raw", item.get("score", 0.0))))
    return int(tid), box, score


def compute_tracking_metrics(
    frame_detections: Sequence[Sequence[Detection | dict[str, Any]]],
    *,
    gt_tracks: Sequence[Sequence[dict[str, Any]]] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute temporal stability metrics on a sequence of per-frame tracked detections.

    Metrics:
    - `id_switches` and `id_switches_per_100_frames`:
      - With `gt_tracks` (`[{"gt_id": int, "box_xyxy": (x1,y1,x2,y2)}]`): MOTA-style switches
        where the same `gt_id` changes matched `track_id` between consecutive matched frames.
      - Without `gt_tracks`: spatial-continuity switches where a frame-`t` box overlaps a
        frame-`(t-1)` box (`IoU >= iou_threshold`) and changes `track_id` without the old ID
        continuing elsewhere in frame `t`.
    - `flicker_rate`: across every track's active span `[first_frame, last_frame]`, fraction of
      consecutive frame transitions where presence toggles (`present <-> absent`).
    - `confidence_jitter`: mean absolute frame-to-frame confidence difference `|c_t - c_{t-1}|`
      across consecutive appearances of each track.
    """
    num_frames = len(frame_detections)
    if num_frames == 0:
        return {
            "num_frames": 0,
            "num_tracks": 0,
            "mean_track_length": 0.0,
            "id_switches": 0,
            "id_switches_per_100_frames": 0.0,
            "flicker_toggles": 0,
            "flicker_transitions": 0,
            "flicker_rate": 0.0,
            "confidence_jitter": 0.0,
            "gt_mode": gt_tracks is not None,
        }

    parsed_frames: list[list[tuple[int, tuple[float, float, float, float], float]]] = []
    track_frames: dict[int, list[tuple[int, float]]] = defaultdict(list)

    for f_idx, dets in enumerate(frame_detections):
        frame_items: list[tuple[int, tuple[float, float, float, float], float]] = []
        seen_tids: set[int] = set()
        for raw in dets:
            parsed = _extract_track_item(raw)
            if parsed is None:
                continue
            tid, box, score = parsed
            frame_items.append((tid, box, score))
            if tid not in seen_tids:
                track_frames[tid].append((f_idx, score))
                seen_tids.add(tid)
        parsed_frames.append(frame_items)

    # 1. ID switches
    id_switches = 0
    if gt_tracks is not None:
        last_tid_for_gt: dict[int, int] = {}
        for f_idx in range(min(num_frames, len(gt_tracks))):
            gt_items = gt_tracks[f_idx]
            pred_items = parsed_frames[f_idx]
            gt_boxes = [
                (
                    float(g["box_xyxy"][0]),
                    float(g["box_xyxy"][1]),
                    float(g["box_xyxy"][2]),
                    float(g["box_xyxy"][3]),
                )
                for g in gt_items
            ]
            pred_boxes = [p[1] for p in pred_items]
            matches, _, _ = greedy_iou_match(gt_boxes, pred_boxes, min_iou=iou_threshold)
            for g_idx, p_idx in matches:
                gt_id = int(gt_items[g_idx]["gt_id"])
                pred_tid = pred_items[p_idx][0]
                prev_tid = last_tid_for_gt.get(gt_id)
                if prev_tid is not None and prev_tid != pred_tid:
                    id_switches += 1
                last_tid_for_gt[gt_id] = pred_tid
    else:
        for f_idx in range(1, num_frames):
            prev_items = parsed_frames[f_idx - 1]
            curr_items = parsed_frames[f_idx]
            if not prev_items or not curr_items:
                continue
            curr_tids = {item[0] for item in curr_items}
            matches, _, _ = greedy_iou_match(
                [p[1] for p in prev_items],
                [c[1] for c in curr_items],
                min_iou=iou_threshold,
            )
            for p_idx, c_idx in matches:
                prev_tid = prev_items[p_idx][0]
                curr_tid = curr_items[c_idx][0]
                if curr_tid != prev_tid and prev_tid not in curr_tids:
                    id_switches += 1

    # 2. Detection flicker rate and confidence jitter
    flicker_toggles = 0
    flicker_transitions = 0
    jitter_deltas: list[float] = []
    track_lengths: list[int] = []

    for _, entries in sorted(track_frames.items()):
        track_lengths.append(len(entries))
        present_set = {f_idx for f_idx, _ in entries}
        first_f = entries[0][0]
        last_f = entries[-1][0]
        if last_f > first_f:
            flicker_transitions += last_f - first_f
            for t in range(first_f, last_f):
                if (t in present_set) != ((t + 1) in present_set):
                    flicker_toggles += 1

        for idx in range(1, len(entries)):
            f_prev, c_prev = entries[idx - 1]
            f_curr, c_curr = entries[idx]
            if f_curr == f_prev + 1:
                jitter_deltas.append(abs(c_curr - c_prev))

    flicker_rate = (flicker_toggles / flicker_transitions) if flicker_transitions > 0 else 0.0
    confidence_jitter = float(np.mean(jitter_deltas)) if jitter_deltas else 0.0
    mean_track_len = float(np.mean(track_lengths)) if track_lengths else 0.0
    id_switches_per_100 = (float(id_switches) / float(num_frames)) * 100.0

    return {
        "num_frames": num_frames,
        "num_tracks": len(track_frames),
        "mean_track_length": round(mean_track_len, 4),
        "id_switches": id_switches,
        "id_switches_per_100_frames": round(id_switches_per_100, 4),
        "flicker_toggles": flicker_toggles,
        "flicker_transitions": flicker_transitions,
        "flicker_rate": round(flicker_rate, 6),
        "confidence_jitter": round(confidence_jitter, 6),
        "gt_mode": gt_tracks is not None,
    }


def evaluate_video_stability(
    cfg: PipelineConfig,
    clip_path: str | Path,
    *,
    source_type: Literal["video", "replay"] = "video",
    max_frames: int | None = None,
    out_dir: str | Path | None = None,
    dataset_version: str = "synthetic",
) -> dict[str, Any]:
    """Run the unified `Pipeline` on a recorded clip or video and report tracking stability."""
    register_builtin_plugins()
    eval_cfg = cfg.model_copy(deep=True)
    # Resolve the source config through its registry entry, not the current source's class.
    eval_cfg.source = SOURCES.validate_config(  # type: ignore[assignment]
        source_type, {"type": source_type, "path": str(clip_path)}
    )
    eval_cfg.sinks = []
    eval_cfg.mode = "sync"
    eval_cfg = PipelineConfig.model_validate(eval_cfg.model_dump())

    pipeline = Pipeline(eval_cfg)
    results = pipeline.run(max_frames=max_frames)
    frame_dets = [res.detections for res in results]
    metrics = compute_tracking_metrics(frame_dets)
    metrics["backend"] = pipeline.detector.name
    metrics["tracker"] = eval_cfg.tracker.type
    metrics["clip_path"] = str(clip_path)

    if out_dir is not None:
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        det_info = pipeline.detector.info()
        record = build_run_record(
            eval_cfg,
            weights_hash=str(det_info.get("weights_hash") or "none"),
            dataset_version=dataset_version,
            run_kind="video_eval",
            extra={"clip_path": str(clip_path), "tracker": eval_cfg.tracker.type},
        )
        write_run_record(run_dir, record)
        (run_dir / "video_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )

    return metrics
