"""CPU benchmark and mask contact sheet for Phase 2026-12-10-l3-seg-demo.

Measures on CPU (no weight downloads):
1. L1 baseline latency & FPS (`level=L1`, OpenVINO INT8 YOLO26n 512).
2. Per-box and per-keyframe `classical_grabcut` latency on the boss's real webcam snapshots.
3. L3 demo latency & effective FPS (both every-frame keyframe and scheduled `every_n_frames=15`).
4. Saves a mask contact sheet PNG for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.segmenters.grabcut import GrabCutSegmenter, GrabCutSegmenterConfig
from leafbot.sinks.overlay import render_overlay


def _build_contact_sheet(
    tiles: list[tuple[str, np.ndarray]],
    *,
    tile_w: int = 384,
    tile_h: int = 288,
    cols: int = 4,
) -> np.ndarray:
    if not tiles:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    rows = math.ceil(len(tiles) / cols)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 18, dtype=np.uint8)
    for idx, (caption, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, tile_h - 24), (tile_w, tile_h), (12, 16, 24), -1)
        cv2.putText(
            resized,
            caption[:54],
            (6, tile_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (230, 240, 250),
            1,
            cv2.LINE_AA,
        )
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    return canvas


def run_benchmark(
    snaps_glob: list[Path],
    *,
    weights_xml: Path,
    calibrator_json: Path | None,
    contact_sheet_out: Path,
    repeats: int = 5,
    every_n_frames: int = 15,
) -> dict[str, Any]:
    images: list[tuple[str, np.ndarray]] = []
    for p in sorted(snaps_glob):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            images.append((p.parent.name, img))
    if not images:
        raise RuntimeError("No readable snapshot images found.")

    det_cfg: dict[str, Any] = {
        "type": "openvino",
        "weights": str(weights_xml),
        "imgsz": 512,
        "conf": 0.25,
        "iou": 0.65,
        "device": "CPU",
        "num_threads": 6,
        "performance_hint": "LATENCY",
        "precision": "int8",
    }
    conf_cfg: dict[str, Any] = {"accept_threshold": 0.55}
    if calibrator_json is not None and calibrator_json.is_file():
        conf_cfg["calibrator"] = str(calibrator_json)

    # 1. L1 baseline pipeline
    cfg_l1 = PipelineConfig.model_validate(
        {
            "level": "L1",
            "source": {"type": "image", "path": str(snaps_glob[0])},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": det_cfg,
            "postprocess": {"min_box_px": 24, "nms_iou": 0.6},
            "tracker": {"type": "bytetrack", "enabled": False},
            "confidence": conf_cfg,
            "mode": "sync",
        }
    )
    pipe_l1 = Pipeline(cfg_l1, warmup_frames=2)
    l1_ms_list: list[float] = []
    boxes_per_image: list[tuple[str, np.ndarray, list[tuple[float, float, float, float]]]] = []
    try:
        for rep in range(repeats):
            for idx, (name, img) in enumerate(images):
                frame = Frame(
                    image=img,
                    frame_id=rep * len(images) + idx,
                    timestamp=0.0,
                    session_id="bench_l1",
                    camera_id="snap",
                )
                t0 = time.perf_counter()
                res = pipe_l1.process_frame(frame)
                l1_ms_list.append((time.perf_counter() - t0) * 1000.0)
                if rep == 0:
                    acc_boxes = [d.box_xyxy for d in res.detections if d.status != "rejected"]
                    boxes_per_image.append((name, img, acc_boxes))
    finally:
        pipe_l1.close()

    # 2. Per-box and per-keyframe GrabCut latency on detected boxes
    seg = GrabCutSegmenter(
        GrabCutSegmenterConfig(iters=3, max_box_side=160, pad_frac=0.1, use_green_prior=True)
    )
    per_box_ms: list[float] = []
    per_keyframe_ms: list[float] = []
    for _rep in range(repeats):
        for _name, img, boxes in boxes_per_image:
            if not boxes:
                continue
            tk0 = time.perf_counter()
            for box in boxes:
                tb0 = time.perf_counter()
                seg.segment(img, [box])
                per_box_ms.append((time.perf_counter() - tb0) * 1000.0)
            per_keyframe_ms.append((time.perf_counter() - tk0) * 1000.0)

    # 3. Full L3 pipeline (every-frame keyframe render for contact sheet + scheduled 15-frame loop)
    cfg_l3_kf = PipelineConfig.model_validate(
        {
            "level": "L3",
            "source": {"type": "image", "path": str(snaps_glob[0])},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": det_cfg,
            "postprocess": {"min_box_px": 24, "nms_iou": 0.6},
            "tracker": {"type": "bytetrack", "enabled": False},
            "confidence": conf_cfg,
            "classifier": {"type": "passthrough_coffee"},
            "segmenter": {
                "type": "classical_grabcut",
                "iters": 3,
                "max_box_side": 160,
                "pad_frac": 0.1,
                "use_green_prior": True,
                "min_mask_quality": 0.15,
                "min_leaf_area_px": 200,
            },
            "schedule": {"every_n_frames": 1, "on_new_track": True, "max_leaves_per_frame": 5},
            "mode": "sync",
        }
    )
    pipe_l3_kf = Pipeline(cfg_l3_kf, warmup_frames=1)
    l3_kf_ms: list[float] = []
    contact_tiles: list[tuple[str, np.ndarray]] = []
    per_snap_summary: list[dict[str, Any]] = []
    try:
        for idx, (name, img) in enumerate(images):
            frame = Frame(
                image=img,
                frame_id=idx,
                timestamp=idx / 15.0,
                session_id="bench_l3_kf",
                camera_id="snap",
            )
            t0 = time.perf_counter()
            res = pipe_l3_kf.process_frame(frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            l3_kf_ms.append(dt_ms)
            ov = render_overlay(res, show_masks=True, show_labels=True)
            seg_dets = [d for d in res.detections if d.mask_result is not None]
            areas = [d.mask_result.leaf_area_px for d in seg_dets if d.mask_result]
            quals = [d.mask_result.mask_quality for d in seg_dets if d.mask_result]
            cap = (
                f"{name[:24]} | L={len(seg_dets)} q={np.mean(quals):.2f}"
                if quals
                else f"{name[:24]} | L=0"
            )
            contact_tiles.append((cap, ov))
            per_snap_summary.append(
                {
                    "snapshot": name,
                    "detections": len(res.detections),
                    "segmented": len(seg_dets),
                    "areas_px": areas,
                    "mask_qualities": quals,
                    "seg_ms": round(float(res.timings_ms.get("segmenter", 0.0)), 2),
                    "total_ms": round(dt_ms, 2),
                }
            )
    finally:
        pipe_l3_kf.close()

    # 4. Scheduled L3 demo replay (every_n_frames=15, 60-frame stream of a leaf snapshot)
    best_snap = max(
        boxes_per_image, key=lambda item: len(item[2]), default=(images[0][0], images[0][1], [])
    )
    cfg_l3_sched = PipelineConfig.model_validate(
        {
            "level": "L3",
            "source": {"type": "image", "path": str(snaps_glob[0])},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": det_cfg,
            "postprocess": {"min_box_px": 24, "nms_iou": 0.6},
            "tracker": {"type": "bytetrack", "enabled": True},
            "confidence": conf_cfg,
            "classifier": {"type": "passthrough_coffee"},
            "segmenter": {
                "type": "classical_grabcut",
                "iters": 3,
                "max_box_side": 160,
                "pad_frac": 0.1,
                "use_green_prior": True,
                "min_mask_quality": 0.15,
                "min_leaf_area_px": 200,
            },
            "schedule": {
                "every_n_frames": every_n_frames,
                "on_new_track": True,
                "max_leaves_per_frame": 5,
            },
            "mode": "sync",
        }
    )
    pipe_l3_sched = Pipeline(cfg_l3_sched, warmup_frames=1)
    sched_frames = 60
    sched_ms: list[float] = []
    seg_runs = 0
    try:
        for i in range(sched_frames):
            frame = Frame(
                image=best_snap[1],
                frame_id=i,
                timestamp=i / 30.0,
                session_id="bench_l3_sched",
                camera_id="snap",
            )
            t0 = time.perf_counter()
            res = pipe_l3_sched.process_frame(frame)
            sched_ms.append((time.perf_counter() - t0) * 1000.0)
            if "segmenter" in res.timings_ms:
                seg_runs += 1
    finally:
        pipe_l3_sched.close()

    sheet = _build_contact_sheet(contact_tiles)
    contact_sheet_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(contact_sheet_out), sheet)

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    l1_stats = _stats(l1_ms_list)
    box_stats = _stats(per_box_ms)
    kf_stats = _stats(per_keyframe_ms)
    l3_kf_stats = _stats(l3_kf_ms)
    l3_sched_stats = _stats(sched_ms)

    return {
        "snapshots_count": len(images),
        "snapshots_with_boxes": sum(1 for _, _, b in boxes_per_image if b),
        "total_detected_boxes_per_pass": sum(len(b) for _, _, b in boxes_per_image),
        "detector_weights": str(weights_xml),
        "l1_baseline": {
            **l1_stats,
            "fps": round(1000.0 / max(1e-6, l1_stats["mean_ms"]), 2),
        },
        "grabcut_per_box": box_stats,
        "grabcut_per_keyframe": kf_stats,
        "l3_every_frame": {
            **l3_kf_stats,
            "fps": round(1000.0 / max(1e-6, l3_kf_stats["mean_ms"]), 2),
        },
        "l3_scheduled_every_15": {
            **l3_sched_stats,
            "fps": round(1000.0 / max(1e-6, l3_sched_stats["mean_ms"]), 2),
            "tracked_snapshot": best_snap[0],
            "boxes_in_tracked_snapshot": len(best_snap[2]),
            "segmenter_invocations_in_60_frames": seg_runs,
        },
        "contact_sheet": str(contact_sheet_out),
        "per_snapshot": per_snap_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark L3 GrabCut segmentation demo on CPU.")
    parser.add_argument("--snaps-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--calibrator", default=None, type=Path)
    parser.add_argument("--out-sheet", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    snaps = sorted(args.snaps_dir.glob("*/raw.png"))
    summary = run_benchmark(
        snaps,
        weights_xml=args.weights,
        calibrator_json=args.calibrator,
        contact_sheet_out=args.out_sheet,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
