"""CPU benchmark & L4 contact sheet for trained v2 L2-L4 ONNX models on boss webcam snapshots.

Measures on CPU (YOLO26n 512 OpenVINO INT8 + I2 MobileNetV4 + I3 U-Net R18 + I4 ConvNeXt-Atto):
1. Per-stage latency: L1 detector, L2 `onnx_species`, L3 `onnx_unet_box`, L4 `onnx_disease`.
2. L1 baseline FPS, L2 scheduled FPS, L3 scheduled FPS, L4 scheduled FPS (every 15f + new track).
3. L4 every-frame FPS (`every_n_frames=1`) across all snapshots + contact sheet PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.sinks.overlay import render_overlay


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
            caption[:58],
            (6, tile_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (230, 240, 250),
            1,
            cv2.LINE_AA,
        )
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    return canvas


def _build_cfg(
    level: str,
    *,
    sample_path: Path,
    det_cfg: dict[str, Any],
    conf_cfg: dict[str, Any],
    v2_dir: Path,
    every_n_frames: int,
    tracker_enabled: bool,
) -> PipelineConfig:
    raw: dict[str, Any] = {
        "level": level,
        "source": {"type": "image", "path": str(sample_path)},
        "preprocess": {"method": "none"},
        "roi": {"type": "full"},
        "detector": det_cfg,
        "postprocess": {"min_box_px": 24, "nms_iou": 0.6},
        "tracker": {"type": "bytetrack", "enabled": tracker_enabled},
        "confidence": conf_cfg,
        "schedule": {
            "every_n_frames": every_n_frames,
            "on_new_track": True,
            "max_leaves_per_frame": 5,
            "cache_ttl_frames": 45,
        },
        "mode": "sync",
    }
    if level in {"L2", "L3", "L4"}:
        raw["classifier"] = {
            "type": "onnx_species",
            "weights": str(v2_dir / "i2" / "model.onnx"),
            "imgsz": 224,
            "threshold": 0.818,
            "uncertain_low": 0.5,
            "num_threads": 4,
        }
    if level in {"L3", "L4"}:
        raw["segmenter"] = {
            "type": "onnx_unet_box",
            "weights": str(v2_dir / "i3" / "model.onnx"),
            "imgsz": 256,
            "pad_frac": 0.15,
            "threshold": 0.5,
            "min_mask_quality": 0.5,
            "min_leaf_area_px": 200,
            "num_threads": 4,
        }
    if level == "L4":
        raw["health"] = {
            "type": "onnx_disease",
            "weights": str(v2_dir / "i4" / "model.onnx"),
            "imgsz": 256,
            "num_threads": 4,
        }
    return PipelineConfig.model_validate(raw)


def run_benchmark(
    snaps: list[Path],
    *,
    weights_xml: Path,
    calibrator_json: Path | None,
    v2_models_dir: Path,
    out_sheet: Path,
    every_n_frames: int = 15,
    sched_frames: int = 60,
    repeats: int = 3,
) -> dict[str, Any]:
    images: list[tuple[str, np.ndarray]] = []
    for p in sorted(snaps):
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

    # 1. L4 every-frame pass (repeats) for per-stage timings, L4 every-frame FPS, and contact sheet
    cfg_l4_kf = _build_cfg(
        "L4",
        sample_path=snaps[0],
        det_cfg=det_cfg,
        conf_cfg=conf_cfg,
        v2_dir=v2_models_dir,
        every_n_frames=1,
        tracker_enabled=False,
    )
    pipe_l4 = Pipeline(cfg_l4_kf, warmup_frames=2)
    stage_ms: dict[str, list[float]] = {
        "detector": [],
        "classifier": [],
        "segmenter": [],
        "health": [],
        "total": [],
    }
    contact_tiles: list[tuple[str, np.ndarray]] = []
    per_snap: list[dict[str, Any]] = []
    tracked_candidate: tuple[str, np.ndarray] = images[0]
    found_coffee = False
    try:
        for rep in range(repeats):
            for idx, (name, img) in enumerate(images):
                frame = Frame(
                    image=img,
                    frame_id=rep * len(images) + idx,
                    timestamp=idx / 15.0,
                    session_id="bench_l4_kf",
                    camera_id="snap",
                )
                t0 = time.perf_counter()
                res = pipe_l4.process_frame(frame)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                stage_ms["total"].append(dt_ms)
                for key in ("detector", "classifier", "segmenter", "health"):
                    if key in res.timings_ms:
                        stage_ms[key].append(float(res.timings_ms[key]))

                if rep == 0:
                    ov = render_overlay(res, show_masks=True, show_labels=True)
                    leaves_info: list[dict[str, Any]] = []
                    for d in res.detections:
                        if (
                            d.species is not None
                            and d.species.species == "coffee"
                            and not found_coffee
                        ):
                            tracked_candidate = (name, img)
                            found_coffee = True
                        leaves_info.append(
                            {
                                "det_conf": round(float(d.score_cal or d.score_raw), 4),
                                "species": d.species.species if d.species else None,
                                "p_coffee": (
                                    round(float(d.species.species_conf), 4)
                                    if (d.species and d.species.species_conf is not None)
                                    else None
                                ),
                                "mask_area_px": (
                                    d.mask_result.leaf_area_px if d.mask_result else None
                                ),
                                "mask_quality": (
                                    d.mask_result.mask_quality if d.mask_result else None
                                ),
                                "diseases": (list(d.health.disease.diseases) if d.health else None),
                                "disease_scores": (
                                    {
                                        k: round(float(v), 4)
                                        for k, v in d.health.disease.scores.items()
                                    }
                                    if d.health
                                    else None
                                ),
                                "severity_grade": (
                                    d.health.severity.severity_grade if d.health else None
                                ),
                                "severity_reason": (d.health.severity.reason if d.health else None),
                            }
                        )
                    if leaves_info:
                        l0 = leaves_info[0]
                        sp_txt = (
                            f"{l0['species']}:{l0['p_coffee']:.2f}"
                            if l0["p_coffee"] is not None
                            else "none"
                        )
                        dis_txt = (
                            "+".join(l0["diseases"][:2])
                            if l0["diseases"]
                            else ("skip" if l0["species"] != "coffee" else "unc")
                        )
                        cap = f"{name[:19]} | {sp_txt} {dis_txt}"
                    else:
                        cap = f"{name[:19]} | L=0"
                    contact_tiles.append((cap, ov))
                    per_snap.append(
                        {
                            "snapshot": name,
                            "detections": len(res.detections),
                            "timings_ms": {
                                k: round(float(v), 2) for k, v in res.timings_ms.items()
                            },
                            "leaves": leaves_info,
                        }
                    )
    finally:
        pipe_l4.close()

    # 2. Scheduled 60-frame stream benchmarks for L1, L2, L3, L4 on the tracked coffee snapshot
    level_sched: dict[str, dict[str, Any]] = {}
    for lvl in ("L1", "L2", "L3", "L4"):
        cfg_s = _build_cfg(
            lvl,
            sample_path=snaps[0],
            det_cfg=det_cfg,
            conf_cfg=conf_cfg,
            v2_dir=v2_models_dir,
            every_n_frames=every_n_frames,
            tracker_enabled=True,
        )
        pipe_s = Pipeline(cfg_s, warmup_frames=2)
        ms_list: list[float] = []
        cls_runs = 0
        seg_runs = 0
        hlt_runs = 0
        try:
            for i in range(sched_frames):
                frame = Frame(
                    image=tracked_candidate[1],
                    frame_id=i,
                    timestamp=i / 30.0,
                    session_id=f"bench_{lvl.lower()}_sched",
                    camera_id="snap",
                )
                t0 = time.perf_counter()
                res = pipe_s.process_frame(frame)
                ms_list.append((time.perf_counter() - t0) * 1000.0)
                if "classifier" in res.timings_ms:
                    cls_runs += 1
                if "segmenter" in res.timings_ms:
                    seg_runs += 1
                if "health" in res.timings_ms:
                    hlt_runs += 1
        finally:
            pipe_s.close()
        st = _stats(ms_list)
        level_sched[lvl] = {
            **st,
            "fps": round(1000.0 / max(1e-6, st["mean_ms"]), 2),
            "tracked_snapshot": tracked_candidate[0],
            "classifier_calls": cls_runs,
            "segmenter_calls": seg_runs,
            "health_calls": hlt_runs,
        }

    sheet = _build_contact_sheet(contact_tiles)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_sheet), sheet)

    l4_tot_stats = _stats(stage_ms["total"])
    return {
        "snapshots_count": len(images),
        "repeats": repeats,
        "every_n_frames": every_n_frames,
        "sched_frames": sched_frames,
        "detector_weights": str(weights_xml),
        "v2_models_dir": str(v2_models_dir),
        "per_stage_ms_l4_every_frame": {k: _stats(v) for k, v in stage_ms.items()},
        "l4_every_frame": {
            **l4_tot_stats,
            "fps": round(1000.0 / max(1e-6, l4_tot_stats["mean_ms"]), 2),
        },
        "scheduled_fps_by_level": level_sched,
        "contact_sheet": str(out_sheet),
        "per_snapshot": per_snap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trained v2 L2-L4 models on CPU.")
    parser.add_argument("--snaps-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--calibrator", default=None, type=Path)
    parser.add_argument(
        "--v2-models-dir",
        type=Path,
        default=Path(os.environ.get("LEAFBOT_V2_MODELS_DIR") or "../weights_ext/v2_models"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--every-n-frames", type=int, default=15)
    parser.add_argument("--sched-frames", type=int, default=60)
    parser.add_argument("--out-sheet", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    snaps = sorted(args.snaps_dir.glob("*/raw.png"))
    summary = run_benchmark(
        snaps,
        weights_xml=args.weights,
        calibrator_json=args.calibrator,
        v2_models_dir=args.v2_models_dir,
        out_sheet=args.out_sheet,
        every_n_frames=args.every_n_frames,
        sched_frames=args.sched_frames,
        repeats=args.repeats,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
