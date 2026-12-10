"""CPU benchmark, mask agreement, and contact sheet for L3 leaf segmenters.

Measures on CPU (no weight downloads):
1. L1 baseline latency & FPS (`level=L1`, OpenVINO INT8 YOLO26n 512).
2. Segmenter microbenchmark on detected boxes:
   - `per_keyframe_encode_ms` (SAM image encoder; 0.0 for GrabCut)
   - `per_box_decode_ms` (SAM prompt decoder per box; GrabCut per-box time)
   - `per_keyframe_total_ms` & `per_box_total_ms`
3. L3 every-frame (`every_n_frames=1`) latency, effective FPS, mask area/quality, and contact sheet.
4. L3 scheduled (`every_n_frames=15`, `on_new_track=True`) latency and effective FPS on a 60-frame
   tracked stream.
5. Optional mask IoU agreement against reference masks (SAM vs GrabCut; no pixel ground truth).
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
from leafbot.segmenters.sam_box import SamBoxSegmenter, SamBoxSegmenterConfig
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
            0.42,
            (230, 240, 250),
            1,
            cv2.LINE_AA,
        )
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    return canvas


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


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        b = cv2.resize(
            b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return round(inter / max(1, union), 4)


def compute_mask_agreement(
    masks_by_key: dict[str, np.ndarray],
    reference_npz: Path,
) -> dict[str, Any]:
    """Compute per-leaf IoU agreement between current segmenter masks and a saved NPZ reference."""
    ref_data = np.load(str(reference_npz))
    per_leaf: list[dict[str, Any]] = []
    ious: list[float] = []
    for key in sorted(masks_by_key.keys()):
        if key not in ref_data:
            continue
        cur_m = masks_by_key[key].astype(bool)
        ref_m = ref_data[key].astype(bool)
        iou = _mask_iou(cur_m, ref_m)
        ious.append(iou)
        snap_name, _, box_s = key.rpartition("__")
        per_leaf.append(
            {
                "snapshot": snap_name or key,
                "box_idx": int(box_s) if box_s.isdigit() else 0,
                "iou_vs_reference": iou,
                "area_px": int(cur_m.sum()),
                "reference_area_px": int(ref_m.sum()),
            }
        )
    arr = np.asarray(ious, dtype=np.float64) if ious else np.asarray([], dtype=np.float64)
    return {
        "reference_npz": str(reference_npz),
        "no_ground_truth": True,
        "note": (
            "Mask agreement (IoU) against reference segmenter masks only; "
            "no pixel ground-truth masks exist for these webcam snapshots."
        ),
        "pairs_compared": len(ious),
        "mean_iou": round(float(arr.mean()), 4) if arr.size else 0.0,
        "median_iou": round(float(np.median(arr)), 4) if arr.size else 0.0,
        "min_iou": round(float(arr.min()), 4) if arr.size else 0.0,
        "max_iou": round(float(arr.max()), 4) if arr.size else 0.0,
        "per_leaf": per_leaf,
    }


def _make_segmenter_cfg(
    segmenter: str,
    sam_weights: Path | None,
) -> dict[str, Any]:
    if segmenter == "classical_grabcut":
        return {
            "type": "classical_grabcut",
            "iters": 3,
            "max_box_side": 160,
            "pad_frac": 0.1,
            "use_green_prior": True,
            "min_mask_quality": 0.15,
            "min_leaf_area_px": 200,
        }
    if segmenter == "sam_box":
        if sam_weights is None:
            raise ValueError("--sam-weights is required when --segmenter sam_box.")
        return {
            "type": "sam_box",
            "weights": str(sam_weights),
            "device": "cpu",
            "min_mask_quality": 0.5,
            "min_leaf_area_px": 200,
        }
    raise ValueError(f"Unsupported segmenter: {segmenter}")


def run_benchmark(
    snaps_glob: list[Path],
    *,
    weights_xml: Path,
    calibrator_json: Path | None,
    contact_sheet_out: Path,
    segmenter: str = "classical_grabcut",
    sam_weights: Path | None = None,
    repeats: int | None = None,
    every_n_frames: int = 15,
    sched_frames: int = 60,
    save_masks_npz: Path | None = None,
    reference_masks_npz: Path | None = None,
) -> dict[str, Any]:
    images: list[tuple[str, np.ndarray]] = []
    for p in sorted(snaps_glob):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            images.append((p.parent.name, img))
    if not images:
        raise RuntimeError("No readable snapshot images found.")

    eff_repeats = repeats if repeats is not None else (5 if segmenter == "classical_grabcut" else 2)
    seg_cfg = _make_segmenter_cfg(segmenter, sam_weights)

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
        l1_reps = 5
        for rep in range(l1_reps):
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

    # 2. Direct segmenter microbenchmark (per-keyframe encode vs per-box decode)
    per_keyframe_encode_ms: list[float] = []
    per_box_decode_ms: list[float] = []
    per_box_total_ms: list[float] = []
    per_keyframe_total_ms: list[float] = []

    if segmenter == "classical_grabcut":
        seg_obj: Any = GrabCutSegmenter(
            GrabCutSegmenterConfig(iters=3, max_box_side=160, pad_frac=0.1, use_green_prior=True)
        )
        for _rep in range(eff_repeats):
            for _name, img, boxes in boxes_per_image:
                if not boxes:
                    continue
                tk0 = time.perf_counter()
                for box in boxes:
                    tb0 = time.perf_counter()
                    seg_obj.segment(img, [box])
                    dt_box = (time.perf_counter() - tb0) * 1000.0
                    per_box_decode_ms.append(dt_box)
                    per_box_total_ms.append(dt_box)
                per_keyframe_encode_ms.append(0.0)
                per_keyframe_total_ms.append((time.perf_counter() - tk0) * 1000.0)
    else:
        seg_obj = SamBoxSegmenter(
            SamBoxSegmenterConfig(weights=str(sam_weights), device="cpu", min_mask_quality=0.5)
        )
        seg_obj.load({})
        # Warmup once so Ultralytics constructs its predictor and installs encode/decode hooks.
        seg_obj.warmup(1)
        for _rep in range(eff_repeats):
            for _name, img, boxes in boxes_per_image:
                if not boxes:
                    continue
                tk0 = time.perf_counter()
                seg_obj.segment(img, boxes)
                dt_kf = (time.perf_counter() - tk0) * 1000.0
                per_keyframe_total_ms.append(dt_kf)
                enc_ms = float(seg_obj.last_encode_ms or 0.0)
                dec_ms = float(seg_obj.last_decode_ms or 0.0)
                per_keyframe_encode_ms.append(enc_ms)
                per_box_decode_ms.append(dec_ms / max(1, len(boxes)))
                per_box_total_ms.append(dt_kf / max(1, len(boxes)))

    # 3. Full L3 pipeline every-frame (keyframe render for contact sheet + mask capture)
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
            "segmenter": seg_cfg,
            "schedule": {"every_n_frames": 1, "on_new_track": True, "max_leaves_per_frame": 5},
            "mode": "sync",
        }
    )
    pipe_l3_kf = Pipeline(cfg_l3_kf, warmup_frames=1)
    l3_kf_ms: list[float] = []
    contact_tiles: list[tuple[str, np.ndarray]] = []
    per_snap_summary: list[dict[str, Any]] = []
    saved_masks: dict[str, np.ndarray] = {}
    all_areas: list[int] = []
    all_quals: list[float] = []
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
            all_areas.extend(areas)
            all_quals.extend(quals)
            for b_idx, det in enumerate(seg_dets):
                if det.mask is not None:
                    saved_masks[f"{name}__{b_idx}"] = det.mask.astype(np.uint8)
            cap = (
                f"{name[:22]} | L={len(seg_dets)} q={np.mean(quals):.2f} A={int(np.mean(areas))}"
                if quals
                else f"{name[:22]} | L=0"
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

    if save_masks_npz is not None:
        save_masks_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(save_masks_npz), **saved_masks)

    agreement = (
        compute_mask_agreement(saved_masks, reference_masks_npz)
        if (reference_masks_npz is not None and reference_masks_npz.is_file())
        else None
    )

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
            "segmenter": seg_cfg,
            "schedule": {
                "every_n_frames": every_n_frames,
                "on_new_track": True,
                "max_leaves_per_frame": 5,
            },
            "mode": "sync",
        }
    )
    pipe_l3_sched = Pipeline(cfg_l3_sched, warmup_frames=1)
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

    l1_stats = _stats(l1_ms_list)
    enc_stats = _stats(per_keyframe_encode_ms)
    dec_stats = _stats(per_box_decode_ms)
    box_stats = _stats(per_box_total_ms)
    kf_stats = _stats(per_keyframe_total_ms)
    l3_kf_stats = _stats(l3_kf_ms)
    l3_sched_stats = _stats(sched_ms)

    mask_stats = {
        "count": len(all_areas),
        "mean_area_px": round(float(np.mean(all_areas)), 1) if all_areas else 0.0,
        "min_area_px": int(min(all_areas)) if all_areas else 0,
        "max_area_px": int(max(all_areas)) if all_areas else 0,
        "mean_quality": round(float(np.mean(all_quals)), 4) if all_quals else 0.0,
        "min_quality": round(float(min(all_quals)), 4) if all_quals else 0.0,
        "max_quality": round(float(max(all_quals)), 4) if all_quals else 0.0,
    }

    summary: dict[str, Any] = {
        "segmenter": segmenter,
        "sam_weights": str(sam_weights) if sam_weights is not None else None,
        "repeats": eff_repeats,
        "snapshots_count": len(images),
        "snapshots_with_boxes": sum(1 for _, _, b in boxes_per_image if b),
        "total_detected_boxes_per_pass": sum(len(b) for _, _, b in boxes_per_image),
        "detector_weights": str(weights_xml),
        "l1_baseline": {
            **l1_stats,
            "fps": round(1000.0 / max(1e-6, l1_stats["mean_ms"]), 2),
        },
        "per_keyframe_encode_ms": enc_stats,
        "per_box_decode_ms": dec_stats,
        "per_box_total_ms": box_stats,
        "per_keyframe_total_ms": kf_stats,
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
        "mask_stats": mask_stats,
        "contact_sheet": str(contact_sheet_out),
        "per_snapshot": per_snap_summary,
    }
    if segmenter == "classical_grabcut":
        summary["grabcut_per_box"] = box_stats
        summary["grabcut_per_keyframe"] = kf_stats
    if agreement is not None:
        summary["agreement_vs_grabcut"] = agreement
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark L3 leaf segmenters on CPU.")
    parser.add_argument("--snaps-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--calibrator", default=None, type=Path)
    parser.add_argument(
        "--segmenter",
        choices=("classical_grabcut", "sam_box"),
        default="classical_grabcut",
    )
    parser.add_argument("--sam-weights", default=None, type=Path)
    parser.add_argument("--repeats", default=None, type=int)
    parser.add_argument("--every-n-frames", default=15, type=int)
    parser.add_argument("--sched-frames", default=60, type=int)
    parser.add_argument("--save-masks-npz", default=None, type=Path)
    parser.add_argument("--reference-masks-npz", default=None, type=Path)
    parser.add_argument("--out-sheet", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    snaps = sorted(args.snaps_dir.glob("*/raw.png"))
    summary = run_benchmark(
        snaps,
        weights_xml=args.weights,
        calibrator_json=args.calibrator,
        contact_sheet_out=args.out_sheet,
        segmenter=args.segmenter,
        sam_weights=args.sam_weights,
        repeats=args.repeats,
        every_n_frames=args.every_n_frames,
        sched_frames=args.sched_frames,
        save_masks_npz=args.save_masks_npz,
        reference_masks_npz=args.reference_masks_npz,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
