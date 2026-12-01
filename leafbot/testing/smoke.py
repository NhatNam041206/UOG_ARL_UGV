"""End-to-end smoke test runner (`leafbot smoke --level cpu|colab`).

Grows with each phase. In P1, verifies synthetic data generation (COCO + YOLO + 5 s video),
the unified Pipeline across image, folder, and video sources (sync and realtime modes) with
the dummy detector, JSONL + overlay MP4 sinks, and recorder -> replay round-trip.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.eval.compare import compare_runs
from leafbot.sources.recorder import record_source
from leafbot.sources.replay import ReplaySource, ReplaySourceConfig
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import generate_synthetic_dataset

REQUIRED_TIMING_STAGES: tuple[str, ...] = (
    "source",
    "preprocess",
    "roi",
    "detector",
    "postprocess",
    "tracker",
    "confidence",
    "crops",
    "sinks",
    "total",
)


@dataclass(frozen=True)
class SmokeStepResult:
    """Outcome of a single smoke-test check."""

    name: str
    passed: bool
    detail: str


def _assert_timings(timings_ms: dict[str, float]) -> None:
    missing = [stage for stage in REQUIRED_TIMING_STAGES if stage not in timings_ms]
    if missing:
        raise AssertionError(f"Missing stage timings: {missing}")


def run_smoke(level: Literal["cpu", "colab"] = "cpu") -> list[SmokeStepResult]:
    """Run the end-to-end synthetic smoke test for the requested level."""
    if level == "colab":
        raise RuntimeError(
            "Colab smoke level requires a Google Colab GPU runtime and Drive mount "
            "(training/resume checks are added in phase P4)."
        )

    steps: list[SmokeStepResult] = []
    with tempfile.TemporaryDirectory(prefix="leafbot_smoke_") as tmp:
        tmp_root = Path(tmp)

        # 1. Generate synthetic dataset + 5 s video
        synth = generate_synthetic_dataset(tmp_root / "synth", seed=42)
        assert synth.coco_train.is_file() and synth.coco_val.is_file()
        assert synth.yolo_yaml.is_file() and synth.video_path.is_file()
        steps.append(
            SmokeStepResult(
                name="synth_dataset",
                passed=True,
                detail=(
                    f"train={len(synth.train_images)}, val={len(synth.val_images)}, "
                    f"neg={len(synth.negative_images)}, video={synth.video_path.name}"
                ),
            )
        )

        # 2. Pipeline on single image source
        img_out = tmp_root / "out_image"
        img_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "image", "path": str(synth.sample_image)},
                "detector": {"type": "dummy"},
                "sinks": [{"type": "jsonl", "path": str(img_out)}],
            }
        )
        img_results = Pipeline(img_cfg).run()
        assert len(img_results) == 1
        _assert_timings(img_results[0].timings_ms)
        jsonl_lines = (img_out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(jsonl_lines) == 1
        assert json.loads(jsonl_lines[0])["schema"] == 1
        steps.append(
            SmokeStepResult(
                name="pipeline_image",
                passed=True,
                detail=f"frames=1, detections={len(img_results[0].detections)}, schema=1",
            )
        )

        # 3. Pipeline on folder source
        folder_out = tmp_root / "out_folder"
        folder_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "folder", "path": str(synth.val_folder), "glob": "*.jpg"},
                "detector": {"type": "dummy"},
                "sinks": [{"type": "jsonl", "path": str(folder_out)}],
            }
        )
        folder_results = Pipeline(folder_cfg).run()
        assert len(folder_results) == len(synth.val_images)
        _assert_timings(folder_results[-1].timings_ms)
        steps.append(
            SmokeStepResult(
                name="pipeline_folder",
                passed=True,
                detail=f"frames={len(folder_results)}",
            )
        )

        # 4. Pipeline on 5 s video source (sync) -> JSONL + overlay MP4
        video_out = tmp_root / "out_video"
        video_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "video", "path": str(synth.video_path)},
                "detector": {"type": "dummy"},
                "sinks": [
                    {"type": "jsonl", "path": str(video_out)},
                    {"type": "video_writer", "path": str(video_out)},
                ],
                "mode": "sync",
            }
        )
        video_results = Pipeline(video_cfg).run()
        assert len(video_results) == 50
        _assert_timings(video_results[-1].timings_ms)
        mp4_path = video_out / "overlay.mp4"
        assert mp4_path.is_file() and mp4_path.stat().st_size > 0
        cap = cv2.VideoCapture(str(mp4_path))
        ok, decoded = cap.read()
        cap.release()
        assert ok and decoded is not None
        steps.append(
            SmokeStepResult(
                name="pipeline_video_sync",
                passed=True,
                detail=f"frames={len(video_results)}, mp4_bytes={mp4_path.stat().st_size}",
            )
        )

        # 5. Pipeline realtime mode (threaded capture + size-1 queue)
        rt_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "video", "path": str(synth.video_path), "max_frames": 15},
                "detector": {"type": "dummy"},
                "sinks": [],
                "mode": "realtime",
            }
        )
        rt_pipe = Pipeline(rt_cfg)
        rt_results = rt_pipe.run()
        assert len(rt_results) >= 1
        _assert_timings(rt_results[-1].timings_ms)
        steps.append(
            SmokeStepResult(
                name="pipeline_video_realtime",
                passed=True,
                detail=f"processed={rt_pipe.processed_frames}, dropped={rt_pipe.dropped_frames}",
            )
        )

        # 6. Recorder + replay round-trip
        rec_dir = tmp_root / "recordings" / "smoke_s01"
        src = VideoSource(VideoSourceConfig(path=str(synth.video_path), max_frames=10))
        orig_frames = list(src)
        record_source(orig_frames, rec_dir)
        replayed = list(ReplaySource(ReplaySourceConfig(path=str(rec_dir))))
        assert len(replayed) == len(orig_frames) == 10
        assert [f.frame_id for f in replayed] == [f.frame_id for f in orig_frames]
        assert [f.timestamp for f in replayed] == [f.timestamp for f in orig_frames]
        steps.append(
            SmokeStepResult(
                name="recorder_replay",
                passed=True,
                detail=f"frames={len(replayed)}, timestamps_exact=True",
            )
        )

        # 7. Classical baseline detector (P3.1) on synthetic 5 s video
        c0_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "video", "path": str(synth.video_path), "max_frames": 20},
                "detector": {"type": "classical_exg", "variant": "exg_otsu"},
                "sinks": [],
                "mode": "sync",
            }
        )
        c0_results = Pipeline(c0_cfg).run()
        assert len(c0_results) == 20
        _assert_timings(c0_results[-1].timings_ms)
        total_c0_dets = sum(len(r.detections) for r in c0_results)
        assert total_c0_dets > 0
        steps.append(
            SmokeStepResult(
                name="classical_baseline",
                passed=True,
                detail=f"frames={len(c0_results)}, total_dets={total_c0_dets}",
            )
        )

        # 8. COCO evaluation, negatives, run.json, gallery, and leaderboard (P3.2-P3.6)
        eval_dir = tmp_root / "runs" / "eval" / "smoke_c0"
        eval_cfg = PipelineConfig.model_validate(
            {
                "detector": {"type": "classical_exg", "variant": "exg_otsu"},
                "sinks": [],
            }
        )
        eval_metrics = evaluate_detector_on_coco(
            eval_cfg,
            synth.coco_val,
            synth.root / "images",
            eval_dir,
            split="val",
            negatives_dir=synth.root / "images" / "negatives",
            dataset_version="synth_smoke",
            top_n_gallery=3,
        )
        assert (eval_dir / "run.json").is_file()
        assert (eval_dir / "metrics.json").is_file()
        assert (eval_dir / "detections.json").is_file()
        assert (eval_dir / "pr_curve.png").is_file()
        assert (eval_dir / "failures" / "index.json").is_file()
        lb_md = tmp_root / "reports" / "leaderboard.md"
        lb_rows = compare_runs([eval_dir / "metrics.json"], out_md=lb_md)
        assert len(lb_rows) == 1 and lb_md.is_file() and lb_md.with_suffix(".csv").is_file()
        steps.append(
            SmokeStepResult(
                name="coco_eval_and_compare",
                passed=True,
                detail=(
                    f"mAP@0.5={eval_metrics['map_50']:.4f}, "
                    f"neg_fp_img={eval_metrics['negatives']['fp_per_image']:.3f}, rows=1"
                ),
            )
        )

    return steps
