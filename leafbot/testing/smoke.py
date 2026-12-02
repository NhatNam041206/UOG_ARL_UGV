"""End-to-end smoke test runner (`leafbot smoke --level cpu|colab`).

Grows with each phase:
- P1: synthetic data (COCO + YOLO + 5 s video), unified Pipeline (image, folder, video sync &
      realtime), JSONL + overlay MP4 sinks, recorder -> replay round-trip.
- P3: classical baseline detector (C0) on video, COCO evaluation + negatives + gallery + compare.
- P4: level-parameterized training + kill/resume + COCO eval + ONNX export + model registry sync:
      - `cpu`: imgsz=160, epochs=2, local temp dir, stop after epoch 1 -> resume to epoch 2.
      - `colab`: imgsz=320, epochs=3, temp folder under ARTIFACT_ROOT (cleaned up on exit),
        separate-process hard kill after epoch 1 -> resume to epoch 3 on GPU.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import yaml

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.eval.compare import compare_runs
from leafbot.export.onnx_export import export_ultralytics_to_onnx
from leafbot.sources.recorder import record_source
from leafbot.sources.replay import ReplaySource, ReplaySourceConfig
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.storage import ArtifactStore, get_artifact_root, is_colab, sha256_file
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.registry import ModelEntry, ModelRegistry, sync_models
from leafbot.train.run_state import RunStateStore, TrainRunConfig, compute_run_id
from leafbot.train.train import train

SmokeLevel = Literal["cpu", "colab"]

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
class SmokeLevelParams:
    """Single source of truth for per-level smoke test parameters (plan section 3)."""

    level: SmokeLevel
    imgsz: int
    epochs: int
    interrupt_after_epoch: int
    device: str
    use_artifact_root_temp: bool
    hard_kill_subprocess: bool


SMOKE_LEVEL_PARAMS: dict[SmokeLevel, SmokeLevelParams] = {
    "cpu": SmokeLevelParams(
        level="cpu",
        imgsz=160,
        epochs=2,
        interrupt_after_epoch=1,
        device="cpu",
        use_artifact_root_temp=False,
        hard_kill_subprocess=False,
    ),
    "colab": SmokeLevelParams(
        level="colab",
        imgsz=320,
        epochs=3,
        interrupt_after_epoch=1,
        device="0",
        use_artifact_root_temp=True,
        hard_kill_subprocess=True,
    ),
}


def get_smoke_level_params(level: SmokeLevel) -> SmokeLevelParams:
    """Return the parameter table entry for `level`."""
    if level not in SMOKE_LEVEL_PARAMS:
        raise ValueError(
            f"Unknown smoke level {level!r}; expected one of {list(SMOKE_LEVEL_PARAMS)}"
        )
    return SMOKE_LEVEL_PARAMS[level]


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


def kill_process_tree(proc: subprocess.Popen[Any], *, timeout_s: float = 15.0) -> None:
    """Kill `proc` and all of its descendants, and wait until every one of them has exited.

    On Windows a venv's `python.exe` is a launcher that starts the real interpreter as a child.
    Killing only the launcher leaves the child running, and the child still holds the log file
    open, so the file cannot be removed. Children are collected before the parent is killed,
    because once the parent is gone its children are re-parented and can no longer be found.
    """
    import psutil

    children: list[psutil.Process] = []
    with contextlib.suppress(psutil.NoSuchProcess):
        children = psutil.Process(proc.pid).children(recursive=True)
    for child in children:
        with contextlib.suppress(psutil.NoSuchProcess):
            child.kill()
    with contextlib.suppress(psutil.NoSuchProcess):
        proc.kill()
    proc.wait(timeout=timeout_s)
    _, alive = psutil.wait_procs(children, timeout=timeout_s)
    if alive:
        pids = [p.pid for p in alive]
        raise RuntimeError(f"Processes still alive after kill, log file would stay locked: {pids}")


def run_subprocess_kill_and_resume(
    train_cfg: TrainRunConfig,
    store: ArtifactStore,
    *,
    interrupt_after_epoch: int = 1,
    poll_interval_s: float = 0.05,
    timeout_s: float = 300.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run training in a separate subprocess, hard-kill after `interrupt_after_epoch`, then resume.

    Returns `(killed_info, resumed_outcome)`.
    """
    run_id = compute_run_id(train_cfg)
    run_dir = store.train_run_dir(run_id)
    ckpt_dir = store.train_checkpoints_dir(run_id)
    state_store = RunStateStore(run_dir, run_id=run_id, total_epochs=train_cfg.epochs)

    cfg_path = store.root / f"_smoke_cfg_{run_id}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(train_cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    cmd = [
        sys.executable,
        "-m",
        "leafbot.cli",
        "train",
        "run",
        "--config",
        str(cfg_path),
        "--artifact-root",
        str(store.root),
        "--resume",
        "auto",
    ]
    env = dict(os.environ)
    log_path = store.root / f"_smoke_subproc_{run_id}.log"

    killed = False
    killed_at_epoch = 0
    deadline = time.monotonic() + timeout_s
    with log_path.open("w+", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            while time.monotonic() < deadline:
                state = state_store.read()
                if (
                    state.epoch >= interrupt_after_epoch
                    and (ckpt_dir / "last.pt").is_file()
                    and not list(ckpt_dir.glob("*.tmp.*"))
                ):
                    killed_at_epoch = state.epoch
                    if proc.poll() is None:
                        kill_process_tree(proc)
                        killed = True
                    break
                if proc.poll() is not None:
                    if proc.returncode != 0:
                        log_fh.flush()
                        log_txt = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                        raise RuntimeError(
                            f"Smoke training subprocess exited early (rc={proc.returncode}): "
                            f"{log_txt}"
                        )
                    killed_at_epoch = state_store.read().epoch
                    break
                time.sleep(poll_interval_s)
            else:
                kill_process_tree(proc)
                raise TimeoutError(
                    f"Timed out waiting for epoch {interrupt_after_epoch} in subprocess "
                    f"for {run_id}."
                )
        finally:
            # Also kills children left behind by a launcher that already exited.
            kill_process_tree(proc)
            cfg_path.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)

    if not killed or killed_at_epoch >= train_cfg.epochs:
        raise AssertionError(
            f"Expected hard kill before final epoch {train_cfg.epochs}; "
            f"killed={killed}, killed_at_epoch={killed_at_epoch}"
        )

    post_kill_state = state_store.read()
    killed_info: dict[str, Any] = {
        "run_id": run_id,
        "killed": killed,
        "killed_at_epoch": killed_at_epoch,
        "status_after_kill": post_kill_state.status,
    }

    resumed_outcome = train(train_cfg, store=store, resume="auto")
    return killed_info, resumed_outcome


def _run_web_smoke_steps(
    laptop_dir: Path,
    model_id: str,
    synth: Any,
) -> list[SmokeStepResult]:
    """Run P8 web app smoke steps via FastAPI TestClient (image, 5 s video job, live stream)."""
    from fastapi.testclient import TestClient

    from leafbot.web.app import create_app

    web_steps: list[SmokeStepResult] = []
    web_app = create_app(artifact_root=laptop_dir)
    with TestClient(web_app) as client:
        # 12. Upload synthetic image to /api/infer/image
        img_bytes = synth.sample_image.read_bytes()
        img_resp = client.post(
            "/api/infer/image",
            files={"file": (synth.sample_image.name, img_bytes, "image/jpeg")},
            data={"model_id": model_id},
        )
        assert img_resp.status_code == 200, img_resp.text
        img_data = img_resp.json()
        assert img_data["record"]["schema"] == 1
        ov_resp = client.get(img_data["overlay_url"])
        assert ov_resp.status_code == 200 and len(ov_resp.content) > 0
        web_steps.append(
            SmokeStepResult(
                name="web_infer_image",
                passed=True,
                detail=f"model={model_id}, overlay_bytes={len(ov_resp.content)}, schema=1",
            )
        )

        # 13. Upload synthetic 5 s video to /api/jobs/video and read outputs
        vid_bytes = synth.video_path.read_bytes()
        vid_resp = client.post(
            "/api/jobs/video",
            files={"file": (synth.video_path.name, vid_bytes, "video/mp4")},
            data={"model_id": model_id},
        )
        assert vid_resp.status_code == 200, vid_resp.text
        job_id = vid_resp.json()["job_id"]
        deadline = time.monotonic() + 120.0
        job_state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            poll_resp = client.get(f"/api/jobs/{job_id}")
            assert poll_resp.status_code == 200
            job_state = poll_resp.json()
            if job_state["status"] in {"done", "failed"}:
                break
            time.sleep(0.1)
        assert job_state.get("status") == "done", job_state
        mp4_resp = client.get(f"/api/jobs/{job_id}/video")
        jsonl_resp = client.get(f"/api/jobs/{job_id}/results.jsonl")
        assert mp4_resp.status_code == 200 and len(mp4_resp.content) > 0
        assert jsonl_resp.status_code == 200
        jsonl_count = len([ln for ln in jsonl_resp.text.splitlines() if ln.strip()])
        assert jsonl_count == 50
        web_steps.append(
            SmokeStepResult(
                name="web_video_job",
                passed=True,
                detail=(
                    f"job_id={job_id}, frames={jsonl_count}, mp4_bytes={len(mp4_resp.content)}"
                ),
            )
        )

        # 14. Open Live MJPEG stream from synthetic video: source
        start_resp = client.post(
            "/api/live/start",
            json={
                "source": f"video:{synth.video_path}",
                "model_id": model_id,
                "max_frames": 5,
                "loop_video": False,
                "speed_multiplier": 5.0,
            },
        )
        assert start_resp.status_code == 200, start_resp.text
        with client.stream("GET", "/api/live/stream.mjpg?max_frames=2") as stream_resp:
            assert stream_resp.status_code == 200
            mjpeg_bytes = b"".join(stream_resp.iter_bytes())
        assert b"Content-Type: image/jpeg" in mjpeg_bytes and b"\xff\xd8" in mjpeg_bytes
        stop_resp = client.post("/api/live/stop")
        assert stop_resp.status_code == 200
        web_steps.append(
            SmokeStepResult(
                name="web_live_stream",
                passed=True,
                detail=f"source=video:{synth.video_path.name}, mjpeg_bytes={len(mjpeg_bytes)}",
            )
        )
    return web_steps


def _ensure_colab_runtime() -> None:
    import torch

    if not is_colab() or not torch.cuda.is_available():
        raise RuntimeError(
            "Colab smoke level requires a Google Colab GPU runtime with Drive mounted "
            f"(is_colab={is_colab()}, cuda_available={torch.cuda.is_available()})."
        )


def run_smoke(
    level: SmokeLevel = "cpu",
    *,
    params_override: SmokeLevelParams | None = None,
    skip_colab_check: bool = False,
) -> list[SmokeStepResult]:
    """Run the end-to-end synthetic smoke test for the requested level."""
    params = params_override if params_override is not None else get_smoke_level_params(level)

    if params.level == "colab" and not skip_colab_check:
        _ensure_colab_runtime()

    steps: list[SmokeStepResult] = []
    with contextlib.ExitStack() as stack:
        tmp_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="leafbot_smoke_")))

        if params.use_artifact_root_temp:
            artifact_base = get_artifact_root()
            artifact_base.mkdir(parents=True, exist_ok=True)
            drive_smoke_dir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix="leafbot_smoke_colab_", dir=str(artifact_base)
                    )
                )
            )
            smoke_store = ArtifactStore(drive_smoke_dir)
        else:
            smoke_store = ArtifactStore(tmp_root / "drive_artifacts")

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

        # 9. Training -> interrupt/kill -> resume (P4.1-P4.5)
        train_cfg = TrainRunConfig(
            family="ultralytics",
            model="yolo26n",
            size="n",
            imgsz=params.imgsz,
            epochs=params.epochs,
            batch=2,
            seed=42,
            dataset_version="synth_smoke",
            data_yaml=str(synth.yolo_yaml),
            pretrained="yolo26n.yaml",
            device=params.device,
            workers=0,
            snapshot_every=1,
            keep_snapshots=3,
        )
        if params.hard_kill_subprocess:
            _, part2 = run_subprocess_kill_and_resume(
                train_cfg,
                smoke_store,
                interrupt_after_epoch=params.interrupt_after_epoch,
            )
        else:
            part1 = train(
                train_cfg,
                store=smoke_store,
                resume="auto",
                stop_after_epoch=params.interrupt_after_epoch,
            )
            assert part1["status"] == "interrupted"
            assert part1["completed_epoch"] == params.interrupt_after_epoch
            part2 = train(train_cfg, store=smoke_store, resume="auto")

        assert part2["status"] == "done"
        assert part2["resumed"] is True
        assert part2["completed_epoch"] == params.epochs
        run_id = part2["run_id"]
        ckpt_dir = smoke_store.train_checkpoints_dir(run_id)
        best_pt = ckpt_dir / "best.pt"
        assert best_pt.is_file() and (ckpt_dir / "last.pt").is_file()
        csv_rows = list(csv.reader((smoke_store.train_run_dir(run_id) / "results.csv").open()))
        assert len(csv_rows) == params.epochs + 1
        steps.append(
            SmokeStepResult(
                name=f"train_and_resume_{params.level}",
                passed=True,
                detail=(
                    f"run_id={run_id}, imgsz={params.imgsz}, "
                    f"resumed_from={part2['resumed_from_epoch']}, "
                    f"final_epoch={part2['completed_epoch']}, csv_epochs={params.epochs}"
                ),
            )
        )

        # 10. Evaluate trained YOLO26n weights via P3 harness (P4.7)
        yolo_eval_dir = smoke_store.eval_run_dir(f"val_{run_id}")
        yolo_eval_cfg = PipelineConfig.model_validate(
            {
                "detector": {
                    "type": "yolo_ultralytics",
                    "weights": str(best_pt),
                    "imgsz": params.imgsz,
                    "conf": 0.01,
                    "device": params.device,
                },
                "sinks": [],
            }
        )
        yolo_metrics = evaluate_detector_on_coco(
            yolo_eval_cfg,
            synth.coco_val,
            synth.root / "images",
            yolo_eval_dir,
            split="val",
            dataset_version="synth_smoke",
            top_n_gallery=2,
        )
        assert (yolo_eval_dir / "run.json").is_file() and (yolo_eval_dir / "metrics.json").is_file()
        steps.append(
            SmokeStepResult(
                name="eval_trained_yolo",
                passed=True,
                detail=f"backend={yolo_metrics['backend']}, mAP@0.5={yolo_metrics['map_50']:.4f}",
            )
        )

        # 11. Export ONNX (opset 17 + parity check) -> register -> sync to temp laptop folder (P4.8)
        onnx_path = smoke_store.train_run_dir(run_id) / "export" / "model.onnx"
        export_res = export_ultralytics_to_onnx(best_pt, onnx_path, imgsz=params.imgsz, opset=17)
        assert export_res.onnx_path.is_file() and export_res.parity_passed
        reg = ModelRegistry(smoke_store.registry_path())
        entry = ModelEntry(
            id=f"yolo26n_n_{params.imgsz}_{run_id.split('_')[-1]}",
            family="ultralytics",
            size="n",
            imgsz=params.imgsz,
            run_id=run_id,
            status="done",
            weights_pt=best_pt.relative_to(smoke_store.root).as_posix(),
            weights_onnx=onnx_path.relative_to(smoke_store.root).as_posix(),
            sha256=sha256_file(best_pt),
            onnx_sha256=export_res.onnx_sha256,
            dataset_version="synth_smoke",
            val_metrics={"map_50": yolo_metrics["map_50"]},
            gpu_type=params.device,
            train_time_s=float(part2.get("train_time_s", 0.0)),
            license="AGPL-3.0",
        )
        reg.register(entry)
        laptop_dir = tmp_root / "laptop_synced"
        synced = sync_models(smoke_store, laptop_dir)
        assert len(synced) == 1
        laptop_reg = ModelRegistry(ArtifactStore(laptop_dir).registry_path())
        assert [m.id for m in laptop_reg.list_models()] == [entry.id]
        steps.append(
            SmokeStepResult(
                name="export_onnx_and_register",
                passed=True,
                detail=(
                    f"opset={export_res.opset}, max_diff={export_res.max_abs_diff}, "
                    f"synced_id={entry.id}"
                ),
            )
        )

        # 12. P6.2: tracking stability on the synthetic clip (IoU tracker, classical detector)
        import random as _random

        from leafbot.confidence.run_fit import fit_run_calibration
        from leafbot.eval.video_eval import evaluate_video_stability

        p6_video_cfg = PipelineConfig.model_validate(
            {
                "detector": {"type": "classical_exg"},
                "tracker": {"type": "iou", "enabled": True},
                "sinks": [],
            }
        )
        p6_video_dir = tmp_root / "p6_video_eval"
        p6_video = evaluate_video_stability(
            p6_video_cfg,
            synth.video_path,
            max_frames=20,
            out_dir=p6_video_dir,
            dataset_version="synth_smoke",
        )
        assert p6_video["num_frames"] == 20
        assert (p6_video_dir / "run.json").is_file()
        steps.append(
            SmokeStepResult(
                name="p6_video_tracking",
                passed=True,
                detail=(
                    f"frames={p6_video['num_frames']}, tracks={p6_video['num_tracks']}, "
                    f"id_switches_per_100={p6_video['id_switches_per_100_frames']}, "
                    f"flicker_rate={p6_video['flicker_rate']}"
                ),
            )
        )

        # 13. P6.3/P6.4: calibrator and reject threshold fitted on synthetic val detections only
        p6_rng = _random.Random(42)
        gt_val = json.loads(synth.coco_val.read_text(encoding="utf-8"))
        p6_eval_dir = tmp_root / "p6_calibration_eval"
        p6_eval_dir.mkdir(parents=True, exist_ok=True)
        p6_preds: list[dict[str, Any]] = []
        for ann in gt_val["annotations"]:
            x, y, w, h = (float(v) for v in ann["bbox"])
            p6_preds.append(
                {
                    "image_id": ann["image_id"],
                    "bbox": [x, y, w, h],
                    "category_id": 1,
                    "score": round(p6_rng.uniform(0.55, 0.95), 6),
                }
            )
            p6_preds.append(
                {
                    "image_id": ann["image_id"],
                    "bbox": [x + w + 20.0, y, w, h],
                    "category_id": 1,
                    "score": round(p6_rng.uniform(0.2, 0.7), 6),
                }
            )
        (p6_eval_dir / "detections.json").write_text(json.dumps(p6_preds), encoding="utf-8")
        p6_cal = fit_run_calibration(
            p6_eval_dir, synth.coco_val, p6_eval_dir / "calibrator.json", split="val"
        )
        assert p6_cal is not None
        assert 0.0 <= p6_cal["ece_after"] <= 1.0
        steps.append(
            SmokeStepResult(
                name="p6_calibration_reject",
                passed=True,
                detail=(
                    f"n={p6_cal['num_samples']}, ece_before={p6_cal['ece_before']}, "
                    f"ece_after={p6_cal['ece_after']}, "
                    f"target_met={p6_cal['reject']['target_met']}, "
                    f"threshold={p6_cal['reject']['threshold']}"
                ),
            )
        )

        # 14. P6.5: crop cap through the unified Pipeline on the synthetic sample image
        p6_crop_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "image", "path": str(synth.sample_image)},
                "detector": {"type": "dummy"},
                "crops": {"max_per_frame": 5},
                "sinks": [],
            }
        )
        p6_crop_results = Pipeline(p6_crop_cfg).run()
        assert len(p6_crop_results) == 1
        assert len(p6_crop_results[0].crops) <= 5
        steps.append(
            SmokeStepResult(
                name="p6_crops",
                passed=True,
                detail=(
                    f"crops={len(p6_crop_results[0].crops)} (cap 5), "
                    f"frame_status={p6_crop_results[0].frame_status}"
                ),
            )
        )

        # Web app end-to-end smoke via FastAPI TestClient (P8.3)
        steps.extend(_run_web_smoke_steps(laptop_dir, entry.id, synth))

        # 16. P7.1/P7.2: ONNX export with the 20-image box check, then the ONNX CPU detector
        #     through the unified Pipeline on the synthetic sample image (random weights).
        from leafbot.export.onnx_export import make_random_checkpoint

        p7_dir = tmp_root / "p7_export"
        p7_pt = make_random_checkpoint(p7_dir / "rand.pt", seed=0)
        # Called through the module so the step is not affected by tests that patch the name
        # `export_ultralytics_to_onnx` on this module (the colab-level training test does).
        from leafbot.export import onnx_export as _onnx_export

        p7_export = _onnx_export.export_ultralytics_to_onnx(
            p7_pt, p7_dir / "rand_160.onnx", imgsz=160, box_check_images=20
        )
        assert p7_export.box_check_passed is True
        steps.append(
            SmokeStepResult(
                name="p7_onnx_export_box_check",
                passed=True,
                detail=(
                    f"opset={p7_export.opset}, box_images={p7_export.box_check_images}, "
                    f"max_box_diff_px={p7_export.max_box_diff_px}, "
                    f"raw_max_diff={p7_export.max_abs_diff}"
                ),
            )
        )
        p7_det: dict[str, Any] = {
            "type": "onnx",
            "weights": str(p7_export.onnx_path),
            "imgsz": 160,
        }
        if params.level == "cpu":
            p7_det["providers"] = ["CPUExecutionProvider"]
        p7_cfg = PipelineConfig.model_validate(
            {
                "source": {"type": "image", "path": str(synth.sample_image)},
                "detector": p7_det,
                "sinks": [],
            }
        )
        p7_pipe = Pipeline(p7_cfg)
        p7_results = p7_pipe.run()
        assert len(p7_results) == 1
        if params.level == "cpu":
            assert p7_results[0].backend == "onnxruntime-cpu"
        else:
            assert p7_results[0].backend in {"onnxruntime-cuda", "onnxruntime-cpu"}
            assert p7_results[0].backend == p7_pipe.detector.name
        steps.append(
            SmokeStepResult(
                name="p7_onnx_cpu_pipeline",
                passed=True,
                detail=(
                    f"backend={p7_results[0].backend}, "
                    f"detections={len(p7_results[0].detections)}, "
                    f"latency_ms={p7_results[0].timings_ms['total']}"
                ),
            )
        )

        # 17. P7.4: MQTT sink publishes the schema-1 record to the in-process socket broker
        import time as _time

        from leafbot.sinks.mqtt import MqttSink, MqttSinkConfig
        from leafbot.testing.mqtt_broker import MiniMqttBroker

        broker = MiniMqttBroker()
        broker_port = broker.start()
        try:
            sink = MqttSink(MqttSinkConfig(host="127.0.0.1", port=broker_port))
            try:
                assert sink.wait_until_connected(10.0)
                sink.write(p7_results[0])
                deadline = _time.monotonic() + 10.0
                while not broker.received and _time.monotonic() < deadline:
                    _time.sleep(0.02)
                assert len(broker.received) == 1
                topic, payload = broker.received[0]
                assert topic == "leafbot/vision/leaves"
                assert json.loads(payload)["schema"] == 1
            finally:
                sink.close()
        finally:
            broker.stop()
        steps.append(
            SmokeStepResult(
                name="p7_mqtt_publish",
                passed=True,
                detail=f"topic={topic}, bytes={len(payload)}, sent={sink.sent_count}",
            )
        )

        # P9 freeze + final dry run on synthetic data only (never the real test split)
        steps.extend(_run_freeze_final_dry_run_steps(tmp_root))

        # Colab notebook data path on synthetic DEMO datasets (EDA, summary, training data)
        steps.extend(_run_colab_demo_data_steps(tmp_root))

    return steps


def _run_freeze_final_dry_run_steps(tmp_root: Path) -> list[SmokeStepResult]:
    """P9 steps: synthetic freeze, verify (and a tampered copy), dry-run final, gate refusal."""
    from leafbot.core.config import PipelineConfig
    from leafbot.eval.final import FinalRefused, check_gates, run_final
    from leafbot.freeze.dry_run import build_synthetic_dry_run_dataset
    from leafbot.freeze.freeze import build_freeze_doc, verify_freeze, write_freeze

    work = tmp_root / "p9_dry_run"
    ds = build_synthetic_dry_run_dataset(work / "synthetic_dataset", seed=42)
    cfg = PipelineConfig.model_validate({})
    doc = build_freeze_doc(
        cfg,
        dataset_version="synthetic_dry_run",
        splits_dir=ds["splits_dir"],
        coco_test=ds["coco_test"],
        images_root=ds["images_root"],
        negatives_dir=ds["negatives_dir"],
        synthetic=True,
        allow_dirty=True,
    )
    freeze_path = write_freeze(doc, work / "freeze.yaml")
    results: list[SmokeStepResult] = [
        SmokeStepResult(
            name="freeze_synthetic_create",
            passed=doc["synthetic"] is True,
            detail=f"freeze_id={doc['freeze_id']}, dirty={doc['git']['dirty']} (allow_dirty)",
        )
    ]

    report = verify_freeze(freeze_path)
    tampered = work / "tampered_freeze.yaml"
    tampered.write_text(
        freeze_path.read_text(encoding="utf-8").replace(
            "accept_threshold: 0.55", "accept_threshold: 0.6"
        ),
        encoding="utf-8",
    )
    tamper_report = verify_freeze(tampered)
    results.append(
        SmokeStepResult(
            name="freeze_verify",
            passed=report.ok and not tamper_report.ok,
            detail=f"verifies={report.ok}, tampered_detected={not tamper_report.ok}",
        )
    )

    reports_dir = work / "reports"
    final_md = run_final(
        freeze_path,
        out_root=work / "runs" / "eval",
        reports_dir=reports_dir,
        dry_run=True,
        bench_frames=20,
        bench_warmup=5,
    )
    text = final_md.read_text(encoding="utf-8")
    labelled = "SYNTHETIC DRY RUN" in text and "PASS" not in text and "MISS" not in text
    results.append(
        SmokeStepResult(
            name="final_dry_run",
            passed=labelled and final_md.name == "FINAL_dry_run_synthetic.md",
            detail=f"report={final_md.name}, labelled_synthetic_no_verdicts={labelled}",
        )
    )

    try:
        check_gates(freeze_path, dry_run=False)
        refused = False
    except FinalRefused:
        refused = True
    results.append(
        SmokeStepResult(
            name="final_gate_synthetic_refused",
            passed=refused,
            detail="real final refuses a synthetic freeze",
        )
    )
    return results


def _run_colab_demo_data_steps(tmp_root: Path) -> list[SmokeStepResult]:
    """Colab notebook data path on the synthetic DEMO datasets: EDA, summary, training data."""
    from leafbot.data.colab import (
        generate_demo_datasets,
        prepare_training_data,
        show_eda_for_dataset,
        summarize_eda,
    )

    artifact = tmp_root / "colab_demo_artifacts"
    cards = Path(__file__).resolve().parents[2] / "datasets"
    names = generate_demo_datasets(artifact, seed=42)
    results: list[SmokeStepResult] = []
    eda_ok = []
    for name in names:
        out = show_eda_for_dataset(name, artifact_root=artifact, cards_dir=cards, grid_samples=4)
        eda_ok.append(out["eda"]["status"] == "done")
    results.append(
        SmokeStepResult(
            name="colab_demo_eda",
            passed=all(eda_ok) and len(eda_ok) == 3,
            detail=f"datasets={len(names)}, eda_done={sum(eda_ok)}",
        )
    )
    summary = summarize_eda(artifact)
    text = summary.read_text(encoding="utf-8")
    results.append(
        SmokeStepResult(
            name="colab_demo_eda_summary",
            passed="Scale-mismatch warnings" in text and "demo_high_1280x960" in text,
            detail=f"summary={summary.name}, warnings={text.count('WARNING: Scale mismatch')}",
        )
    )
    data = prepare_training_data(
        artifact,
        dataset_version="smoke_demo",
        names=names,
        local_root=tmp_root / "colab_demo_local",
        seed=42,
    )
    results.append(
        SmokeStepResult(
            name="colab_demo_training_data",
            passed=data["leakage"].startswith("none") and Path(data["local_data_yaml"]).is_file(),
            detail=f"images={data['images']}, boxes={data['boxes']}, splits={data['split_images']}",
        )
    )
    return results
