"""Unit tests for the Colab-via-Drive pack (no GPU, no Colab; dummy trainer only).

Covers:
1. Hard Colab + Drive + GPU training gate (library, CLI, and `leafbot.data.colab`).
2. Atomic Drive job protocol (`pending/running/done/failed`, claim race under concurrency,
   and `status/runner.json`).
3. `PAUSE` / `STOP` control files checked at epoch end (dummy trainer + Ultralytics callback)
   and between runs, mapping to run status `interrupted`, followed by clean resume.
4. Heartbeat & stop hooks passed through `colab.run_training`.
5. Atomic write + size verification and partial-file tolerance on readers.
6. Laptop tracker reading Drive-synced folder with Windows/Colab path forms and runner status.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data import colab as colab_mod
from leafbot.storage import ArtifactStore, atomic_copy, atomic_write_bytes, read_json_tolerant
from leafbot.train.colab_gate import (
    ALLOW_OFF_COLAB_TRAIN_ENV,
    TrainingGateError,
    enforce_training_gate,
)
from leafbot.train.drive_jobs import (
    DriveJobQueue,
    DriveJobRunner,
    DriveJobSpec,
    clear_control_signal,
    normalize_cross_platform_path,
    read_control_signal,
    write_control_signal,
)
from leafbot.train.local_driver import LocalTrainConfig, run_local_pipeline
from leafbot.train.progress import collect_progress, render_progress_markdown, run_tracker_tick
from leafbot.train.queue import run_queue
from leafbot.train.run_state import RunStateStore, TrainRunConfig, compute_run_id
from leafbot.train.train import train


def _write_dummy_sweep(
    path: Path,
    *,
    name: str = "dummy_drive_sweep",
    epochs: int = 4,
    models: tuple[str, ...] = ("dummy_a", "dummy_b"),
) -> Path:
    body = {
        "name": name,
        "base": {
            "family": "dummy",
            "epochs": epochs,
            "imgsz": 160,
            "dataset_version": "colab_v1",
            "data_yaml": "unused.yaml",
            "snapshot_every": 1,
            "keep_snapshots": 3,
        },
        "runs": [{"model": m, "size": "n"} for m in models],
    }
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def test_training_gate_blocks_off_colab_library_and_cli_without_ci_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ALLOW_OFF_COLAB_TRAIN_ENV, raising=False)
    art = tmp_path / "drive"
    art.mkdir()
    sweep = _write_dummy_sweep(tmp_path / "s.yaml", epochs=2, models=("dummy_a",))
    run_cfg = TrainRunConfig(family="dummy", model="dummy_a", epochs=2, imgsz=160)
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_cfg.model_dump(mode="json")), encoding="utf-8")

    with pytest.raises(TrainingGateError, match="off Google Colab"):
        enforce_training_gate(art, is_colab_fn=lambda: False)

    with pytest.raises(TrainingGateError, match="off Google Colab"):
        train(run_cfg, store=ArtifactStore(art))

    with pytest.raises(TrainingGateError, match="off Google Colab"):
        run_queue(sweep, store=ArtifactStore(art), export_onnx=False, register_model=False)

    with pytest.raises(TrainingGateError, match="off Google Colab"):
        run_local_pipeline(LocalTrainConfig(sweep_path=sweep, artifact_root=art))

    with pytest.raises(TrainingGateError, match="off Google Colab"):
        colab_mod.run_training(
            sweep,
            artifact_root=art,
            dataset_version="colab_v1",
            data_yaml="unused.yaml",
            coco_val=tmp_path / "val.json",
            images_root=tmp_path,
            max_hours=0.5,
        )

    runner = CliRunner()
    res_run = runner.invoke(app, ["train", "run", "-c", str(run_yaml), "--artifact-root", str(art)])
    assert res_run.exit_code != 0
    assert "Google Colab" in res_run.output

    res_queue = runner.invoke(
        app, ["train", "queue", "-s", str(sweep), "--artifact-root", str(art)]
    )
    assert res_queue.exit_code != 0
    assert "Google Colab" in res_queue.output

    res_worker = runner.invoke(app, ["train", "worker", "--artifact-root", str(art), "--once"])
    assert res_worker.exit_code != 0
    assert "Google Colab" in res_worker.output


def test_training_gate_requires_mounted_writable_drive_and_cuda_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ALLOW_OFF_COLAB_TRAIN_ENV, raising=False)
    drive_dir = tmp_path / "mounted_drive"
    drive_dir.mkdir()

    # Unmounted Drive -> hard error (never silently fall back)
    with pytest.raises(TrainingGateError, match="mount verification"):
        enforce_training_gate(
            drive_dir,
            is_colab_fn=lambda: True,
            mount_check_fn=lambda _p: False,
            cuda_probe_fn=lambda: {"available": True, "gpu_name": "Tesla T4"},
        )

    # Colab /content/drive path when not mounted -> hard error
    with pytest.raises(TrainingGateError, match="Google Drive is not mounted"):
        enforce_training_gate(
            "/content/drive/MyDrive/leafbot",
            is_colab_fn=lambda: True,
            mount_check_fn=lambda _p: False,
            cuda_probe_fn=lambda: {"available": True, "gpu_name": "Tesla T4"},
        )

    # Drive mounted & writable but no CUDA GPU -> hard error
    with pytest.raises(TrainingGateError, match="torch.cuda.is_available\\(\\) is False"):
        enforce_training_gate(
            drive_dir,
            is_colab_fn=lambda: True,
            mount_check_fn=lambda _p: True,
            cuda_probe_fn=lambda: {"available": False, "gpu_name": None},
        )

    # Drive mounted & writable AND CUDA GPU available -> passes
    info = enforce_training_gate(
        drive_dir,
        is_colab_fn=lambda: True,
        mount_check_fn=lambda _p: True,
        cuda_probe_fn=lambda: {
            "available": True,
            "gpu_name": "Tesla T4",
            "free_vram_mb": 14200.0,
            "total_vram_mb": 15360.0,
        },
    )
    assert info["allowed"] is True
    assert info["mode"] == "colab_drive_gpu"
    assert info["gpu_name"] == "Tesla T4"
    assert info["free_vram_mb"] == pytest.approx(14200.0)


def test_drive_job_atomic_claim_race_single_winner(tmp_path: Path) -> None:
    q = DriveJobQueue(tmp_path / "drive")
    q.submit_job(DriveJobSpec(job_id="race_job_01", sweep="configs/sweeps/s0_first_run.yaml"))

    barrier = threading.Barrier(8)

    def _attempt(idx: int) -> str | None:
        barrier.wait()
        claimed = q.claim_next_job(f"worker-{idx}")
        return claimed[0].runner_id if claimed is not None else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [w for w in pool.map(_attempt, range(8)) if w is not None]

    assert len(winners) == 1
    assert q.list_jobs("pending") == []
    running = q.list_jobs("running")
    assert len(running) == 1
    rec = q.read_job_tolerant(running[0])
    assert rec is not None
    assert rec.job_id == "race_job_01"
    assert rec.runner_id == winners[0]
    assert rec.attempts == 1


def test_drive_job_claim_race_multiple_jobs_no_duplicates(tmp_path: Path) -> None:
    q = DriveJobQueue(tmp_path / "drive")
    expected_ids = {f"job_{i:02d}" for i in range(5)}
    for jid in sorted(expected_ids):
        q.submit_job(DriveJobSpec(job_id=jid, sweep="configs/sweeps/s0_first_run.yaml"))

    def _drain(idx: int) -> list[str]:
        claimed_ids: list[str] = []
        while True:
            res = q.claim_next_job(f"worker-{idx}")
            if res is None:
                break
            claimed_ids.append(res[0].job_id)
        return claimed_ids

    with ThreadPoolExecutor(max_workers=6) as pool:
        all_claimed = [jid for sub in pool.map(_drain, range(6)) for jid in sub]

    assert len(all_claimed) == 5
    assert set(all_claimed) == expected_ids
    assert q.list_jobs("pending") == []


def test_pause_at_epoch_end_and_resume_with_drive_job_runner(tmp_path: Path) -> None:
    art = tmp_path / "drive"
    sweep = _write_dummy_sweep(tmp_path / "pause_sweep.yaml", epochs=4, models=("m1", "m2"))
    q = DriveJobQueue(art)
    q.submit_job(
        DriveJobSpec(
            job_id="pause_job_01",
            sweep=str(sweep),
            dataset_version="colab_v1",
            export_onnx=False,
            register_model=False,
            heartbeat_interval_s=0.05,
        )
    )

    # Trigger PAUSE right after epoch 2 is synced on run 1
    from leafbot.train.checkpoint_sync import CheckpointSyncer

    orig_sync_epoch = CheckpointSyncer.sync_epoch
    paused_once = {"done": False}

    def _sync_and_pause(self: CheckpointSyncer, epoch: int, **kwargs: Any) -> None:
        orig_sync_epoch(self, epoch, **kwargs)
        if epoch == 2 and not paused_once["done"]:
            paused_once["done"] = True
            write_control_signal(art, "PAUSE", note="Pause after epoch 2")

    runner = DriveJobRunner(
        art,
        runner_id="colab-t4-01",
        cuda_probe_fn=lambda: {
            "available": True,
            "gpu_name": "Tesla T4",
            "free_vram_mb": 13500.0,
            "total_vram_mb": 15360.0,
        },
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CheckpointSyncer, "sync_epoch", _sync_and_pause)
        ev1 = runner.run_once()

    assert ev1["action"] == "interrupted"
    assert ev1["reason"] == "PAUSE"
    assert read_control_signal(art) == "PAUSE"

    # Run 1 stopped at epoch 2 with status=interrupted; run 2 never started
    cfg_m1 = TrainRunConfig(
        family="dummy", model="m1", size="n", epochs=4, imgsz=160, dataset_version="colab_v1"
    )
    cfg_m2 = TrainRunConfig(
        family="dummy", model="m2", size="n", epochs=4, imgsz=160, dataset_version="colab_v1"
    )
    rid_m1 = compute_run_id(cfg_m1)
    rid_m2 = compute_run_id(cfg_m2)

    st1 = RunStateStore(art / "runs" / "train" / rid_m1, rid_m1, total_epochs=4).read()
    st2 = RunStateStore(art / "runs" / "train" / rid_m2, rid_m2, total_epochs=4).read()
    assert st1.status == "interrupted"
    assert st1.epoch == 2
    assert st1.stop_reason == "PAUSE"
    assert st2.status == "pending"

    # Job was re-queued to pending and runner status shows paused + GPU info
    assert [p.stem for p in q.list_jobs("pending")] == ["pause_job_01"]
    rstat = q.read_runner_status()
    assert rstat is not None
    assert rstat.state == "paused"
    assert rstat.control_signal == "PAUSE"
    assert rstat.gpu_name == "Tesla T4"
    assert rstat.free_vram_mb == pytest.approx(13500.0)

    # While PAUSE remains present, another poll stays paused and does not claim
    ev_still_paused = runner.run_once()
    assert ev_still_paused["action"] == "paused"

    # Clear PAUSE -> runner resumes m1 from epoch 2 -> 4 and finishes m2 -> job moves to done
    assert clear_control_signal(art, "PAUSE") is True
    ev2 = runner.run_once()
    assert ev2["action"] == "done"
    assert [p.stem for p in q.list_jobs("done")] == ["pause_job_01"]
    assert q.list_jobs("pending") == []
    assert q.list_jobs("running") == []

    st1_done = RunStateStore(art / "runs" / "train" / rid_m1, rid_m1, total_epochs=4).read()
    st2_done = RunStateStore(art / "runs" / "train" / rid_m2, rid_m2, total_epochs=4).read()
    assert st1_done.status == "done" and st1_done.epoch == 4
    assert st2_done.status == "done" and st2_done.epoch == 4

    rstat_done = q.read_runner_status()
    assert rstat_done is not None and rstat_done.state == "idle"


def test_stop_control_between_runs_and_runner_loop_exits(tmp_path: Path) -> None:
    art = tmp_path / "drive"
    sweep = _write_dummy_sweep(tmp_path / "stop_sweep.yaml", epochs=2, models=("r1", "r2"))
    q = DriveJobQueue(art)
    q.submit_job(
        DriveJobSpec(
            job_id="stop_job_01",
            sweep=str(sweep),
            dataset_version="colab_v1",
            export_onnx=False,
            register_model=False,
        )
    )

    # Create STOP between run 1 and run 2 (when run 1 finishes epoch 2)
    from leafbot.train.checkpoint_sync import CheckpointSyncer

    orig_sync = CheckpointSyncer.sync_epoch
    triggered = {"done": False}

    def _trigger_stop(self: CheckpointSyncer, epoch: int, **kwargs: Any) -> None:
        orig_sync(self, epoch, **kwargs)
        if epoch == 2 and not triggered["done"]:
            triggered["done"] = True
            write_control_signal(art, "STOP", note="Stop before run 2")

    runner = DriveJobRunner(art, runner_id="colab-stop-test")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CheckpointSyncer, "sync_epoch", _trigger_stop)
        events = runner.run_loop(max_polls=5, sleep_fn=lambda _s: None)

    # Loop exited immediately on STOP without starting run 2
    assert len(events) == 1
    assert events[0]["action"] == "interrupted"
    assert events[0]["reason"] == "STOP"

    cfg_r1 = TrainRunConfig(
        family="dummy", model="r1", size="n", epochs=2, imgsz=160, dataset_version="colab_v1"
    )
    cfg_r2 = TrainRunConfig(
        family="dummy", model="r2", size="n", epochs=2, imgsz=160, dataset_version="colab_v1"
    )
    rid_r1 = compute_run_id(cfg_r1)
    rid_r2 = compute_run_id(cfg_r2)
    assert RunStateStore(art / "runs" / "train" / rid_r1, rid_r1, 2).read().status == "interrupted"
    assert RunStateStore(art / "runs" / "train" / rid_r2, rid_r2, 2).read().status == "pending"
    rstat = q.read_runner_status()
    assert rstat is not None and rstat.state == "stopped" and rstat.control_signal == "STOP"


def test_ultralytics_epoch_end_callback_honors_control_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Ultralytics `on_model_save` callback stops cleanly when `control/PAUSE` appears."""
    art = tmp_path / "drive"
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnc: 1\n", encoding="utf-8")

    class _FakeTrainer:
        def __init__(self, save_dir: Path) -> None:
            self.save_dir = save_dir
            self.epoch = 0
            self.metrics = {"metrics/mAP50(B)": 0.72}
            self.stop = False

    class _FakeYOLO:
        def __init__(self, _weights: str) -> None:
            self.callbacks: dict[str, list[Any]] = {}

        def add_callback(self, event: str, fn: Any) -> None:
            self.callbacks.setdefault(event, []).append(fn)

        def train(self, **kwargs: Any) -> None:
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            (save_dir / "weights").mkdir(parents=True, exist_ok=True)
            trainer = _FakeTrainer(save_dir)
            for ep in range(int(kwargs["epochs"])):
                trainer.epoch = ep
                (save_dir / "weights" / "last.pt").write_bytes(f"FAKE_PT:{ep + 1}".encode())
                (save_dir / "weights" / "best.pt").write_bytes(f"FAKE_PT:{ep + 1}".encode())
                (save_dir / "results.csv").write_text(
                    "epoch,metrics/mAP50(B)\n"
                    + "\n".join(f"{i + 1},0.72" for i in range(ep + 1))
                    + "\n",
                    encoding="utf-8",
                )
                if ep == 0:
                    write_control_signal(art, "PAUSE")
                for cb in self.callbacks.get("on_model_save", []):
                    cb(trainer)
                if trainer.stop:
                    break

    fake_mod = types.ModuleType("ultralytics")
    fake_mod.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_mod)

    cfg = TrainRunConfig(
        family="ultralytics",
        model="yolo26n",
        size="n",
        epochs=5,
        imgsz=160,
        dataset_version="colab_v1",
        data_yaml=str(data_yaml),
        device="cpu",
        pretrained="yolo26n.yaml",
    )
    out = train(cfg, store=ArtifactStore(art), heartbeat_interval_s=60.0)
    assert out["status"] == "interrupted"
    assert out["completed_epoch"] == 1
    assert out["stop_reason"] == "PAUSE"


def test_colab_run_training_forwards_heartbeat_and_stop_hooks(tmp_path: Path) -> None:
    art = tmp_path / "drive"
    sweep = _write_dummy_sweep(tmp_path / "hb_sweep.yaml", epochs=5, models=("hb_m1",))

    hb_calls: list[float] = []
    checks = {"n": 0}

    def _on_hb() -> None:
        hb_calls.append(time.monotonic())

    def _stop_after_two() -> str | None:
        checks["n"] += 1
        # checks 1 & 2 happen before HeartbeatThread starts (queue pre-check & train pre-check);
        # check 3 happens at epoch 1 end while HeartbeatThread is active.
        if checks["n"] == 3:
            time.sleep(0.08)
        if checks["n"] >= 4:
            return "PAUSE"
        return None

    summary = colab_mod.run_training(
        sweep,
        artifact_root=art,
        dataset_version="colab_v1",
        data_yaml="unused.yaml",
        coco_val=tmp_path / "missing_val.json",
        images_root=tmp_path,
        max_hours=1.0,
        heartbeat_interval_s=0.02,
        should_stop=_stop_after_two,
        on_heartbeat=_on_hb,
        check_control_files=True,
    )
    assert summary["stopped_by_control"] == "PAUSE"
    assert summary["runs"][0]["status"] == "interrupted"
    assert len(hb_calls) >= 1


def test_atomic_write_size_verification_and_partial_file_tolerance(tmp_path: Path) -> None:
    # Verified atomic write & copy
    src = tmp_path / "src.bin"
    payload = b"leafbot-verified-bytes" * 256
    atomic_write_bytes(src, payload)
    dst = tmp_path / "dst.bin"
    atomic_copy(src, dst)
    assert dst.stat().st_size == len(payload)
    assert list(tmp_path.glob(".*.tmp")) == []

    # Partial/truncated JSON is tolerated cleanly on the reader side
    partial_json = tmp_path / "partial.json"
    partial_json.write_text('{"status": "running", "ep', encoding="utf-8")
    assert read_json_tolerant(partial_json, retries=1, retry_delay_s=0.0) is None

    # RunStateStore tolerates truncated status.json
    run_dir = tmp_path / "runs" / "train" / "partial_run"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text('{"run_id": "partial_run", "stat', encoding="utf-8")
    state = RunStateStore(run_dir, "partial_run", total_epochs=5).read()
    assert state.status == "pending"

    # DriveJobQueue tolerates truncated runner.json and job json
    q = DriveJobQueue(tmp_path / "drive")
    q.ensure_layout()
    q.store.runner_status_path().write_text('{"state": "runn', encoding="utf-8")
    assert q.read_runner_status() is None
    bad_job = q.store.jobs_dir("pending") / "broken.json"
    bad_job.write_text("{truncated", encoding="utf-8")
    assert q.read_job_tolerant(bad_job) is None


def test_laptop_tracker_reads_drive_synced_folder_windows_paths_and_runner_status(
    tmp_path: Path,
) -> None:
    drive_root = tmp_path / "G_MyDrive_leafbot"
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)

    # Cross-platform path normalization checks (Colab, Windows, WSL)
    p_colab = normalize_cross_platform_path(
        "/content/drive/MyDrive/leafbot/configs/sweeps/s0_first_run.yaml",
        artifact_root=drive_root,
    )
    assert p_colab == drive_root / "configs" / "sweeps" / "s0_first_run.yaml"

    p_win_drive = normalize_cross_platform_path(
        r"G:\My Drive\leafbot\runs\train\r1\run.json",
        artifact_root=drive_root,
    )
    assert "run.json" in str(p_win_drive)

    # Write a queue file with Windows path forms and a run with Colab paths
    (drive_root / "queue").mkdir(parents=True)
    (drive_root / "queue" / "s0_first_run.json").write_text(
        json.dumps(
            {
                "sweep_name": "s0_first_run",
                "sweep_path": r"G:\My Drive\leafbot\sweeps\s0_first_run.yaml",
                "runs": [
                    {
                        "run_id": "yolo26n_112233445566",
                        "status": "running",
                        "epoch": 3,
                        "total_epochs": 15,
                        "config": {
                            "dataset_version": "colab_v1",
                            "data_yaml": r"G:\My Drive\leafbot\data\colab_v1\dataset.yaml",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    good_run = drive_root / "runs" / "train" / "yolo26n_112233445566"
    good_run.mkdir(parents=True)
    (good_run / "status.json").write_text(
        json.dumps(
            {
                "run_id": "yolo26n_112233445566",
                "status": "running",
                "epoch": 3,
                "total_epochs": 15,
                "best_val_map50": 0.74,
                "minutes_per_epoch": 1.5,
                "heartbeat_utc": now.isoformat(),
                "updated_utc": now.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (good_run / "run.json").write_text(
        json.dumps(
            {
                "run_id": "yolo26n_112233445566",
                "model": "yolo26n",
                "imgsz": 640,
                "epochs": 15,
                "dataset_version": "colab_v1",
                "data_yaml": "/content/data_local/colab_v1/yolo/dataset.yaml",
                "timestamp_utc": now.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (good_run / "results.csv").write_text(
        "epoch,time,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,90,0.55,0.34\n"
        "2,180,0.68,0.44\n"
        "3,270,0.74,0.50\n"
        "4,360,0.7",  # truncated line mid-sync
        encoding="utf-8",
    )

    # Add a second run dir with a partial status.json mid-Drive-sync
    partial_run = drive_root / "runs" / "train" / "yolo11n_partial99999"
    partial_run.mkdir(parents=True)
    (partial_run / "status.json").write_text(
        '{"run_id": "yolo11n_partial99999", "ep', encoding="utf-8"
    )

    # Runner status, Drive jobs, and PAUSE control signal
    q = DriveJobQueue(drive_root)
    q.submit_job(DriveJobSpec(job_id="job_pending_1", sweep="configs/sweeps/s0_first_run.yaml"))
    write_control_signal(drive_root, "PAUSE")
    (drive_root / "status").mkdir(parents=True, exist_ok=True)
    (drive_root / "status" / "runner.json").write_text(
        json.dumps(
            {
                "state": "paused",
                "current_job": "job_pending_1",
                "last_poll_utc": now.isoformat(),
                "gpu_name": "Tesla T4",
                "free_vram_mb": 13400.0,
                "total_vram_mb": 15360.0,
                "runner_id": "colab-t4",
                "control_signal": "PAUSE",
            }
        ),
        encoding="utf-8",
    )

    snap = collect_progress(drive_root, now=now, include_system_stats=False)
    assert snap.runner is not None
    assert snap.runner.state == "paused"
    assert snap.runner.gpu_name == "Tesla T4"
    assert snap.runner.free_vram_mb == pytest.approx(13400.0)
    assert snap.drive_jobs is not None
    assert snap.drive_jobs.pending == 1
    assert snap.drive_jobs.control_signal == "PAUSE"
    assert len(snap.runs) == 2

    md = render_progress_markdown(snap)
    assert "Colab Runner" in md
    assert "Tesla T4" in md
    assert "Drive Jobs" in md
    assert "PAUSE" in md

    out_dir = tmp_path / "tracker_out"
    _, outputs, _ = run_tracker_tick(
        drive_root, out_dir=out_dir, now=now, include_system_stats=False
    )
    assert outputs["progress_json"] is not None
    payload = json.loads(outputs["progress_json"].read_text(encoding="utf-8"))
    assert payload["runner"]["gpu_name"] == "Tesla T4"
    assert payload["drive_jobs"]["pending"] == 1
