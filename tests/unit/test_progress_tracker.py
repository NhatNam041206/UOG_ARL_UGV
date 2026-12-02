"""Fast synthetic unit tests for the training progress tracker (`leafbot.train.progress`)."""

from __future__ import annotations

import builtins
import csv
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from leafbot.train.progress import (
    collect_gpu_stats,
    collect_host_ram,
    collect_progress,
    compute_sec_per_epoch,
    dispatch_notifications,
    parse_results_csv,
    run_tracker_tick,
)
from leafbot.train.run_state import TrainRunConfig, compute_run_id

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import track_training  # noqa: E402


def _make_fake_run(
    artifact_root: Path,
    run_id: str,
    *,
    model: str = "yolo26n",
    imgsz: int = 640,
    status: str = "running",
    epoch: int = 2,
    total_epochs: int = 10,
    best_val_map50: float | None = 0.65,
    minutes_per_epoch: float | None = 2.0,
    heartbeat_utc: datetime | None = None,
    updated_utc: datetime | None = None,
    started_utc: datetime | None = None,
    error: str | None = None,
    results_csv_text: str | None = None,
    dataset_version: str = "synth_v1",
) -> Path:
    run_dir = artifact_root / "runs" / "train" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    now = heartbeat_utc or datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
    upd = updated_utc or now
    started = started_utc or (now - timedelta(minutes=10))

    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": status,
                "epoch": epoch,
                "total_epochs": total_epochs,
                "best_val_map50": best_val_map50,
                "minutes_per_epoch": minutes_per_epoch,
                "heartbeat_utc": now.isoformat(),
                "updated_utc": upd.isoformat(),
                "error": error,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model": model,
                "imgsz": imgsz,
                "epochs": total_epochs,
                "dataset_version": dataset_version,
                "timestamp_utc": started.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    if results_csv_text is not None:
        (run_dir / "results.csv").write_text(results_csv_text, encoding="utf-8")
    return run_dir


def test_parse_results_csv_handles_padded_headers_partial_lines_and_resume_reset(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "results.csv"
    # Includes Ultralytics leading spaces, duplicate epoch, resume time reset, and truncated line.
    csv_path.write_text(
        "  epoch,  time, train/box_loss, train/cls_loss, metrics/mAP50(B), metrics/mAP50-95(B)\n"
        "      1, 120.0,          1.400,          2.100,           0.5000,              0.3000\n"
        "      2, 220.0,          1.250,          1.800,           0.6200,              0.3900\n"
        "      2, 225.0,          1.240,          1.790,           0.6250,              0.3950\n"
        "      3, 115.0,          1.100,          1.500,           0.7100,              0.4500\n"
        "      4, 230.0,          1.05\n",
        encoding="utf-8",
    )

    history = parse_results_csv(csv_path)
    assert [m.epoch for m in history] == [1, 2, 3]
    assert history[1].map50 == pytest.approx(0.625)
    assert history[2].map50 == pytest.approx(0.71)
    assert history[2].map50_95 == pytest.approx(0.45)
    assert history[2].box_loss == pytest.approx(1.10)
    assert history[2].cls_loss == pytest.approx(1.50)

    # Deltas: ep1=120, ep2=225-120=105, ep3 (reset)=115 -> mean = 340/3 = 113.333
    spe, src = compute_sec_per_epoch(history)
    assert src == "results_csv_time"
    assert spe == pytest.approx(340.0 / 3.0, abs=0.01)


def test_compute_sec_per_epoch_fallbacks() -> None:
    spe_status, src_status = compute_sec_per_epoch([], status_minutes_per_epoch=2.5)
    assert src_status == "status_json"
    assert spe_status == pytest.approx(150.0)

    t0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 2, 10, 10, 0, tzinfo=UTC)
    spe_ts, src_ts = compute_sec_per_epoch(
        [],
        status_minutes_per_epoch=None,
        run_start_utc=t0,
        last_update_utc=t1,
        completed_epochs=4,
    )
    assert src_ts == "timestamps"
    assert spe_ts == pytest.approx(150.0)


def test_collect_progress_stale_detection_and_sweep_queue_eta(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
    artifact_root = tmp_path / "artifacts"

    sweep_path = tmp_path / "s1.yaml"
    sweep_path.write_text(
        "name: s1_test\n"
        "base:\n"
        "  family: ultralytics\n"
        "  epochs: 10\n"
        "  imgsz: 640\n"
        "  dataset_version: synth_v1\n"
        "  seed: 42\n"
        "runs:\n"
        "  - {model: yolo26n, size: n}\n"
        "  - {model: yolo11n, size: n}\n"
        "  - {model: yolov8n, size: n}\n",
        encoding="utf-8",
    )

    cfg_26 = TrainRunConfig(
        model="yolo26n", size="n", epochs=10, imgsz=640, dataset_version="synth_v1"
    )
    cfg_11 = TrainRunConfig(
        model="yolo11n", size="n", epochs=10, imgsz=640, dataset_version="synth_v1"
    )
    cfg_v8 = TrainRunConfig(
        model="yolov8n", size="n", epochs=10, imgsz=640, dataset_version="synth_v1"
    )
    rid_26 = compute_run_id(cfg_26)
    rid_11 = compute_run_id(cfg_11)
    rid_v8 = compute_run_id(cfg_v8)

    # Run 1: done
    _make_fake_run(
        artifact_root,
        rid_26,
        model="yolo26n",
        status="done",
        epoch=10,
        total_epochs=10,
        best_val_map50=0.81,
        heartbeat_utc=now - timedelta(minutes=60),
        results_csv_text=(
            "epoch,time,train/box_loss,train/cls_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
            "1,60,1.2,1.5,0.60,0.40\n"
            "10,600,0.8,0.7,0.81,0.58\n"
        ),
    )
    # Run 2: running with stale heartbeat (45 min old > 30 min threshold)
    _make_fake_run(
        artifact_root,
        rid_11,
        model="yolo11n",
        status="running",
        epoch=4,
        total_epochs=10,
        best_val_map50=0.70,
        heartbeat_utc=now - timedelta(minutes=45),
        results_csv_text=(
            "epoch,time,train/box_loss,train/cls_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
            "1,60,1.3,1.6,0.55,0.35\n"
            "2,120,1.2,1.4,0.62,0.41\n"
            "3,180,1.1,1.3,0.70,0.48\n"
            "4,240,1.0,1.2,0.68,0.46\n"
        ),
    )
    # Run 3 (rid_v8): not started yet -> synthesized as pending

    snap = collect_progress(
        artifact_root,
        sweeps=[sweep_path],
        now=now,
        stale_after_s=1800.0,
        include_system_stats=False,
    )

    by_id = {r.run_id: r for r in snap.runs}
    assert set(by_id) == {rid_26, rid_11, rid_v8}

    assert by_id[rid_26].status == "done"
    assert by_id[rid_26].stale is False
    assert by_id[rid_26].eta_s == 0.0

    assert by_id[rid_11].status == "stale"
    assert by_id[rid_11].stale is True
    assert by_id[rid_11].heartbeat_age_s == pytest.approx(2700.0)
    assert by_id[rid_11].last_map50 == pytest.approx(0.68)
    assert by_id[rid_11].best_map50 == pytest.approx(0.70)
    assert by_id[rid_11].sec_per_epoch == pytest.approx(60.0)
    assert by_id[rid_11].eta_s == pytest.approx(360.0)  # 6 remaining * 60s

    assert by_id[rid_v8].status == "pending"
    assert by_id[rid_v8].epochs == 10

    # Queue ETA: rid_11 (360s) + rid_v8 (10 * 60s) = 960s
    assert snap.queue.total_runs == 3
    assert snap.queue.done_runs == 1
    assert snap.queue.stale_runs == 1
    assert snap.queue.pending_runs == 1
    assert snap.queue.queue_eta_s == pytest.approx(960.0)
    assert snap.queue.chain_done is False


def test_outputs_atomic_html_csv_and_optional_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
    artifact_root = tmp_path / "artifacts"
    out_dir = tmp_path / "out"

    _make_fake_run(
        artifact_root,
        "yolo26n_aabbccddeeff",
        model="yolo26n",
        status="running",
        epoch=3,
        total_epochs=10,
        heartbeat_utc=now - timedelta(seconds=30),
        results_csv_text=(
            "epoch,time,train/box_loss,train/cls_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
            "1,50,1.4,2.0,0.52,0.31\n"
            "2,100,1.2,1.6,0.64,0.40\n"
            "3,150,1.0,1.3,0.72,0.47\n"
        ),
    )

    _, outputs1, _ = run_tracker_tick(
        artifact_root,
        out_dir=out_dir,
        now=now,
        include_system_stats=False,
    )
    assert outputs1["progress_json"] is not None and outputs1["progress_json"].is_file()
    assert outputs1["progress_md"] is not None and outputs1["progress_md"].is_file()
    assert outputs1["history_csv"] is not None and outputs1["history_csv"].is_file()
    assert outputs1["progress_html"] is not None and outputs1["progress_html"].is_file()

    # Check JSON structure
    payload = json.loads(outputs1["progress_json"].read_text(encoding="utf-8"))
    assert payload["runs"][0]["run_id"] == "yolo26n_aabbccddeeff"
    assert payload["runs"][0]["best_map50"] == pytest.approx(0.72)

    # Check HTML is self-contained, auto-refreshing, contains inline SVGs and run ID, no CDN
    html_text = outputs1["progress_html"].read_text(encoding="utf-8")
    assert 'http-equiv="refresh" content="60"' in html_text
    assert "<svg " in html_text
    assert "yolo26n_aabbccddeeff" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    # Second tick appends another row to history.csv without duplicating header
    run_tracker_tick(
        artifact_root,
        out_dir=out_dir,
        now=now + timedelta(minutes=15),
        include_system_stats=False,
    )
    with (out_dir / "history.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 3  # 1 header + 2 tick rows

    # Verify graceful degradation when matplotlib is unavailable
    real_import = builtins.__import__

    def _no_matplotlib(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("matplotlib disabled for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_matplotlib)
    out_nompl = tmp_path / "out_nompl"
    _, outputs_nompl, _ = run_tracker_tick(
        artifact_root,
        out_dir=out_nompl,
        now=now,
        include_system_stats=False,
    )
    assert outputs_nompl["curves_png"] is None
    assert (out_nompl / "progress.html").is_file()


def test_gpu_and_ram_collectors_never_fail() -> None:
    def _ok_gpu(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "nvidia-smi"
        return subprocess.CompletedProcess(
            cmd, 0, stdout="NVIDIA RTX 3050 Ti, 85, 3100, 4096, 71\n", stderr=""
        )

    gpu = collect_gpu_stats(runner=_ok_gpu)
    assert gpu is not None
    assert gpu.util_pct == pytest.approx(85.0)
    assert gpu.mem_used_mb == pytest.approx(3100.0)
    assert gpu.mem_total_mb == pytest.approx(4096.0)
    assert gpu.temp_c == pytest.approx(71.0)

    def _missing_cmd(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("not installed")

    assert collect_gpu_stats(runner=_missing_cmd) is None

    def _ok_meminfo(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="MemTotal: 10240000 kB\nMemFree: 1024000 kB\nMemAvailable: 5120000 kB\n",
            stderr="",
        )

    ram = collect_host_ram(
        artifact_root=r"\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts",
        runner=_ok_meminfo,
    )
    assert ram is not None
    assert ram.total_mb > 0
    assert ram.available_mb > 0


def test_notifications_dedup_heartbeat_events_and_failure_resilience(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
    artifact_root = tmp_path / "artifacts"
    state_path = tmp_path / "tracker_state.json"

    sweep_path = tmp_path / "s1.yaml"
    sweep_path.write_text(
        "name: s1_notify\n"
        "base:\n"
        "  family: ultralytics\n"
        "  epochs: 5\n"
        "  imgsz: 640\n"
        "  dataset_version: synth_v1\n"
        "runs:\n"
        "  - {model: yolo26n, size: n}\n"
        "  - {model: yolo11n, size: n}\n",
        encoding="utf-8",
    )
    rid1 = compute_run_id(
        TrainRunConfig(model="yolo26n", size="n", epochs=5, imgsz=640, dataset_version="synth_v1")
    )
    rid2 = compute_run_id(
        TrainRunConfig(model="yolo11n", size="n", epochs=5, imgsz=640, dataset_version="synth_v1")
    )

    _make_fake_run(
        artifact_root,
        rid1,
        model="yolo26n",
        status="running",
        epoch=2,
        total_epochs=5,
        best_val_map50=0.61,
        heartbeat_utc=now - timedelta(seconds=30),
    )
    _make_fake_run(
        artifact_root,
        rid2,
        model="yolo11n",
        status="failed",
        epoch=0,
        total_epochs=5,
        best_val_map50=None,
        heartbeat_utc=now - timedelta(minutes=5),
        error="CUDA OOM",
    )

    calls: list[list[str]] = []

    def _recording_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    snap = collect_progress(artifact_root, sweeps=[sweep_path], now=now, include_system_stats=False)

    # Tick 1: emits run_failed event + initial TRAIN_PROGRESS
    sent1 = dispatch_notifications(
        snap, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert f"TRAIN_EVENT run_failed {rid2}" in sent1
    assert any(m.startswith("TRAIN_PROGRESS ") for m in sent1)
    assert calls[0][:4] == ["herdr", "agent", "prompt", "w3:p4"]

    # Ticks 2, 3, 4 with no changes: nothing sent (events deduplicated, progress suppressed)
    for _ in range(3):
        assert (
            dispatch_notifications(
                snap, target="w3:p4", state_path=state_path, runner=_recording_runner
            )
            == []
        )

    # Tick 5 (4th unchanged tick): sends 1 heartbeat TRAIN_PROGRESS line, no duplicate run_failed
    sent5 = dispatch_notifications(
        snap, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert len(sent5) == 1
    assert sent5[0].startswith("TRAIN_PROGRESS ")

    # Now both runs finish -> emits run_done for both + chain_done
    _make_fake_run(
        artifact_root,
        rid1,
        model="yolo26n",
        status="done",
        epoch=5,
        total_epochs=5,
        best_val_map50=0.84,
        heartbeat_utc=now,
    )
    _make_fake_run(
        artifact_root,
        rid2,
        model="yolo11n",
        status="done",
        epoch=5,
        total_epochs=5,
        best_val_map50=0.80,
        heartbeat_utc=now,
    )
    snap_done = collect_progress(
        artifact_root, sweeps=[sweep_path], now=now, include_system_stats=False
    )
    assert snap_done.queue.chain_done is True

    # Simulate herdr failure first: must not raise and must NOT mark events as sent.
    def _failing_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout_s)

    assert (
        dispatch_notifications(
            snap_done, target="w3:p4", state_path=state_path, runner=_failing_runner
        )
        == []
    )

    # Next tick when herdr recovers: sends run_done (x2), chain_done, and TRAIN_PROGRESS once
    sent_done = dispatch_notifications(
        snap_done, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert f"TRAIN_EVENT run_done {rid1} best_map50=0.8400" in sent_done
    assert f"TRAIN_EVENT run_done {rid2} best_map50=0.8000" in sent_done
    assert "TRAIN_EVENT chain_done" in sent_done

    # Restart / re-run with same state file: none of the events repeat
    sent_again = dispatch_notifications(
        snap_done, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert sent_again == []

    # Stale run emits TRAIN_EVENT stale <run_id> once
    _make_fake_run(
        artifact_root,
        "yolo26n_stale0000001",
        model="yolo26n",
        status="running",
        epoch=3,
        total_epochs=10,
        heartbeat_utc=now - timedelta(minutes=45),
    )
    snap_stale = collect_progress(
        artifact_root,
        sweeps=[sweep_path],
        now=now,
        stale_after_s=1800.0,
        include_system_stats=False,
    )
    sent_stale = dispatch_notifications(
        snap_stale, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert "TRAIN_EVENT stale yolo26n_stale0000001" in sent_stale
    sent_stale_again = dispatch_notifications(
        snap_stale, target="w3:p4", state_path=state_path, runner=_recording_runner
    )
    assert sent_stale_again == []


def test_tracker_loop_survives_tick_error_and_respects_max_ticks(tmp_path: Path) -> None:
    attempts = 0
    sleeps: list[float] = []
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
    artifact_root = tmp_path / "artifacts"
    out_dir = tmp_path / "out"
    _make_fake_run(artifact_root, "yolo26n_112233445566", heartbeat_utc=now)

    def _flaky_tick(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient UNC read error")
        return run_tracker_tick(artifact_root, out_dir=out_dir, now=now, include_system_stats=False)

    rc = track_training.run_tracker_loop(
        artifact_root=artifact_root,
        out_dir=out_dir,
        interval_s=900.0,
        max_ticks=2,
        sleep_fn=sleeps.append,
        tick_fn=_flaky_tick,
    )
    assert rc == 0
    assert attempts == 2
    assert sleeps == [900.0]
    assert (out_dir / "progress.json").is_file()
