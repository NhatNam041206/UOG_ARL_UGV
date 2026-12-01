"""Unit tests for run identity, status transitions, heartbeat, and checkpoint sync (P4.2-P4.3)."""

from __future__ import annotations

import csv
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text
from leafbot.train.checkpoint_sync import CheckpointSyncer, deduplicate_results_csv
from leafbot.train.run_state import (
    HeartbeatThread,
    RunStateStore,
    TrainRunConfig,
    compute_run_id,
)


def test_compute_run_id_is_deterministic_and_ignores_local_paths() -> None:
    cfg_a = TrainRunConfig(
        family="ultralytics",
        model="yolo26n",
        size="n",
        imgsz=640,
        epochs=50,
        dataset_version="v1",
        data_yaml="/content/ds_a/yolo.yaml",
        device="0",
        workers=2,
    )
    cfg_b = cfg_a.model_copy(
        update={"data_yaml": "/tmp/ds_b/yolo.yaml", "device": "cpu", "workers": 0}
    )
    cfg_c = cfg_a.model_copy(update={"imgsz": 512})

    id_a = compute_run_id(cfg_a)
    id_b = compute_run_id(cfg_b)
    id_c = compute_run_id(cfg_c)

    assert id_a == id_b
    assert id_a.startswith("yolo26n_")
    assert id_a != id_c


def test_run_state_all_transitions_and_stale_heartbeat(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "train" / "run_abc"
    store = RunStateStore(run_dir, run_id="run_abc", total_epochs=10)

    # Initial absent file reads as pending
    s0 = store.read()
    assert s0.status == "pending"
    assert s0.epoch == 0

    # pending -> running
    s1 = store.transition("running", epoch=0)
    assert s1.status == "running"
    assert s1.heartbeat_utc is not None

    # running -> interrupted
    s2 = store.transition("interrupted", epoch=3, best_val_map50=0.61)
    assert s2.status == "interrupted"
    assert s2.epoch == 3
    assert s2.best_val_map50 == pytest.approx(0.61)

    # interrupted -> running -> failed -> running -> done
    s3 = store.transition("running", epoch=3)
    assert s3.status == "running"
    s4 = store.transition("failed", error="CUDA OOM")
    assert s4.status == "failed"
    assert s4.error == "CUDA OOM"
    s5 = store.transition("running", error=None)
    assert s5.status == "running"
    s6 = store.transition("done", epoch=10, best_val_map50=0.88)
    assert s6.status == "done"
    assert s6.updated_utc is not None

    # Stale heartbeat (> 30 minutes while status == running) is read as interrupted
    stale_run = tmp_path / "runs" / "train" / "run_stale"
    stale_store = RunStateStore(stale_run, run_id="run_stale", total_epochs=10)
    stale_store.transition("running", epoch=4)
    old_now = datetime.now(UTC)
    future_now = old_now + timedelta(minutes=31)
    assert stale_store.read(now=old_now).status == "running"
    assert stale_store.read(now=future_now).status == "interrupted"


def test_heartbeat_thread_refreshes_timestamp(tmp_path: Path) -> None:
    run_dir = tmp_path / "hb_run"
    store = RunStateStore(run_dir, run_id="hb_run", total_epochs=5)
    initial = store.transition("running", epoch=1)
    with HeartbeatThread(store, interval_s=0.05):
        time.sleep(0.15)
    after = store.read()
    assert after.heartbeat_utc >= initial.heartbeat_utc


def test_checkpoint_syncer_three_epochs_and_snapshot_pruning(tmp_path: Path) -> None:
    """After 3 epochs, Drive has last.pt, best.pt, results.csv (3 rows), status.json, snapshots."""
    store = ArtifactStore(tmp_path / "drive")
    run_id = "yolo26n_test123"
    state_store = RunStateStore(store.train_run_dir(run_id), run_id=run_id, total_epochs=5)
    state_store.transition("running")

    syncer = CheckpointSyncer(store, run_id, state_store, snapshot_every=1, keep_snapshots=3)
    local_dir = tmp_path / "local"
    local_dir.mkdir()

    rows = ["epoch,metrics/mAP50(B)"]
    for ep in range(1, 6):
        local_last = local_dir / "last.pt"
        local_best = local_dir / "best.pt"
        local_csv = local_dir / "results.csv"
        atomic_write_bytes(local_last, f"CKPT:{ep}".encode())
        atomic_write_bytes(local_best, f"BEST:{ep}".encode())
        rows.append(f"{ep},{0.5 + 0.05 * ep:.4f}")
        atomic_write_text(local_csv, "\n".join(rows) + "\n")
        syncer.sync_epoch(
            ep,
            local_last=local_last,
            local_best=local_best,
            local_results_csv=local_csv,
            best_val_map50=0.5 + 0.05 * ep,
            minutes_per_epoch=0.25,
        )
        if ep == 3:
            assert syncer.last_pt.is_file()
            assert syncer.best_pt.is_file()
            assert syncer.results_csv.is_file()
            assert state_store.status_path.is_file()
            with syncer.results_csv.open("r", encoding="utf-8", newline="") as fh:
                csv_lines = list(csv.reader(fh))
            assert len(csv_lines) == 4  # header + 3 rows

    # Only the 3 newest snapshots remain (epochs 3, 4, 5)
    snaps = [p.name for _, p in syncer.list_snapshots()]
    assert snaps == ["epoch_003.pt", "epoch_004.pt", "epoch_005.pt"]


def test_corrupted_last_pt_falls_back_to_newest_snapshot_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = ArtifactStore(tmp_path / "drive")
    run_id = "fallback_run"
    state_store = RunStateStore(store.train_run_dir(run_id), run_id=run_id, total_epochs=5)
    syncer = CheckpointSyncer(store, run_id, state_store, snapshot_every=1, keep_snapshots=3)

    atomic_write_bytes(syncer.ckpt_dir / "epoch_001.pt", b"VALID:1")
    atomic_write_bytes(syncer.ckpt_dir / "epoch_002.pt", b"VALID:2")
    atomic_write_bytes(syncer.last_pt, b"CORRUPTED_GARBAGE")

    def validator(p: Path) -> bool:
        return p.is_file() and p.read_bytes().startswith(b"VALID:")

    with caplog.at_level(logging.WARNING):
        chosen, source = syncer.find_resumable_checkpoint(validator=validator)

    assert chosen is not None
    assert chosen.name == "epoch_002.pt"
    assert source == "fallback:epoch_002.pt"
    assert any("Corrupted checkpoint" in rec.message for rec in caplog.records)
    assert any("Falling back to snapshot epoch_002.pt" in rec.message for rec in caplog.records)


def test_deduplicate_results_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,mAP50\n1,0.50\n2,0.60\n2,0.62\n3,0.70\n",
        encoding="utf-8",
    )
    count = deduplicate_results_csv(csv_path)
    assert count == 3
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines == ["epoch,mAP50", "1,0.50", "2,0.62", "3,0.70"]
