"""Unit tests for scripts/summarize_snapshots.py against the merged Lab snapshot format."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import summarize_snapshots as ss  # noqa: E402


def _write_snapshot(
    root: Path,
    snap_id: str,
    *,
    tags: list[str] | None = None,
    leaf_missed: bool = False,
    exported_negative: bool = False,
    scores: list[float] | None = None,
) -> None:
    snap_dir = root / snap_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": snap_id,
        "tags": tags or [],
        "leaf_missed": leaf_missed,
        "exported_negative": exported_negative,
        "detections": [{"score_cal": s} for s in (scores or [])],
    }
    (snap_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_summarize_snapshots_below_min_frames_reports_not_measured(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, "s1", exported_negative=True, scores=[0.25, 0.30])
    _write_snapshot(tmp_path, "s2", leaf_missed=True, scores=[0.70])
    _write_snapshot(tmp_path, "s3", scores=[0.85])

    out = ss.summarize_snapshots_dir(tmp_path, min_frames=20)
    assert out["frame_counts"] == {"no-leaf": 1, "leaf-missed": 1, "leaf": 1}
    assert out["operating_point"]["status"] == "not measured"
    assert out["score_cal_distribution"]["no-leaf"]["max"] == 0.30
    assert out["score_cal_distribution"]["leaf"]["median"] == 0.85


def test_summarize_snapshots_proposes_threshold_when_enough_samples(tmp_path: Path) -> None:
    for i in range(25):
        _write_snapshot(
            tmp_path,
            f"neg_{i:02d}",
            tags=["no-leaf"],
            scores=[0.10 + 0.01 * i],  # 0.10 .. 0.34
        )
        _write_snapshot(
            tmp_path,
            f"pos_{i:02d}",
            scores=[0.60 + 0.01 * i],  # 0.60 .. 0.84
        )

    out = ss.summarize_snapshots_dir(tmp_path, min_frames=20)
    prop = out["operating_point"]
    assert prop["status"] == "proposed"
    assert 0.34 < prop["accept_threshold"] <= 0.60
    assert prop["enter_score"] >= prop["stay_score"]
    assert prop["leaf_box_recall"] == 1.0
    assert prop["no_leaf_box_reject_rate"] == 1.0
