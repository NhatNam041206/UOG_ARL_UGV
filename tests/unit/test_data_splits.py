"""Unit tests for P2.5 manifest validation and leakage-free plant/session/dedup splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from leafbot.data.manifest import ManifestRow, load_manifest, save_manifest, validate_manifest
from leafbot.data.splits import (
    SplitLeakageError,
    assert_no_split_leakage,
    check_split_leakage,
    make_splits,
    verify_splits_dir,
)


def _build_synthetic_manifest_rows(
    num_plants: int = 30, num_sessions: int = 4
) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    lighting_opts = ("sun", "shade", "overcast")
    occ_opts = ("low", "medium", "high")
    bg_opts = ("soil", "mulch", "weeds")

    for p_idx in range(num_plants):
        sess = f"s{(p_idx % num_sessions) + 1:02d}"
        plant = f"plant_{p_idx:03d}"
        for frame_k in range(3):
            rows.append(
                ManifestRow(
                    image=f"{sess}/{plant}_f{frame_k:02d}.jpg",
                    plant_id=plant,
                    session_id=sess,
                    lighting=lighting_opts[p_idx % len(lighting_opts)],
                    occlusion=occ_opts[frame_k % len(occ_opts)],
                    background=bg_opts[p_idx % len(bg_opts)],
                    labeler="annotator_a",
                    label_version="v1",
                    dedup_group=f"grp_{p_idx:03d}_{frame_k // 2}",
                    is_negative=False,
                )
            )

    # Add 5 negative frames
    for neg_idx in range(5):
        rows.append(
            ManifestRow(
                image=f"neg/soil_{neg_idx:02d}.jpg",
                plant_id=f"neg_{neg_idx:02d}",
                session_id="s_neg",
                lighting="sun",
                occlusion="none",
                background="soil",
                labeler="annotator_a",
                label_version="v1",
                is_negative=True,
            )
        )
    return rows


def test_manifest_round_trip_and_validation(tmp_path: Path) -> None:
    """Manifest CSV saves, reloads cleanly, and rejects invalid tags or duplicates."""
    rows = _build_synthetic_manifest_rows(num_plants=4, num_sessions=2)
    csv_path = save_manifest(rows, tmp_path / "manifest.csv")
    reloaded = load_manifest(csv_path)
    assert len(reloaded) == len(rows)
    assert validate_manifest(reloaded) == []

    # Duplicate image is reported
    dup_errors = validate_manifest([reloaded[0], reloaded[0]])
    assert len(dup_errors) == 1

    # Invalid lighting tag raises ValueError
    with pytest.raises(ValueError, match="Invalid lighting"):
        ManifestRow(
            image="s01/bad.jpg",
            plant_id="p1",
            session_id="s01",
            lighting="disco_strobe",
            occlusion="low",
            background="soil",
            labeler="a",
            label_version="v1",
        )


def test_make_splits_zero_leakage_and_held_out_session(tmp_path: Path) -> None:
    """P2.5: 70/10/20 split keeps plants & dedup groups unsplit and holds out unseen session."""
    rows = _build_synthetic_manifest_rows(num_plants=30, num_sessions=4)
    manifest_csv = save_manifest(rows, tmp_path / "manifest.csv")
    splits_dir = tmp_path / "splits"

    res1 = make_splits(rows, ratios=(0.7, 0.1, 0.2), seed=42, out_dir=splits_dir)
    res2 = make_splits(rows, ratios=(0.7, 0.1, 0.2), seed=42)
    assert res1.train == res2.train
    assert res1.val == res2.val
    assert res1.test == res2.test
    assert len(res1.train) + len(res1.val) + len(res1.test) == 90
    assert len(res1.negatives) == 5
    assert len(res1.train) > len(res1.test) >= len(res1.val) > 0

    # Verify held-out session exists in test (never seen in train)
    row_by_img = {r.image: r for r in rows}
    train_sessions = {row_by_img[im].session_id for im in res1.train}
    test_sessions = {row_by_img[im].session_id for im in res1.test}
    assert len(test_sessions - train_sessions) >= 1

    # Verify SHA256SUMS + zero leakage via verify_splits_dir
    ok, errors = verify_splits_dir(splits_dir, manifest_csv)
    assert ok, errors

    # Tampering with train.txt must fail verification
    train_file = splits_dir / "train.txt"
    train_file.write_text(
        train_file.read_text(encoding="utf-8") + "tampered.jpg\n", encoding="utf-8"
    )
    ok_bad, bad_errors = verify_splits_dir(splits_dir, manifest_csv)
    assert not ok_bad
    assert any("Checksum mismatch" in e for e in bad_errors)


def test_leakage_detector_fails_on_plant_and_dedup_violations() -> None:
    """P2.5 leakage test: any plant_id or dedup_group across two splits raises SplitLeakageError."""
    rows = [
        ManifestRow(
            image="s01/a.jpg",
            plant_id="plant_A",
            session_id="s01",
            lighting="sun",
            occlusion="low",
            background="soil",
            labeler="x",
            label_version="v1",
            dedup_group="grp_1",
        ),
        ManifestRow(
            image="s01/b.jpg",
            plant_id="plant_A",
            session_id="s01",
            lighting="sun",
            occlusion="low",
            background="soil",
            labeler="x",
            label_version="v1",
            dedup_group="grp_2",
        ),
        ManifestRow(
            image="s02/c.jpg",
            plant_id="plant_B",
            session_id="s02",
            lighting="shade",
            occlusion="low",
            background="soil",
            labeler="x",
            label_version="v1",
            dedup_group="grp_1",  # Shares dedup group with plant_A!
        ),
        ManifestRow(
            image="s03/d.jpg",
            plant_id="plant_C",
            session_id="s03",
            lighting="overcast",
            occlusion="medium",
            background="mulch",
            labeler="x",
            label_version="v1",
            dedup_group="grp_3",
        ),
    ]

    # Case 1: same plant_id split across train and val -> MUST fail
    with pytest.raises(SplitLeakageError, match="Plant leakage"):
        assert_no_split_leakage(
            {"train": ["s01/a.jpg"], "val": ["s01/b.jpg"], "test": ["s03/d.jpg"]},
            rows,
        )

    # Case 2: same dedup_group split across train and test -> MUST fail
    violations = check_split_leakage(
        {"train": ["s01/a.jpg", "s01/b.jpg"], "val": ["s03/d.jpg"], "test": ["s02/c.jpg"]},
        rows,
    )
    assert any("Dedup-group leakage" in v for v in violations)

    # Case 3: make_splits must keep plant_A and plant_B (connected by grp_1) in the same split
    res = make_splits(rows, ratios=(0.5, 0.25, 0.25), seed=42)
    assert check_split_leakage({"train": res.train, "val": res.val, "test": res.test}, rows) == []
