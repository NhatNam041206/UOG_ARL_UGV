"""Unit tests for P2.6 exporters/push, P2.7 prelabel, P2.8 local flow, and `leafbot data` CLI."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pytest
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data._io import verify_sha256sums
from leafbot.data.coco_utils import load_coco, validate_canonical_coco
from leafbot.data.export_coco import (
    export_coco_to_mmdet,
    export_coco_to_rfdetr,
    import_coco_export,
    push_dataset_export,
)
from leafbot.data.export_yolo import export_coco_to_yolo, import_yolo_to_coco
from leafbot.data.local_flow import finalize_local_dataset, prepare_local_session
from leafbot.data.manifest import ManifestRow, save_manifest
from leafbot.data.prelabel import prelabel_images, validate_label_studio_tasks
from leafbot.sources.recorder import record_source
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import generate_synthetic_dataset, generate_synthetic_video

runner = CliRunner()


def _boxes_by_basename(coco: dict) -> dict[str, list[list[float]]]:
    id_to_name = {int(im["id"]): Path(str(im["file_name"])).name for im in coco["images"]}
    grouped: dict[str, list[list[float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        grouped[id_to_name[int(ann["image_id"])]].append([float(v) for v in ann["bbox"]])
    for name in grouped:
        grouped[name].sort()
    return dict(grouped)


def test_export_round_trip_yolo_rfdetr_mmdet_and_push(tmp_path: Path) -> None:
    """P2.6: Export -> re-import matches within 1 px; negatives empty; push writes SHA256SUMS."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth",
        seed=21,
        num_train=4,
        num_val=2,
        num_negatives=2,
    )
    orig_coco = load_coco(synth.coco_train)
    orig_boxes = _boxes_by_basename(orig_coco)

    bundle = tmp_path / "exports"
    # 1) YOLO export + round-trip
    yolo_res = export_coco_to_yolo(
        synth.coco_train,
        synth.root / "images",
        bundle / "yolo",
        split_name="train",
        negative_images=synth.negative_images,
    )
    assert yolo_res.num_images == 4
    assert yolo_res.num_negatives == 2
    assert yolo_res.dataset_yaml.is_file()

    # Negatives must have empty 0-byte label files
    neg_labels = sorted((bundle / "yolo" / "labels" / "train").glob("neg__*.txt"))
    assert len(neg_labels) == 2
    assert all(p.stat().st_size == 0 for p in neg_labels)

    reimported_yolo = import_yolo_to_coco(bundle / "yolo", split_name="train")
    assert validate_canonical_coco(reimported_yolo) == []
    yolo_boxes = _boxes_by_basename(reimported_yolo)
    for orig_name, expected_list in orig_boxes.items():
        # YOLO flattened name ends with __<orig_name>
        matched_key = next(k for k in yolo_boxes if k.endswith(orig_name))
        actual_list = yolo_boxes[matched_key]
        assert len(actual_list) == len(expected_list)
        for exp_box, act_box in zip(expected_list, actual_list, strict=True):
            assert all(abs(e - a) <= 1.0 for e, a in zip(exp_box, act_box, strict=True))

    # 2) RF-DETR export + round-trip
    rf_res = export_coco_to_rfdetr(
        synth.coco_train,
        synth.root / "images",
        bundle / "rfdetr",
        split_name="train",
        negative_images=synth.negative_images,
    )
    assert rf_res.annotations_json.is_file()
    reimported_rf = import_coco_export(bundle / "rfdetr", fmt="rfdetr", split_name="train")
    assert len(reimported_rf["images"]) == 6  # 4 positive + 2 negatives
    rf_boxes = _boxes_by_basename(reimported_rf)
    for orig_name, expected_list in orig_boxes.items():
        matched_key = next(k for k in rf_boxes if k.endswith(orig_name))
        for exp_box, act_box in zip(expected_list, rf_boxes[matched_key], strict=True):
            assert all(abs(e - a) <= 1.0 for e, a in zip(exp_box, act_box, strict=True))

    # 3) MMDetection export + round-trip + max_long_side resize check
    mm_res = export_coco_to_mmdet(
        synth.coco_train,
        synth.root / "images",
        bundle / "mmdet",
        split_name="train",
        negative_images=synth.negative_images,
        max_long_side=320,
    )
    assert mm_res.annotations_json.is_file()
    reimported_mm = import_coco_export(bundle / "mmdet", fmt="mmdet", split_name="train")
    assert all(max(im["width"], im["height"]) <= 320 for im in reimported_mm["images"])

    # 4) Push to ARTIFACT_ROOT/data/exports/<version>/ with SHA256SUMS
    artifact_root = tmp_path / "drive"
    push_res = push_dataset_export(bundle, "leaf_synth_v1", artifact_root=artifact_root)
    assert push_res.verified is True
    assert len(push_res.archives) == 3  # yolo, rfdetr, mmdet
    ok, errs = verify_sha256sums(push_res.sha256sums, base_dir=push_res.export_root)
    assert ok, errs
    for arc in push_res.archives:
        with zipfile.ZipFile(arc, "r") as zf:
            assert len(zf.namelist()) > 0


def test_prelabel_cvat_and_label_studio_outputs(tmp_path: Path) -> None:
    """P2.7: Pre-labeling writes valid CVAT COCO JSON & Label Studio tasks (none + exg refine)."""
    synth = generate_synthetic_dataset(tmp_path / "synth", seed=33, num_train=2, num_val=2)

    res_none = prelabel_images(
        synth.val_folder,
        tmp_path / "pre_none",
        backend="detector",
        detector_name="dummy",
        conf=0.25,
        refine="none",
        output_format="both",
    )
    assert res_none.num_images == 2
    assert res_none.num_predictions == 4  # dummy emits 2 boxes per frame >= 0.25
    assert res_none.coco_path is not None and res_none.label_studio_path is not None

    coco = load_coco(res_none.coco_path)
    assert validate_canonical_coco(coco) == []

    tasks = json.loads(res_none.label_studio_path.read_text(encoding="utf-8"))
    assert validate_label_studio_tasks(tasks) == []
    assert len(tasks) == 2

    # With ExG refinement -> produces polygon masks as well
    res_exg = prelabel_images(
        synth.val_folder,
        tmp_path / "pre_exg",
        backend="detector",
        detector_name="dummy",
        conf=0.25,
        refine="exg",
        output_format="both",
    )
    assert res_exg.coco_path is not None
    coco_exg = load_coco(res_exg.coco_path)
    assert validate_canonical_coco(coco_exg) == []
    assert any("segmentation" in ann for ann in coco_exg["annotations"])

    # SAM without installed SAM weights raises a helpful RuntimeError
    with pytest.raises(RuntimeError, match="SAM"):
        prelabel_images(synth.val_folder, tmp_path / "pre_sam", refine="sam")


def test_local_data_flow_end_to_end_under_artifact_root(tmp_path: Path) -> None:
    """P2.8: Recorder -> sample -> dedup -> prelabel -> finalize stays strictly in ARTIFACT_ROOT."""
    artifact_root = tmp_path / "drive_leafbot"
    clip = generate_synthetic_video(tmp_path / "field.mp4", seed=55, num_frames=40, fps=10.0)

    # 1. Laptop recorder writes directly under $ARTIFACT_ROOT/recordings/s01
    rec_dir = artifact_root / "recordings" / "s01"
    record_source(VideoSource(VideoSourceConfig(path=str(clip), max_frames=40)), rec_dir)

    # 2. Prepare session (sample + dedup + prelabel + manifest template)
    prep = prepare_local_session(
        session_id="s01",
        dataset_name="leaf_local",
        artifact_root=artifact_root,
        target_fps=2.0,
        max_hamming=2,  # small cutoff so multiple drifting synthetic frames are kept
        detector_name="dummy",
    )
    assert len(prep.sampled.frames) == 8
    assert len(prep.dedup.kept) >= 3
    assert prep.prelabel.coco_path is not None and prep.prelabel.coco_path.is_file()
    assert prep.prelabel.label_studio_path is not None and prep.prelabel.label_studio_path.is_file()
    assert prep.manifest_template.is_file()

    # 3. Simulate labelers completing manifest.csv with distinct plant_ids & sessions
    kept_imgs = sorted(prep.kept_dir.glob("*.jpg"))
    completed_rows = [
        ManifestRow(
            image=img.name,
            plant_id=f"plant_{idx:02d}",
            session_id=f"s0{(idx % 3) + 1}",
            lighting="sun",
            occlusion="low",
            background="soil",
            labeler="labeler_1",
            label_version="v1",
        )
        for idx, img in enumerate(kept_imgs)
    ]
    manifest_path = save_manifest(completed_rows, prep.staging_root / "manifest_completed.csv")

    # 4. Finalize: canonical COCO -> leakage-free splits -> YOLO/RF-DETR/MMDet -> INVENTORY -> push
    fin = finalize_local_dataset(
        dataset_name="leaf_local",
        dataset_version="leaf_local_v1",
        coco_json=prep.prelabel.coco_path,
        manifest_csv=manifest_path,
        images_dir=prep.kept_dir,
        artifact_root=artifact_root,
        seed=42,
    )
    assert fin.canonical_coco.is_file()
    assert fin.inventory_md.is_file()
    assert fin.push.verified is True
    assert (fin.push.export_root / "SHA256SUMS").is_file()
    assert len(fin.push.archives) == 4  # coco, yolo, rfdetr, mmdet


def test_cli_data_subcommands(tmp_path: Path) -> None:
    """`leafbot data` CLI subcommands execute cleanly via Typer CliRunner."""
    res_help = runner.invoke(app, ["data", "--help"])
    assert res_help.exit_code == 0
    for cmd in ("download", "convert", "stats", "sample", "dedup", "split", "export", "push"):
        assert cmd in res_help.output

    res_list = runner.invoke(app, ["data", "download", "--list"])
    assert res_list.exit_code == 0
    assert "plantdoc" in res_list.output

    synth = generate_synthetic_dataset(tmp_path / "synth", seed=9, num_train=3, num_val=2)
    inv_out = tmp_path / "INVENTORY.md"
    res_stats = runner.invoke(
        app,
        ["data", "stats", "--coco", f"train={synth.coco_train}", "--out", str(inv_out)],
    )
    assert res_stats.exit_code == 0, res_stats.output
    assert inv_out.is_file()

    exp_dir = tmp_path / "cli_export"
    res_exp = runner.invoke(
        app,
        [
            "data",
            "export",
            "--coco",
            str(synth.coco_train),
            "--images",
            str(synth.root / "images"),
            "--out",
            str(exp_dir),
            "--format",
            "all",
            "--split",
            "train",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output

    res_push = runner.invoke(
        app,
        [
            "data",
            "push",
            "--src",
            str(exp_dir),
            "--version",
            "cli_v1",
            "--artifact-root",
            str(tmp_path / "drive"),
        ],
    )
    assert res_push.exit_code == 0, res_push.output
    assert "verified=True" in res_push.output

    guide_out = tmp_path / "guide"
    res_guide = runner.invoke(app, ["data", "render-guide-examples", "--out", str(guide_out)])
    assert res_guide.exit_code == 0, res_guide.output
    assert len(list(guide_out.glob("*.png"))) == 3
