"""Unit tests for `leafbot.data.colab` (the glue the Colab notebook calls) on synthetic data."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from leafbot.data import colab as colab_mod
from leafbot.data.colab import (
    dataset_table_markdown,
    generate_demo_datasets,
    list_card_names,
    locate_dataset,
    make_colab_constraints,
    prepare_training_data,
    resolve_sweep,
    results_zip,
    run_cli,
    setup_artifact_root,
    training_dataset_names,
    unpack_bundle,
    verify_bundle_sha,
)

REPO = Path(__file__).resolve().parents[2]
CARDS = REPO / "datasets"


def test_colab_constraints_drop_torch_numpy_opencv_and_windows_only(tmp_path: Path) -> None:
    src = tmp_path / "constraints.txt"
    src.write_text(
        "# header\n"
        "torch==2.9.1\n"
        "torchvision==0.24.1\n"
        "numpy==1.26.4\n"
        "opencv-python==4.10.0.82\n"
        "colorama==0.4.6\n"
        "pytest==9.0.2\n"
        "pydantic==2.11.4\n",
        encoding="utf-8",
    )
    dst = tmp_path / "constraints_colab.txt"
    info = make_colab_constraints(src, dst)
    text = dst.read_text(encoding="utf-8")
    assert info["dropped"] == ["colorama", "numpy", "opencv-python", "torch", "torchvision"]
    assert "pytest==9.0.2" in text and "pydantic==2.11.4" in text
    assert "torch==" not in text and "numpy==" not in text and "opencv-python==" not in text
    assert info["kept"] == 2


def test_repo_constraints_file_is_filtered_cleanly(tmp_path: Path) -> None:
    dst = tmp_path / "constraints_colab.txt"
    info = make_colab_constraints(REPO / "constraints.txt", dst)
    assert {"torch", "numpy", "opencv-python", "colorama"} <= set(info["dropped"])
    body = dst.read_text(encoding="utf-8")
    assert "\ntorch==" not in body and "\nnumpy==" not in body


def _zip_repo(zip_path: Path, files: dict[str, str]) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)


def test_verify_bundle_sha_matches_and_detects_mismatch(tmp_path: Path) -> None:
    zip_path = tmp_path / "leafbot-colab.zip"
    _zip_repo(zip_path, {"leafbot-vision/pyproject.toml": "x"})
    assert verify_bundle_sha(zip_path) == "not checked: no SHA256SUMS next to the zip"
    import hashlib

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  leafbot-colab.zip\n", encoding="utf-8")
    assert verify_bundle_sha(zip_path) == "verified against SHA256SUMS"
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  leafbot-colab.zip\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_sha(zip_path)


def test_unpack_bundle_extracts_and_refuses_zip_slip(tmp_path: Path) -> None:
    zip_path = tmp_path / "leafbot-colab.zip"
    _zip_repo(zip_path, {"leafbot-vision/pyproject.toml": "[project]\n"})
    info = unpack_bundle(zip_path, tmp_path / "content")
    assert Path(info["repo"]).name == "leafbot-vision"
    assert (tmp_path / "content" / "leafbot-vision" / "pyproject.toml").is_file()

    evil = tmp_path / "evil.zip"
    _zip_repo(evil, {"../escape.txt": "x", "leafbot-vision/pyproject.toml": "x"})
    with pytest.raises(ValueError, match="leaves"):
        unpack_bundle(evil, tmp_path / "content2")
    assert not (tmp_path / "escape.txt").exists()


def test_setup_artifact_root_requires_drive_and_gpu_no_silent_fallback(tmp_path: Path) -> None:
    drive_dir = tmp_path / "drive_leafbot"
    fallback = tmp_path / "leafbot_artifacts"

    # use_drive=False must raise a hard error and never fall back to local disk
    with pytest.raises(RuntimeError, match="Google Drive is required"):
        setup_artifact_root(False, str(drive_dir), str(fallback), off_colab=True)
    assert not fallback.exists()

    # Missing GPU must raise a hard error
    with pytest.raises(RuntimeError, match="Colab GPU is required"):
        setup_artifact_root(
            True,
            str(drive_dir),
            str(fallback),
            off_colab=True,
            require_gpu=True,
            cuda_check=lambda: False,
        )

    # Writable Drive + CUDA available succeeds
    root = setup_artifact_root(
        True,
        str(drive_dir),
        str(fallback),
        off_colab=True,
        require_gpu=True,
        cuda_check=lambda: True,
    )
    assert Path(root) == drive_dir and drive_dir.is_dir()
    assert not fallback.exists()


def test_locate_dataset_missing_then_extracted_with_source_record(tmp_path: Path) -> None:
    art = tmp_path / "art"
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    missing = locate_dataset("fieldplant", upload_dir=uploads, artifact_root=art, cards_dir=CARDS)
    assert missing["status"] == "missing"
    assert "fieldplant.zip" in missing["expected"]
    assert "Pascal VOC" in missing["instructions"] or "VOC" in missing["instructions"]

    _zip_repo(uploads / "fieldplant.zip", {"annotations/a.xml": "<annotation/>"})
    done = locate_dataset("fieldplant", upload_dir=uploads, artifact_root=art, cards_dir=CARDS)
    assert done["status"] == "extracted"
    source = (art / "data" / "raw" / "fieldplant" / "SOURCE.md").read_text(encoding="utf-8")
    assert "SHA-256" in source and "not pinned in the card" in source
    again = locate_dataset("fieldplant", upload_dir=uploads, artifact_root=art, cards_dir=CARDS)
    assert again["status"] == "already_present"


def test_locate_dataset_checks_pinned_sha256(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "pinned.yaml").write_text(
        "name: pinned\ngroup: A\ntask: T1\nformat: coco\nlicense: CC BY 4.0\nversion: '1'\n"
        "files:\n  - filename: pinned.zip\n    sha256: '" + "0" * 64 + "'\n"
        "manual_download: true\nmanual_instructions: upload it\n",
        encoding="utf-8",
    )
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _zip_repo(uploads / "pinned.zip", {"a.txt": "a"})
    res = locate_dataset(
        "pinned", upload_dir=uploads, artifact_root=tmp_path / "art", cards_dir=cards
    )
    assert res["status"] == "sha_mismatch"


def test_dataset_table_lists_every_card_including_local_captures() -> None:
    names = list_card_names(CARDS)
    table = dataset_table_markdown(CARDS)
    assert "leaf_local" in names and len(names) >= 13
    for name in names:
        assert f"`{name}`" in table
    assert "/content/data_zips/fieldplant.zip" in table


def test_convert_skips_formats_without_boxes_and_reports_missing(tmp_path: Path) -> None:
    art = tmp_path / "art"
    (art / "data" / "raw" / "acer_nigrum").mkdir(parents=True)
    res = colab_mod.convert_to_canonical("acer_nigrum", artifact_root=art, cards_dir=CARDS)
    assert res["status"] == "skipped" and "no box annotations" in res["reason"]
    missing = colab_mod.convert_to_canonical("fieldplant", artifact_root=art, cards_dir=CARDS)
    assert missing["status"] == "skipped" and "not extracted" in missing["reason"]


def test_convert_coco_card_validates_and_writes_canonical(tmp_path: Path) -> None:
    art = tmp_path / "art"
    raw = art / "data" / "raw" / "leaf_local"
    (raw / "annotations").mkdir(parents=True)
    (raw / "images").mkdir()
    good = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 48}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10], "area": 100}
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    (raw / "annotations" / "coco.json").write_text(json.dumps(good), encoding="utf-8")
    res = colab_mod.convert_to_canonical("leaf_local", artifact_root=art, cards_dir=CARDS)
    assert res["status"] == "converted" and res["boxes"] == 1
    meta = json.loads((art / "data" / "canonical" / "leaf_local" / "meta.json").read_text())
    assert Path(meta["images_dir"]) == raw

    bad = dict(good, annotations=[{"id": 1}])
    (raw / "annotations" / "coco.json").write_text(json.dumps(bad), encoding="utf-8")
    (art / "data" / "canonical" / "leaf_local" / "coco.json").unlink()
    failed = colab_mod.convert_to_canonical("leaf_local", artifact_root=art, cards_dir=CARDS)
    assert failed["status"] == "failed"


def test_demo_generation_training_names_and_training_data(tmp_path: Path) -> None:
    art = tmp_path / "art"
    names = generate_demo_datasets(art, seed=3)
    assert names == ["demo_low_320x240", "demo_mid_640x480", "demo_high_1280x960"]
    assert set(training_dataset_names(CARDS, art, demo=True)) >= set(names)
    assert not set(training_dataset_names(CARDS, art, demo=False)) & set(names)

    data = prepare_training_data(
        art, dataset_version="t_v1", names=names, local_root=tmp_path / "loc", seed=3
    )
    assert data["leakage"].startswith("none")
    assert data["images"] == 36 and data["boxes"] > 0
    assert sum(data["split_images"].values()) == 36
    assert Path(data["local_data_yaml"]).is_file()
    assert (art / "data" / "training" / "t_v1" / "SHA256SUMS").is_file()
    assert (art / "data" / "training" / "t_v1" / "coco_test.json").is_file()


def test_results_zip_contains_results_and_no_raw_data(tmp_path: Path) -> None:
    art = tmp_path / "art"
    files = {
        "reports/leaderboard.md": "x",
        "registry/models.yaml": "x",
        "runs/eval/r1/metrics.json": "{}",
        "runs/train/r1/checkpoints/best.pt": "BIN",
        "runs/train/r1/checkpoints/best.onnx": "ONNX",
        "runs/train/r1/results.csv": "epoch\n1\n",
        "data/raw/fieldplant/images/a.jpg": "IMG",
        "data/canonical/x/coco.json": "{}",
    }
    for rel, text in files.items():
        target = art / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    info = results_zip(art, tmp_path / "out" / "results.zip")
    with zipfile.ZipFile(info["zip"]) as archive:
        names = set(archive.namelist())
    assert "reports/leaderboard.md" in names and "registry/models.yaml" in names
    assert "runs/train/r1/checkpoints/best.onnx" in names
    assert "runs/train/r1/results.csv" in names
    assert "runs/train/r1/checkpoints/best.pt" not in names
    assert not any(n.startswith(("data/raw", "data/canonical", "data/training")) for n in names)


def test_resolve_sweep_demo_writes_cpu_sweep_and_real_sweep_must_exist(tmp_path: Path) -> None:
    demo = resolve_sweep(
        "s1_models_tier1",
        artifact_root=tmp_path,
        repo_dir=REPO,
        demo=True,
        device="cpu",
        dataset_version="v",
    )
    body = demo.read_text(encoding="utf-8")
    assert "imgsz: 160" in body and "epochs: 1" in body and "device: cpu" in body
    real = resolve_sweep(
        "s1_models_tier1",
        artifact_root=tmp_path,
        repo_dir=REPO,
        demo=False,
        device="0",
        dataset_version="v",
    )
    assert real == REPO / "configs" / "sweeps" / "s1_models_tier1.yaml"
    with pytest.raises(FileNotFoundError):
        resolve_sweep(
            "nope",
            artifact_root=tmp_path,
            repo_dir=REPO,
            demo=False,
            device="0",
            dataset_version="v",
        )


def test_run_cli_skips_colab_smoke_off_colab() -> None:
    assert run_cli(["smoke", "--level", "colab"], off_colab=True) == 0


def test_runtime_report_returns_facts_without_crashing(capsys: pytest.CaptureFixture[str]) -> None:
    info = colab_mod.runtime_report(warn=False)
    assert {"nvidia_smi", "gpu_found", "torch", "cuda"} <= set(info)
    assert "torch:" in capsys.readouterr().out
