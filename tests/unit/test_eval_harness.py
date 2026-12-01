"""Unit tests for P3.3 slices/negatives, P3.4 bench, P3.5 compare/gallery, P3.6 run.json, CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.core.config import PipelineConfig
from leafbot.eval.bench import benchmark_pipeline
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.eval.compare import compare_runs
from leafbot.eval.negatives import evaluate_negatives
from leafbot.eval.slices import write_synthetic_manifest
from leafbot.testing.synth import generate_synthetic_dataset

runner = CliRunner()


def _write_synth_manifest(val_images: list[Path], manifest_path: Path) -> Path:
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image", "plant_id", "session_id", "lighting", "occlusion", "background"],
        )
        writer.writeheader()
        for idx, img_path in enumerate(val_images):
            writer.writerow(
                {
                    "image": f"val/{img_path.name}",
                    "plant_id": f"p{idx}",
                    "session_id": "s01" if idx % 2 == 0 else "s02",
                    "lighting": "sun" if idx % 2 == 0 else "shade",
                    "occlusion": "low",
                    "background": "soil",
                }
            )
    return manifest_path


def test_slices_negatives_gallery_and_compare_end_to_end(tmp_path: Path) -> None:
    """P3.3, P3.5, P3.6: slices in metrics.json, negatives FP/img, gallery, and leaderboard."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=4, num_val=4, num_negatives=3, video_seconds=1.0
    )
    manifest = _write_synth_manifest(synth.val_images, tmp_path / "synth" / "manifest.csv")
    run_dir = tmp_path / "runs" / "eval" / "c0_exg_otsu"

    cfg = PipelineConfig.model_validate(
        {"detector": {"type": "classical_exg", "variant": "exg_otsu"}}
    )
    metrics = evaluate_detector_on_coco(
        cfg,
        synth.coco_val,
        synth.root / "images",
        run_dir,
        split="val",
        manifest_path=manifest,
        negatives_dir=synth.root / "images" / "negatives",
        dataset_version="synth_test_v1",
        top_n_gallery=5,
    )

    # P3.3: slice table present in metrics.json
    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "slices" in saved_metrics
    assert set(saved_metrics["slices"]["lighting"].keys()) == {"shade", "sun"}
    assert set(saved_metrics["slices"]["session_id"].keys()) == {"s01", "s02"}
    assert saved_metrics["negatives"]["num_images"] == 3
    assert saved_metrics["negatives"]["fp_per_image"] == 0.0
    assert metrics["map_50"] > 0.5

    # P3.5 & P3.6: run.json, pr_curve.png, failures/index.json exist
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "pr_curve.png").is_file()
    assert (run_dir / "failures" / "index.json").is_file()

    # Attach laptop bench to the same run folder and run compare
    benchmark_pipeline(cfg, out_dir=run_dir, frames=20, warmup=5, video_path=synth.video_path)
    lb_md = tmp_path / "reports" / "leaderboard.md"
    rows = compare_runs([run_dir / "metrics.json"], out_md=lb_md)
    assert len(rows) == 1
    assert rows[0]["backend"] == "classical_exg:exg_otsu"
    assert rows[0]["map_50_target"] == "synthetic"
    assert rows[0]["fps"] is not None and rows[0]["fps"] >= 10.0
    assert lb_md.is_file()
    assert lb_md.with_suffix(".csv").is_file()
    md_text = lb_md.read_text(encoding="utf-8")
    assert "classical_exg:exg_otsu" in md_text
    assert "locked final `test` split only" in md_text
    assert "`val` and `synthetic` rows are informational" in md_text
    assert "| synthetic |" in md_text


def test_write_synthetic_manifest_produces_slice_tags(tmp_path: Path) -> None:
    """RV01-001: write_synthetic_manifest builds a valid manifest.csv for synthetic sets."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=4, num_negatives=2, video_seconds=0.5
    )
    manifest = write_synthetic_manifest(synth.val_folder, synth.root / "manifest.csv")
    assert manifest.is_file()
    rows = list(csv.DictReader(manifest.open("r", encoding="utf-8", newline="")))
    assert len(rows) == 4
    assert {r["lighting"] for r in rows} == {"sun", "shade"}
    assert {r["session_id"] for r in rows} == {"s01", "s02"}


def test_compare_fails_without_run_json(tmp_path: Path) -> None:
    """P3.6 Done when: run folder without run.json must fail `compare`."""
    bad_run = tmp_path / "runs" / "eval" / "missing_provenance"
    bad_run.mkdir(parents=True)
    (bad_run / "metrics.json").write_text(
        json.dumps({"backend": "dummy", "map_50": 0.5, "map_50_95": 0.3}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required provenance file"):
        compare_runs([bad_run / "metrics.json"], out_md=tmp_path / "lb.md")


def test_bench_refuses_colab_unless_allow_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P3.4: bench must refuse Colab runtime unless `allow_cloud=True`."""
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-2026")
    cfg = PipelineConfig.model_validate({"detector": {"type": "classical_exg"}})

    with pytest.raises(RuntimeError, match="not on Google Colab"):
        benchmark_pipeline(cfg, frames=5, warmup=1)

    res = benchmark_pipeline(
        cfg, out_dir=tmp_path / "bench_out", frames=5, warmup=1, allow_cloud=True
    )
    assert res["timed_frames"] == 5
    assert "detector" in res["stages"]
    assert (tmp_path / "bench_out" / "run.json").is_file()
    assert (tmp_path / "bench_out" / "bench.json").is_file()


def test_negatives_evaluator_standalone(tmp_path: Path) -> None:
    """evaluate_negatives reports clean_image_rate and fp_per_image on synthetic negatives."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=5, num_train=2, num_val=2, num_negatives=4, video_seconds=0.5
    )
    cfg = PipelineConfig.model_validate({"detector": {"type": "classical_exg"}})
    neg = evaluate_negatives(cfg, synth.root / "images" / "negatives")
    assert neg["num_images"] == 4
    assert neg["fp_per_image"] == 0.0
    assert neg["clean_image_rate"] == 1.0


def test_cli_eval_detect_bench_compare(tmp_path: Path) -> None:
    """CLI `leafbot eval detect|bench|compare` executes end to end cleanly."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=3, num_negatives=2, video_seconds=1.0
    )
    run_dir = tmp_path / "runs" / "eval" / "cli_c0"
    lb_md = tmp_path / "reports" / "leaderboard.md"

    res_det = runner.invoke(
        app,
        [
            "eval",
            "detect",
            "--detector",
            "classical_exg",
            "--dataset",
            str(synth.root),
            "--split",
            "val",
            "--negatives",
            str(synth.root / "images" / "negatives"),
            "--out",
            str(run_dir),
        ],
    )
    assert res_det.exit_code == 0, res_det.output
    assert "Eval detect done" in res_det.output

    res_bench = runner.invoke(
        app,
        [
            "eval",
            "bench",
            "--detector",
            "classical_exg",
            "--frames",
            "15",
            "--warmup",
            "5",
            "--video",
            str(synth.video_path),
            "--out",
            str(run_dir),
        ],
    )
    assert res_bench.exit_code == 0, res_bench.output
    assert "Bench done" in res_bench.output

    res_cmp = runner.invoke(
        app,
        [
            "eval",
            "compare",
            "--metrics",
            str(run_dir / "metrics.json"),
            "--out",
            str(lb_md),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert lb_md.is_file()
    assert lb_md.with_suffix(".csv").is_file()
