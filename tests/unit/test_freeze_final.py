"""P9.1 freeze and P9.2 final-test gates: every refusal, the lock, verify tamper checks, CLI.

The "real" final run in these tests uses the synthetic dataset with a freeze marked
`synthetic: false`. That only exercises the code path; it is never reported as a result.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.confidence.calibrate import TemperatureCalibrator
from leafbot.core.config import PipelineConfig, config_hash
from leafbot.eval import final as final_mod
from leafbot.eval.final import FinalRefused, check_gates, render_final_report, run_final
from leafbot.freeze.dry_run import build_synthetic_dry_run_dataset
from leafbot.freeze.freeze import (
    FreezeRefused,
    build_freeze_doc,
    compute_freeze_hash,
    git_state,
    verify_freeze,
    write_freeze,
)

runner = CliRunner()


def _dataset(tmp_path: Path) -> dict[str, Path]:
    return build_synthetic_dry_run_dataset(tmp_path / "ds", seed=7)


def _doc(
    tmp_path: Path,
    *,
    cfg: PipelineConfig | None = None,
    synthetic: bool = True,
    allow_dirty: bool = True,
) -> dict[str, Any]:
    ds = _dataset(tmp_path)
    return build_freeze_doc(
        cfg or PipelineConfig.model_validate({}),
        dataset_version="synthetic_dry_run",
        splits_dir=ds["splits_dir"],
        coco_test=ds["coco_test"],
        images_root=ds["images_root"],
        negatives_dir=ds["negatives_dir"],
        synthetic=synthetic,
        allow_dirty=allow_dirty,
    )


def _write(tmp_path: Path, doc: dict[str, Any], name: str = "freeze.yaml") -> Path:
    return write_freeze(doc, tmp_path / name)


def _failed(report: Any) -> set[str]:
    return {c.name for c in report.mismatches}


# --- freeze: content, verify, tamper -----------------------------------------


def test_freeze_records_every_required_field_and_verifies(tmp_path: Path) -> None:
    doc = _doc(tmp_path)
    path = _write(tmp_path, doc)
    assert doc["freeze_id"] == doc["freeze_hash"][:12]
    assert set(doc["dataset"]["splits"]) == {"train", "val", "test", "negatives"}
    assert doc["weights"]["sha256"] == "none"
    assert doc["calibrator"] is None
    assert doc["pipeline"]["config_hash"] == config_hash(PipelineConfig.model_validate({}))
    assert doc["library_versions"]["python"]
    assert doc["hardware"]["platform"]
    # The recorded flag must match the tree the test runs in (clean in a clean clone).
    assert doc["git"]["dirty"] is git_state()[1] and doc["git"]["allow_dirty"] is True
    report = verify_freeze(path)
    assert report.ok, [c.detail for c in report.mismatches]


def test_verify_detects_edited_content_via_freeze_hash(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "accept_threshold: 0.55", "accept_threshold: 0.6"
    )
    path.write_text(text, encoding="utf-8")
    assert "freeze_hash" in _failed(verify_freeze(path))


def test_verify_detects_config_hash_mismatch_even_with_recomputed_freeze_hash(
    tmp_path: Path,
) -> None:
    doc = _doc(tmp_path)
    doc["pipeline"]["config"]["confidence"]["accept_threshold"] = 0.6
    doc["freeze_hash"] = compute_freeze_hash(doc)
    doc["freeze_id"] = doc["freeze_hash"][:12]
    path = _write(tmp_path, doc)
    failed = _failed(verify_freeze(path))
    assert "pipeline.config_hash" in failed
    assert "thresholds.accept" in failed
    assert "freeze_hash" not in failed


def test_verify_detects_changed_split_file(tmp_path: Path) -> None:
    doc = _doc(tmp_path)
    path = _write(tmp_path, doc)
    split = Path(doc["dataset"]["splits"]["val"]["path"])
    split.write_text(split.read_text(encoding="utf-8") + "val/extra.jpg\n", encoding="utf-8")
    assert "split:val" in _failed(verify_freeze(path))


def test_verify_detects_changed_weights_and_calibrator(tmp_path: Path) -> None:
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"WEIGHTS_V1")
    calib = tmp_path / "calib.json"
    TemperatureCalibrator(1.5, meta={"selected_threshold": 0.6, "reject_target_met": True}).save(
        calib
    )
    cfg = PipelineConfig.model_validate(
        {
            "detector": {"type": "dummy", "weights": str(weights)},
            "confidence": {"calibrator": str(calib)},
        }
    )
    doc = _doc(tmp_path, cfg=cfg)
    assert doc["thresholds"]["reject_threshold"] == 0.6
    assert doc["thresholds"]["reject_target_met"] is True
    path = _write(tmp_path, doc)
    assert verify_freeze(path).ok

    weights.write_bytes(b"WEIGHTS_V2")
    calib.write_text(calib.read_text(encoding="utf-8").replace("1.5", "2.5"), encoding="utf-8")
    failed = _failed(verify_freeze(path))
    assert {"weights", "calibrator"} <= failed


def test_verify_reports_unreadable_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("not: [a freeze", encoding="utf-8")
    report = verify_freeze(bad)
    assert not report.ok and "parse" in _failed(report)


def test_freeze_refuses_dirty_git_tree_unless_allowed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init")
    ds = _dataset(tmp_path)
    kwargs: dict[str, Any] = {
        "dataset_version": "v",
        "splits_dir": ds["splits_dir"],
        "coco_test": ds["coco_test"],
        "images_root": ds["images_root"],
        "negatives_dir": ds["negatives_dir"],
        "repo_root": repo,
    }
    clean = build_freeze_doc(PipelineConfig.model_validate({}), **kwargs)
    assert clean["git"]["dirty"] is False

    (repo / "untracked.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FreezeRefused, match="dirty"):
        build_freeze_doc(PipelineConfig.model_validate({}), **kwargs)
    dirty = build_freeze_doc(PipelineConfig.model_validate({}), allow_dirty=True, **kwargs)
    assert dirty["git"] == {
        "sha": clean["git"]["sha"],
        "dirty": True,
        "allow_dirty": True,
    }


def test_freeze_never_overwrites_an_existing_file(tmp_path: Path) -> None:
    doc = _doc(tmp_path)
    path = _write(tmp_path, doc)
    with pytest.raises(FreezeRefused, match="already exists"):
        write_freeze(doc, path)


def test_freeze_refuses_missing_split_file(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    (ds["splits_dir"] / "test.txt").unlink()
    with pytest.raises(FreezeRefused, match="split test"):
        build_freeze_doc(
            PipelineConfig.model_validate({}),
            dataset_version="v",
            splits_dir=ds["splits_dir"],
            coco_test=ds["coco_test"],
            images_root=ds["images_root"],
            negatives_dir=ds["negatives_dir"],
            allow_dirty=True,
        )


# --- final: gates ------------------------------------------------------------


def test_final_refuses_unverified_freeze(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path))
    path.write_text(path.read_text(encoding="utf-8").replace("0.55", "0.6"), encoding="utf-8")
    with pytest.raises(FinalRefused, match="does not verify"):
        check_gates(path, dry_run=True)


def test_final_refuses_synthetic_freeze_in_real_mode(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path, synthetic=True))
    with pytest.raises(FinalRefused, match="only be used with --dry-run-synthetic"):
        check_gates(path, dry_run=False)


def test_dry_run_refuses_real_freeze(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path, synthetic=False))
    with pytest.raises(FinalRefused, match="needs a synthetic freeze"):
        check_gates(path, dry_run=True)


def test_real_run_requires_approval_file_naming_the_freeze(tmp_path: Path) -> None:
    doc = _doc(tmp_path, synthetic=False)
    path = _write(tmp_path, doc)
    with pytest.raises(FinalRefused, match="Missing freeze.approved"):
        check_gates(path, dry_run=False)

    approved = tmp_path / "freeze.approved"
    approved.write_text("approved by boss\n", encoding="utf-8")  # no freeze id
    with pytest.raises(FinalRefused, match="does not contain freeze_id"):
        check_gates(path, dry_run=False)

    approved.write_text(f"approved {doc['freeze_id']}\n", encoding="utf-8")
    assert check_gates(path, dry_run=False)["freeze_id"] == doc["freeze_id"]


def test_check_gates_never_creates_approval_or_lock(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path, synthetic=False))
    with pytest.raises(FinalRefused):
        check_gates(path, dry_run=False)
    assert not (tmp_path / "freeze.approved").exists()
    assert not (tmp_path / "final.lock").exists()


# --- final: runs, lock, report ----------------------------------------------


def _approved_real_freeze(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    doc = _doc(tmp_path, synthetic=False)
    path = _write(tmp_path, doc)
    (tmp_path / "freeze.approved").write_text(f"approve {doc['freeze_id']}", encoding="utf-8")
    return path, doc


def test_dry_run_writes_labelled_report_without_verdicts_or_lock(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path, synthetic=True))
    out = run_final(
        path,
        out_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        dry_run=True,
        bench_frames=10,
        bench_warmup=2,
    )
    assert out.name == "FINAL_dry_run_synthetic.md"
    text = out.read_text(encoding="utf-8")
    assert "SYNTHETIC DRY RUN" in text
    assert "PASS" not in text and "MISS" not in text
    assert not (tmp_path / "final.lock").exists()
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1 and run_dirs[0].name.startswith("dryrun_")


def test_real_run_once_then_second_run_refused_by_lock(tmp_path: Path) -> None:
    path, doc = _approved_real_freeze(tmp_path)
    out = run_final(
        path,
        out_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        bench_frames=10,
        bench_warmup=2,
    )
    assert out.name == "FINAL.md"
    text = out.read_text(encoding="utf-8")
    assert "SYNTHETIC DRY RUN" not in text
    assert "| mAP@0.5 (test) |" in text and ("| PASS |" in text or "| MISS |" in text)

    lock = json.loads((tmp_path / "final.lock").read_text(encoding="utf-8"))
    assert lock["freeze_id"] == doc["freeze_id"]
    assert lock["run_id"].startswith("final_")

    with pytest.raises(FinalRefused, match="already exists|opened once"):
        run_final(
            path,
            out_root=tmp_path / "runs2",
            reports_dir=tmp_path / "reports2",
            bench_frames=10,
            bench_warmup=2,
        )
    assert not (tmp_path / "runs2").exists()


def test_lock_is_taken_before_test_split_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that crashes after opening the test split still consumes it (lock stays)."""
    path, _ = _approved_real_freeze(tmp_path)

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated crash during test evaluation")

    monkeypatch.setattr(final_mod, "evaluate_detector_on_coco", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_final(
            path,
            out_root=tmp_path / "runs",
            reports_dir=tmp_path / "reports",
            bench_frames=10,
            bench_warmup=2,
        )
    assert (tmp_path / "final.lock").is_file()
    monkeypatch.undo()
    with pytest.raises(FinalRefused, match="opened once"):
        check_gates(path, dry_run=False)


def test_report_is_generated_from_run_folder_only(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path, synthetic=True))
    run_final(
        path,
        out_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        dry_run=True,
        bench_frames=10,
        bench_warmup=2,
    )
    run_dir = next((tmp_path / "runs").iterdir())
    metrics_path = run_dir / "test" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["negatives"] = {"fp_per_image": 0.123456}
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    rerendered = render_final_report(run_dir, tmp_path / "again.md").read_text(encoding="utf-8")
    assert "0.1235" in rerendered


def test_real_report_marks_targets_pass_or_miss(tmp_path: Path) -> None:
    """Verdict logic only: synthetic values vs plan targets (mAP>=0.85, FPS>=10, error<=0.05)."""
    path, _ = _approved_real_freeze(tmp_path)
    out = run_final(
        path,
        out_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        bench_frames=10,
        bench_warmup=2,
    )
    run_dir = next((tmp_path / "runs").iterdir())
    metrics = json.loads((run_dir / "test" / "metrics.json").read_text(encoding="utf-8"))
    bench = json.loads((run_dir / "bench" / "bench.json").read_text(encoding="utf-8"))
    rows = {
        line.split("|")[1].strip(): line.split("|")[4].strip()
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.startswith("| ") and line.count("|") >= 5
    }
    expected_map = "PASS" if metrics["map_50"] >= 0.85 else "MISS"
    expected_fps = "PASS" if float(bench["fps"]) >= 10.0 else "MISS"
    assert rows["mAP@0.5 (test)"] == expected_map
    assert rows["FPS (bench)"] == expected_fps


# --- CLI ----------------------------------------------------------------------


def test_cli_freeze_verify_exit_codes(tmp_path: Path) -> None:
    path = _write(tmp_path, _doc(tmp_path))
    ok = runner.invoke(app, ["freeze", "verify", str(path)])
    assert ok.exit_code == 0, ok.output
    assert "Freeze verifies" in ok.output
    path.write_text(path.read_text(encoding="utf-8").replace("0.55", "0.6"), encoding="utf-8")
    bad = runner.invoke(app, ["freeze", "verify", str(path)])
    assert bad.exit_code == 1
    assert "MISMATCH" in bad.output


def test_cli_freeze_dry_run_then_eval_final_refusals(tmp_path: Path) -> None:
    out = tmp_path / "dry" / "freeze.yaml"
    created = runner.invoke(
        app, ["freeze", "--dry-run-synthetic", "--out", str(out), "--allow-dirty"]
    )
    assert created.exit_code == 0, created.output
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["synthetic"] is True

    missing = runner.invoke(app, ["eval", "final", "--artifact-root", str(tmp_path / "art")])
    assert missing.exit_code == 2

    real = runner.invoke(
        app,
        [
            "eval",
            "final",
            "--freeze",
            str(out),
            "--artifact-root",
            str(tmp_path / "art"),
        ],
    )
    assert real.exit_code == 3
    assert "only be used with --dry-run-synthetic" in real.output

    dry = runner.invoke(
        app,
        [
            "eval",
            "final",
            "--freeze",
            str(out),
            "--dry-run-synthetic",
            "--artifact-root",
            str(tmp_path / "art"),
            "--frames",
            "10",
            "--warmup",
            "2",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert (tmp_path / "art" / "reports" / "FINAL_dry_run_synthetic.md").is_file()


def test_cli_freeze_create_refuses_missing_inputs(tmp_path: Path) -> None:
    res = runner.invoke(app, ["freeze", "--out", str(tmp_path / "f.yaml"), "--allow-dirty"])
    assert res.exit_code == 2
    assert "missing" in res.output
