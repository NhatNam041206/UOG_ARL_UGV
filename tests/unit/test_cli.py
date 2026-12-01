"""Unit tests for the leafbot Typer CLI (P0.4 + P1.1/P1.5/P1.6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.testing.synth import generate_synthetic_video

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_help_lists_all_subcommands() -> None:
    """`leafbot --help` must list all expected subcommands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for subcommand in ("run", "smoke", "data", "train", "eval", "export", "web"):
        assert subcommand in result.output


def test_cli_run_resolves_config_and_set_override() -> None:
    """`leafbot run --config ... --set ... --dry-run` changes the printed config hash."""
    default_cfg = str(REPO_ROOT / "configs" / "pipeline" / "default.yaml")

    res_base = runner.invoke(app, ["run", "--config", default_cfg, "--dry-run"])
    res_override = runner.invoke(
        app, ["run", "--config", default_cfg, "--set", "detector.conf=0.4", "--dry-run"]
    )

    assert res_base.exit_code == 0
    assert res_override.exit_code == 0
    assert "Resolved config hash:" in res_base.output
    assert "Resolved config hash:" in res_override.output
    assert res_base.output != res_override.output


@pytest.mark.parametrize(
    ("override", "expected_key"),
    [
        ("confidence.accept_treshold=0.9", "accept_treshold"),
        ("detector.cnf=0.3", "cnf"),
        ("source.devce=0", "devce"),
        ("roi.bogus=1", "bogus"),
        ("tracker.enbled=false", "enbled"),
        ("sinks.0.pth=runs/", "pth"),
        ("preprocess.clhae=true", "clhae"),
    ],
)
def test_cli_run_rejects_typo_in_every_stage(override: str, expected_key: str) -> None:
    """Mistyped `--set` overrides in any stage must exit non-zero and name the bad key."""
    default_cfg = str(REPO_ROOT / "configs" / "pipeline" / "default.yaml")
    result = runner.invoke(
        app,
        ["run", "--config", default_cfg, "--set", override, "--dry-run"],
    )
    assert result.exit_code != 0
    assert expected_key in result.output


def test_cli_run_video_dummy_writes_jsonl_and_mp4(tmp_path: Path) -> None:
    """P1.5 Done when: `leafbot run --source video:<clip> --detector dummy` writes JSONL and MP4."""
    clip = generate_synthetic_video(tmp_path / "clip.mp4", seed=7, num_frames=10, fps=10.0)
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "dummy",
            "--out",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Processed 10 frame(s)" in result.output

    jsonl_path = out_dir / "results.jsonl"
    mp4_path = out_dir / "overlay.mp4"
    assert jsonl_path.is_file()
    assert mp4_path.is_file() and mp4_path.stat().st_size > 0

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    first = json.loads(lines[0])
    assert first["schema"] == 1
    assert first["backend"] == "dummy"
    assert len(first["leaves"]) == 2


def test_cli_smoke_cpu() -> None:
    """`leafbot smoke --level cpu` must succeed cleanly."""
    result = runner.invoke(app, ["smoke", "--level", "cpu"])
    assert result.exit_code == 0, result.output
    assert "Smoke test (cpu) passed:" in result.output
