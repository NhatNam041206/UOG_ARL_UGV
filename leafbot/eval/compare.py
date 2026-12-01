"""Leaderboard generator merging validated run `metrics.json` files into Markdown and CSV (P3.5)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from leafbot.eval.run_record import validate_run_record

TARGET_MAP_50 = 0.85
TARGET_FPS = 10.0

CSV_COLUMNS: tuple[str, ...] = (
    "run_name",
    "backend",
    "dataset_version",
    "split",
    "map_50",
    "map_50_target",
    "map_50_95",
    "precision_at_op",
    "recall_at_op",
    "fp_per_image",
    "fps",
    "fps_target",
    "p50_ms",
    "p95_ms",
    "git_sha",
    "config_hash",
    "weights_hash",
    "run_dir",
)


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _load_leaderboard_row(metrics_path: Path) -> dict[str, Any]:
    """Validate `run.json` in the run folder and extract one standardized leaderboard row."""
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    run_dir = metrics_path.parent
    # P3.6: refuse any run folder lacking a valid run.json
    run_record = validate_run_record(run_dir)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Optionally merge sibling bench.json if present
    bench_path = run_dir / "bench.json"
    bench: dict[str, Any] = (
        json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}
    )

    map_50 = float(metrics.get("map_50", 0.0))
    fps_val = bench.get("fps", metrics.get("fps"))
    fps = float(fps_val) if fps_val is not None else None
    p50_ms = bench.get("p50_ms", metrics.get("p50_ms"))
    p95_ms = bench.get("p95_ms", metrics.get("p95_ms"))

    negatives = metrics.get("negatives")
    fp_per_image = (
        float(negatives["fp_per_image"])
        if isinstance(negatives, dict) and "fp_per_image" in negatives
        else None
    )

    dataset_version = str(
        metrics.get("dataset_version") or run_record.get("dataset_version") or "unknown"
    )
    split = str(metrics.get("split") or run_record.get("split") or "val")

    if dataset_version.lower().startswith("synth"):
        map_status = "synthetic"
    elif split == "test":
        map_status = "PASS" if map_50 >= TARGET_MAP_50 else "MISS"
    else:
        map_status = f"{'PASS' if map_50 >= TARGET_MAP_50 else 'MISS'} ({split})"

    fps_status = "N/A" if fps is None else ("PASS" if fps >= TARGET_FPS else "MISS")

    return {
        "run_name": run_dir.name,
        "backend": str(metrics.get("backend") or run_record.get("backend") or "unknown"),
        "dataset_version": dataset_version,
        "split": split,
        "map_50": round(map_50, 6),
        "map_50_target": map_status,
        "map_50_95": round(float(metrics.get("map_50_95", 0.0)), 6),
        "precision_at_op": round(float(metrics.get("precision_at_op", 0.0)), 6),
        "recall_at_op": round(float(metrics.get("recall_at_op", 0.0)), 6),
        "fp_per_image": round(fp_per_image, 6) if fp_per_image is not None else None,
        "fps": round(fps, 2) if fps is not None else None,
        "fps_target": fps_status,
        "p50_ms": round(float(p50_ms), 3) if p50_ms is not None else None,
        "p95_ms": round(float(p95_ms), 3) if p95_ms is not None else None,
        "git_sha": str(run_record["git_sha"])[:12],
        "config_hash": str(run_record["config_hash"])[:12],
        "weights_hash": str(run_record["weights_hash"])[:12],
        "run_dir": str(run_dir),
    }


def render_leaderboard_markdown(rows: list[dict[str, Any]]) -> str:
    """Format leaderboard rows into a Markdown table highlighting acceptance targets."""
    lines = [
        "# Leafbot Detection Leaderboard",
        "",
        f"Targets: **mAP@0.5 >= {TARGET_MAP_50:.2f}**, **FPS >= {TARGET_FPS:.1f}** "
        "(measured on laptop only).",
        "> Note: Acceptance targets are judged on the locked final `test` split only; "
        "`val` and `synthetic` rows are informational and for comparison only.",
        "",
        "| Run | Backend | Dataset | Split | mAP@0.5 | Target | mAP@0.5:0.95 | "
        "P@op | R@op | FP/img | FPS | Speed | p50 (ms) | p95 (ms) | Config | Git |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for row in rows:
        target_val = str(row["map_50_target"])
        map_badge = f"**{target_val}**" if target_val in {"PASS", "MISS"} else target_val
        fps_badge = f"**{row['fps_target']}**" if row["fps_target"] != "N/A" else "N/A"
        lines.append(
            f"| {row['run_name']} | {row['backend']} | {row['dataset_version']} | {row['split']} | "
            f"{row['map_50']:.4f} | {map_badge} | {row['map_50_95']:.4f} | "
            f"{row['precision_at_op']:.4f} | {row['recall_at_op']:.4f} | "
            f"{_fmt_float(row['fp_per_image'], 3)} | {_fmt_float(row['fps'], 1)} | "
            f"{fps_badge} | {_fmt_float(row['p50_ms'], 2)} | {_fmt_float(row['p95_ms'], 2)} | "
            f"`{row['config_hash']}` | `{row['git_sha']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_runs(
    metrics_paths: Sequence[str | Path],
    *,
    out_md: str | Path,
    out_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Merge `metrics.json` files (validating each sibling `run.json`) into Markdown and CSV."""
    if not metrics_paths:
        raise ValueError("At least one metrics.json path is required for compare_runs.")

    resolved_paths: list[Path] = []
    for raw in metrics_paths:
        p = Path(raw)
        resolved_paths.append(p / "metrics.json" if p.is_dir() else p)

    rows = [_load_leaderboard_row(p) for p in resolved_paths]
    rows.sort(key=lambda r: float(r["map_50"]), reverse=True)

    md_path = Path(out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_leaderboard_markdown(rows), encoding="utf-8")

    csv_path = Path(out_csv) if out_csv is not None else md_path.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row[k] is None else row[k]) for k in CSV_COLUMNS})

    return rows
