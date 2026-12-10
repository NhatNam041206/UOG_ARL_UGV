"""CLI subcommands (`leafbot runs check` and `leafbot runs list`) for inspecting run summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

runs_app = typer.Typer(
    name="runs",
    help="Inspect per-run logs and problem summaries written by `leafbot run`.",
    no_args_is_help=True,
)


def _resolve_summary_path(target: Path) -> Path:
    if target.is_file():
        return target
    return target / "run_summary.json"


def _tail_error_lines(log_path: Path, *, max_lines: int = 10) -> list[str]:
    if not log_path.is_file():
        return []
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    err_lines = [
        ln
        for ln in lines
        if "| ERROR" in ln
        or "| CRITICAL" in ln
        or "Traceback (most recent call last):" in ln
        or (ln.startswith("  File ") and ", line " in ln)
    ]
    if err_lines:
        return err_lines[-max_lines:]
    warn_lines = [ln for ln in lines if "| WARNING" in ln]
    if warn_lines:
        return warn_lines[-max_lines:]
    return []


def format_run_check(summary: dict[str, Any], *, log_path: Path | None = None) -> str:
    """Format a human-readable diagnostic verdict from `run_summary.json` and optional `run.log`."""
    status = str(summary.get("status", "unknown")).upper()
    problems = summary.get("problems") or []
    src = summary.get("source") or {}
    counts = summary.get("counts") or {}
    timings = summary.get("stage_timings_ms") or {}

    lines: list[str] = [
        f"Verdict: {status} ({len(problems)} problem(s))",
        f"  Time     : {summary.get('start_time_utc', '?')} -> {summary.get('end_time_utc', '?')} "
        f"({summary.get('wall_seconds', '?')}s)",
        f"  Config   : {summary.get('config_path') or '<defaults>'} "
        f"(hash={str(summary.get('config_hash', ''))[:12]}, "
        f"level={summary.get('level', '?')}, mode={summary.get('mode', '?')})",
    ]

    src_target = src.get("path") if src.get("path") is not None else src.get("device")
    res_str = (
        f"{src.get('width')}x{src.get('height')}"
        if src.get("width") and src.get("height")
        else "unknown"
    )
    lines.append(
        f"  Source   : type={src.get('type', '?')} target={src_target} "
        f"res={res_str} fps={src.get('fps')} expected={src.get('expected_frames')}"
    )
    lines.append(
        f"  Frames   : processed={summary.get('frames_processed', 0)} "
        f"dropped={summary.get('dropped_frames', 0)} avg_fps={summary.get('avg_fps', 0.0)}"
    )
    lines.append(
        f"  Leaves   : total={counts.get('leaves_total', 0)} "
        f"(accepted={counts.get('leaves_accepted', 0)}, "
        f"uncertain={counts.get('leaves_uncertain', 0)}, "
        f"rejected={counts.get('leaves_rejected', 0)})"
    )

    species = counts.get("species") or {}
    if species:
        sp_str = ", ".join(f"{k}={v}" for k, v in species.items())
        lines.append(f"  Species  : {sp_str}")
    diseases = counts.get("diseases") or {}
    if diseases:
        dis_str = ", ".join(f"{k}={v}" for k, v in diseases.items())
        lines.append(
            f"  Diseases : {dis_str} (severity_unavailable={counts.get('severity_unavailable', 0)})"
        )

    if timings:
        stage_parts = [
            f"{st}={vals.get('mean', 0):.1f}/{vals.get('p95', 0):.1f}ms"
            for st, vals in timings.items()
            if isinstance(vals, dict)
        ]
        if stage_parts:
            lines.append("  Timings  : " + ", ".join(stage_parts) + " (mean/p95)")

    if problems:
        lines.append("Problems:")
        for prob in problems:
            lvl = prob.get("level", "INFO")
            code = prob.get("code", "UNKNOWN")
            cnt = prob.get("count", 1)
            msg = prob.get("message", "")
            lines.append(f"  [{lvl}] {code} (x{cnt}): {msg}")
    else:
        lines.append("Problems: none")

    if log_path is not None:
        tail = _tail_error_lines(log_path)
        if tail:
            lines.append(f"Recent error/warning lines from {log_path.name}:")
            for ln in tail:
                lines.append(f"  {ln}")

    return "\n".join(lines)


@runs_app.command("check")
def check_run(
    out_dir: Annotated[
        Path,
        typer.Argument(help="Run output directory (or path to run_summary.json)."),
    ],
) -> None:
    """Print a readable diagnostic verdict for a completed, interrupted, or failed run."""
    summary_path = _resolve_summary_path(out_dir)
    if not summary_path.is_file():
        typer.echo(f"Error: run summary not found at {summary_path}", err=True)
        raise typer.Exit(code=2)

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        typer.echo(f"Error: failed to read {summary_path}: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    log_path = summary_path.parent / "run.log"
    typer.echo(format_run_check(summary, log_path=log_path if log_path.is_file() else None))

    if str(summary.get("status", "")).lower() != "ok":
        raise typer.Exit(code=1)


@runs_app.command("list")
def list_runs(
    runs_dir: Annotated[
        Path,
        typer.Argument(help="Directory to scan for run_summary.json files."),
    ] = Path("runs"),
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Maximum number of recent runs to show."),
    ] = 20,
) -> None:
    """List recent runs under `runs_dir` with status, frames, FPS, and problem count."""
    if not runs_dir.exists():
        typer.echo(f"No runs found (directory does not exist: {runs_dir}).")
        return

    rows: list[tuple[str, str, str, str, int, float, int]] = []
    for sp in runs_dir.rglob("run_summary.json"):
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        start_utc = str(data.get("start_time_utc") or "")
        try:
            rel = sp.parent.relative_to(runs_dir).as_posix() or "."
        except ValueError:
            rel = str(sp.parent)
        status = str(data.get("status", "unknown"))
        level = str(data.get("level", "?"))
        frames = int(data.get("frames_processed", 0))
        fps = float(data.get("avg_fps", 0.0))
        n_probs = len(data.get("problems") or [])
        rows.append((start_utc, rel, status, level, frames, fps, n_probs))

    if not rows:
        typer.echo(f"No run_summary.json files found under {runs_dir}.")
        return

    rows.sort(key=lambda r: r[0], reverse=True)
    rows = rows[: max(1, limit)]

    header = (
        f"{'RUN':<28} {'STATUS':<12} {'LVL':<4} {'FRAMES':>8} "
        f"{'FPS':>7} {'PROBLEMS':>8}  START (UTC)"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for start_utc, rel, status, level, frames, fps, n_probs in rows:
        short_ts = start_utc[:19].replace("T", " ") if start_utc else "-"
        typer.echo(
            f"{rel:<28} {status:<12} {level:<4} {frames:>8d} {fps:>7.1f} {n_probs:>8d}  {short_ts}"
        )
