"""Training progress tracker CLI and resilient polling loop.

Polls `<artifact-root>/runs/train/*` (read-only on run folders), writes atomic progress
reports (`progress.json`, `progress.md`, `history.csv`, `progress.html`, and optional
`curves.png`) into `--out` (default `<artifact-root>/reports/progress`), and optionally
sends deduplicated updates to an orchestrator pane via `herdr agent prompt`.

Examples:
    # Single snapshot from Windows pointing to WSL ext4 artifact root (read-only on runs)
    python scripts/track_training.py \\
      --artifact-root \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\artifacts \\
      --sweep \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\sweeps\\s1_local_nano.yaml \\
      --sweep \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\sweeps\\s2_local_small.yaml \\
      --once

    # Continuous 15-minute loop with orchestrator notifications and log file
    python scripts/track_training.py \\
      --artifact-root \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\artifacts \\
      --sweep \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\sweeps\\s1_local_nano.yaml \\
      --sweep \\\\wsl$\\Ubuntu-22.04\\home\\nhatnam\\leafbot-run\\sweeps\\s2_local_small.yaml \\
      --interval-min 15 --notify-herdr w3:p4 --log-file D:\\GW_UNIVERSITY\\ARL\\UGV\\tracker.log
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked directly as `python scripts/track_training.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from leafbot.train.progress import (  # noqa: E402
    DEFAULT_HERDR_TIMEOUT_S,
    format_progress_line,
    run_tracker_tick,
)

logger = logging.getLogger("leafbot.track_training")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `scripts/track_training.py`."""
    parser = argparse.ArgumentParser(
        prog="track_training.py",
        description=(
            "Poll leafbot training runs, write atomic progress reports/charts, "
            "and optionally notify an orchestrator pane via herdr."
        ),
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Artifact root containing runs/train/* (defaults to $ARTIFACT_ROOT).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for progress reports (default: <artifact-root>/reports/progress).",
    )
    parser.add_argument(
        "--sweep",
        action="append",
        type=Path,
        default=None,
        help="Sweep YAML path for queue ETA and chain_done tracking (repeatable).",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help="Override dataset_version when expanding --sweep YAMLs (auto-inferred if omitted).",
    )
    parser.add_argument(
        "--interval-min",
        type=int,
        choices=(15, 30),
        default=15,
        help="Polling interval in minutes (15 or 30; default: 15).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single tick and exit immediately.",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Stop after this many ticks (useful for bounded runs and tests).",
    )
    parser.add_argument(
        "--stale-after-min",
        type=float,
        default=30.0,
        help="Mark a running run stale when heartbeat age exceeds this many minutes (default: 30).",
    )
    parser.add_argument(
        "--notify-herdr",
        type=str,
        default=None,
        help="Optional herdr target pane (e.g. w3:p4) for TRAIN_PROGRESS / TRAIN_EVENT alerts.",
    )
    parser.add_argument(
        "--herdr-timeout-s",
        type=float,
        default=DEFAULT_HERDR_TIMEOUT_S,
        help="Timeout in seconds for each herdr notification call (default: 15).",
    )
    parser.add_argument(
        "--wsl-distro",
        type=str,
        default=None,
        help="WSL distro name for /proc/meminfo from Windows (auto-detected from UNC path).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional path to append timestamped tracker logs.",
    )
    return parser


def _configure_logging(log_file: Path | None) -> None:
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%dT%H:%M:%S%z")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Avoid duplicating handlers if main() is invoked multiple times in-process.
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    root_logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)


def run_tracker_loop(
    *,
    artifact_root: Path,
    out_dir: Path | None = None,
    sweeps: Sequence[Path] | None = None,
    dataset_version: str | None = None,
    interval_s: float = 900.0,
    once: bool = False,
    max_ticks: int | None = None,
    stale_after_s: float = 1800.0,
    notify_herdr: str | None = None,
    herdr_timeout_s: float = DEFAULT_HERDR_TIMEOUT_S,
    wsl_distro: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    tick_fn: Callable[..., Any] = run_tracker_tick,
) -> int:
    """Run the polling loop, surviving per-tick errors and honoring `--once`/`--max-ticks`."""
    effective_max = 1 if once else max_ticks
    if effective_max is not None and effective_max <= 0:
        return 0

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Received signal %s; stopping tracker after current step.", signum)
        stop_requested = True

    try:
        signal.signal(signal.SIGTERM, _handle_signal)
    except (ValueError, OSError, AttributeError):
        pass

    ticks = 0
    sweep_list = list(sweeps) if sweeps else None
    resolved_out = out_dir if out_dir is not None else (artifact_root / "reports" / "progress")

    logger.info(
        "Tracker started (pid=%s, artifact_root=%s, out=%s, interval_s=%.0f, notify=%s)",
        os.getpid(),
        artifact_root,
        resolved_out,
        interval_s,
        notify_herdr or "disabled",
    )

    while not stop_requested:
        ticks += 1
        try:
            snapshot, outputs, sent = tick_fn(
                artifact_root,
                out_dir=resolved_out,
                sweeps=sweep_list,
                dataset_version=dataset_version,
                stale_after_s=stale_after_s,
                notify_herdr=notify_herdr,
                wsl_distro=wsl_distro,
                herdr_timeout_s=herdr_timeout_s,
            )
            summary_line = format_progress_line(snapshot)
            logger.info(
                "Tick %d complete: %s | files=%s | sent=%d",
                ticks,
                summary_line,
                [k for k, v in outputs.items() if v is not None],
                len(sent),
            )
        except KeyboardInterrupt:
            logger.info("Interrupted by user; exiting.")
            return 0
        except Exception:
            logger.exception("Tick %d failed; continuing on next interval.", ticks)

        if effective_max is not None and ticks >= effective_max:
            break
        if stop_requested:
            break

        try:
            sleep_fn(interval_s)
        except KeyboardInterrupt:
            logger.info("Interrupted during sleep; exiting.")
            return 0

    logger.info("Tracker exited cleanly after %d tick(s).", ticks)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    artifact_root = args.artifact_root
    if artifact_root is None:
        env_root = os.environ.get("ARTIFACT_ROOT")
        if not env_root:
            parser.error("--artifact-root is required when ARTIFACT_ROOT is not set.")
        artifact_root = Path(env_root)

    _configure_logging(args.log_file)
    return run_tracker_loop(
        artifact_root=artifact_root,
        out_dir=args.out,
        sweeps=args.sweep,
        dataset_version=args.dataset_version,
        interval_s=float(args.interval_min) * 60.0,
        once=bool(args.once),
        max_ticks=args.max_ticks,
        stale_after_s=float(args.stale_after_min) * 60.0,
        notify_herdr=args.notify_herdr,
        herdr_timeout_s=float(args.herdr_timeout_s),
        wsl_distro=args.wsl_distro,
    )


if __name__ == "__main__":
    raise SystemExit(main())
