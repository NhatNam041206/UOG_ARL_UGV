"""Progress bar, structured stage logging, and per-run problem summary for `leafbot run`.

Zero new third-party dependencies: uses Python standard library (`logging`, `array`, `json`,
`subprocess`, `traceback`) so it works identically in Windows PowerShell and WSL terminals.
"""

from __future__ import annotations

import array
import csv
import importlib.metadata
import json
import logging
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from leafbot import __version__ as LEAFBOT_VERSION
from leafbot.core.types import FrameResult

LOGGER_NAME = "leafbot"
SUMMARY_SCHEMA_VERSION = 1
LOW_FPS_THRESHOLD = 5.0
LOW_FPS_MIN_FRAMES = 5
PERIODIC_LOG_INTERVAL_S = 10.0

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_LOG_DATEFMT = "%H:%M:%S"


def format_duration(seconds: float) -> str:
    """Format non-negative seconds as `MM:SS` or `HH:MM:SS`."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def relative_path_label(raw: str | Path | None) -> str | None:
    """Return a repo/cwd-relative POSIX path when inside cwd, otherwise the original string."""
    if raw is None or not str(raw).strip():
        return None
    p = Path(raw)
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        return str(raw)


def probe_source_info(source: Any, *, max_frames: int | None = None) -> dict[str, Any]:
    """Read-only best-effort metadata for a source plugin before iteration starts."""
    src_type = getattr(source, "name", type(source).__name__)
    cfg = getattr(source, "cfg", None)
    cfg_max = getattr(cfg, "max_frames", None) if cfg is not None else None

    eff_cap: int | None = None
    for cap_val in (cfg_max, max_frames):
        if cap_val is not None:
            eff_cap = cap_val if eff_cap is None else min(eff_cap, cap_val)

    info: dict[str, Any] = {
        "type": src_type,
        "path": getattr(cfg, "path", None) if cfg is not None else None,
        "device": getattr(cfg, "device", None)
        if src_type == "camera" and cfg is not None
        else None,
        "width": getattr(cfg, "width", None) if cfg is not None else None,
        "height": getattr(cfg, "height", None) if cfg is not None else None,
        "fps": getattr(cfg, "fps", None) if cfg is not None else None,
        "frame_count": None,
        "expected_frames": None,
        "paced": bool(getattr(cfg, "pace", False)) if cfg is not None else False,
    }

    if src_type == "video" and info["path"]:
        vp = Path(str(info["path"]))
        if vp.is_file():
            cap = cv2.VideoCapture(str(vp))
            try:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    raw_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
                    if info["width"] is None and w > 0:
                        info["width"] = w
                    if info["height"] is None and h > 0:
                        info["height"] = h
                    info["fps"] = round(raw_fps, 3) if raw_fps > 0 else 30.0
                    if raw_count > 0:
                        info["frame_count"] = raw_count
                        info["expected_frames"] = (
                            min(raw_count, eff_cap) if eff_cap is not None else raw_count
                        )
            finally:
                cap.release()
    elif src_type == "folder" and hasattr(source, "list_files"):
        try:
            n_files = len(source.list_files())
            info["frame_count"] = n_files
            info["expected_frames"] = min(n_files, eff_cap) if eff_cap is not None else n_files
        except Exception:
            pass
    elif src_type == "replay" and info["path"]:
        index_path = Path(str(info["path"])) / "index.csv"
        if index_path.is_file():
            try:
                with index_path.open("r", encoding="utf-8", newline="") as fh:
                    n_rows = sum(1 for _ in csv.DictReader(fh))
                info["frame_count"] = n_rows
                info["expected_frames"] = min(n_rows, eff_cap) if eff_cap is not None else n_rows
            except Exception:
                pass
    elif src_type == "image":
        info["frame_count"] = 1

    return info


def collect_versions() -> dict[str, str | None]:
    """Collect runtime package versions without failing if optional packages are absent."""
    versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "leafbot": LEAFBOT_VERSION,
        "opencv": getattr(cv2, "__version__", None),
        "onnxruntime": None,
        "openvino": None,
    }
    for pkg in ("onnxruntime", "openvino"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def detect_git_commit(cwd: Path | None = None) -> str | None:
    """Return short HEAD git commit hash if available; never raise."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            return val or None
    except Exception:
        pass
    return None


class RunProgress:
    """Throttled ASCII progress bar / counter for stderr (TTY and non-TTY safe)."""

    def __init__(
        self,
        *,
        total: int | None,
        enabled: bool = True,
        level: str = "L1",
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        min_interval_s: float = 0.25,
        non_tty_interval_s: float = 5.0,
        bar_width: int = 24,
    ) -> None:
        self.total: int | None = total if (total is not None and total > 0) else None
        self.enabled: bool = enabled
        self.level: str = level
        self.stream: TextIO = stream if stream is not None else sys.stderr
        if is_tty is None:
            try:
                self.is_tty = bool(self.stream.isatty())
            except Exception:
                self.is_tty = False
        else:
            self.is_tty = is_tty
        self.min_interval_s: float = max(0.0, float(min_interval_s))
        self.non_tty_interval_s: float = max(0.0, float(non_tty_interval_s))
        self.bar_width: int = max(8, int(bar_width))

        self.start_time: float = time.monotonic()
        self.frames_done: int = 0
        self.leaves_seen: int = 0
        self.species_counts: Counter[str] = Counter()

        self._last_draw_t: float = 0.0
        self._last_drawn_frames: int = -1
        self._line_active: bool = False
        self._max_line_len: int = 0

    def update(self, result: FrameResult, *, now: float | None = None) -> None:
        """Advance progress counts from one FrameResult and draw if interval elapsed."""
        self.frames_done += 1
        self.leaves_seen += len(result.detections)
        if self.level != "L1":
            for det in result.detections:
                if det.species is not None:
                    self.species_counts[det.species.species] += 1

        if not self.enabled:
            return

        t = time.monotonic() if now is None else now
        interval = self.min_interval_s if self.is_tty else self.non_tty_interval_s
        is_first = self._last_drawn_frames < 0
        is_complete = self.total is not None and self.frames_done >= self.total
        if is_first or is_complete or (t - self._last_draw_t) >= interval:
            self._draw(now=t)

    def format_line(self, *, now: float | None = None) -> str:
        """Render the single-line progress bar or counter string."""
        t = time.monotonic() if now is None else now
        elapsed = max(1e-6, t - self.start_time)
        fps = self.frames_done / elapsed

        counts_str = f"leaves={self.leaves_seen}"
        if self.level != "L1":
            c = self.species_counts.get("coffee", 0)
            u = self.species_counts.get("uncertain", 0)
            o = self.species_counts.get("other", 0)
            counts_str += f" (coffee={c} unc={u} other={o})"

        if self.total is not None:
            ratio = min(1.0, max(0.0, self.frames_done / self.total))
            pct = ratio * 100.0
            filled = int(round(ratio * self.bar_width))
            bar = "#" * filled + "." * (self.bar_width - filled)
            rem_frames = max(0, self.total - self.frames_done)
            eta_str = format_duration(rem_frames / fps) if fps > 1e-6 else "--:--"
            return (
                f"[{bar}] {self.frames_done}/{self.total} ({pct:5.1f}%) | "
                f"{fps:5.1f} fps | {format_duration(elapsed)} < {eta_str} | {counts_str}"
            )
        return (
            f"Frames: {self.frames_done} | {fps:5.1f} fps | "
            f"{format_duration(elapsed)} | {counts_str}"
        )

    def _draw(self, *, now: float) -> None:
        line = self.format_line(now=now)
        self._last_draw_t = now
        self._last_drawn_frames = self.frames_done
        if self.is_tty:
            pad = max(0, self._max_line_len - len(line))
            self._max_line_len = max(self._max_line_len, len(line))
            self.stream.write(f"\r{line}{' ' * pad}")
            self.stream.flush()
            self._line_active = True
        else:
            self.stream.write(f"{line}\n")
            self.stream.flush()
            self._line_active = False

    def clear_line(self) -> None:
        """Erase the active `\r` line on TTY before writing a log line so output never garbles."""
        if self.enabled and self.is_tty and self._line_active:
            self.stream.write(f"\r{' ' * self._max_line_len}\r")
            self.stream.flush()
            self._line_active = False

    def finish(self, *, now: float | None = None) -> None:
        """Emit the final progress state cleanly terminated with a newline."""
        if not self.enabled:
            return
        t = time.monotonic() if now is None else now
        if self.frames_done > 0 and self._last_drawn_frames != self.frames_done:
            self._draw(now=t)
        if self.is_tty and self._line_active:
            self.stream.write("\n")
            self.stream.flush()
            self._line_active = False


class ProgressAwareStreamHandler(logging.StreamHandler):
    """StreamHandler that clears an active TTY progress line before emitting a log record."""

    def __init__(self, stream: TextIO | None = None, progress: RunProgress | None = None) -> None:
        super().__init__(stream if stream is not None else sys.stderr)
        self.progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if self.progress is not None:
            self.progress.clear_line()
        super().emit(record)


@dataclass
class RunLogContext:
    """Manages console + per-run `<out>/run.log` logging handlers for one `leafbot run`."""

    console_level: int = logging.INFO
    log_file: Path | None = None
    progress: RunProgress | None = None
    stream: TextIO | None = None
    _logger: logging.Logger = field(init=False)
    _console_handler: ProgressAwareStreamHandler = field(init=False)
    _file_handler: logging.FileHandler | None = field(default=None, init=False)
    _prev_level: int = field(default=logging.NOTSET, init=False)
    _prev_propagate: bool = field(default=True, init=False)

    def __enter__(self) -> RunLogContext:
        self._logger = logging.getLogger(LOGGER_NAME)
        self._prev_level = self._logger.level
        self._prev_propagate = self._logger.propagate
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False

        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)
        self._console_handler = ProgressAwareStreamHandler(
            stream=self.stream if self.stream is not None else sys.stderr,
            progress=self.progress,
        )
        self._console_handler.setLevel(self.console_level)
        self._console_handler.setFormatter(formatter)
        self._logger.addHandler(self._console_handler)

        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(self.log_file, mode="w", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            self._logger.addHandler(fh)
            self._file_handler = fh
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._logger.removeHandler(self._console_handler)
        try:
            self._console_handler.flush()
        except Exception:
            pass
        if self._file_handler is not None:
            self._logger.removeHandler(self._file_handler)
            try:
                self._file_handler.flush()
                self._file_handler.close()
            except Exception:
                pass
        self._logger.setLevel(self._prev_level)
        self._logger.propagate = self._prev_propagate


class RunMetricsTracker:
    """Streaming per-run stats & problem collector using compact float32 arrays."""

    def __init__(
        self,
        *,
        command_line: list[str],
        config_path: str | None,
        config_hash_val: str,
        level: str,
        mode: str,
        low_fps_threshold: float = LOW_FPS_THRESHOLD,
    ) -> None:
        self.command_line = list(command_line)
        self.config_path = config_path
        self.config_hash = config_hash_val
        self.level = level
        self.mode = mode
        self.low_fps_threshold = float(low_fps_threshold)

        self.start_utc: str = datetime.now(UTC).isoformat()
        self.start_mono: float = time.monotonic()
        self.source_info: dict[str, Any] = {}
        self.stages_info: dict[str, Any] = {}
        self.outputs: dict[str, Any] = {}

        self.frames_processed: int = 0
        self.dropped_frames: int = 0
        self.leaves_total: int = 0
        self.leaves_accepted: int = 0
        self.leaves_uncertain: int = 0
        self.leaves_rejected: int = 0
        self.species_counts: Counter[str] = Counter()
        self.disease_counts: Counter[str] = Counter()
        self.severity_unavailable: int = 0

        self._stage_samples: dict[str, array.array] = {}
        self._problems: list[dict[str, Any]] = []
        self._problem_keys: set[str] = set()

    def record_frame(self, result: FrameResult) -> None:
        """Accumulate streaming counts and per-stage timings from one FrameResult."""
        self.frames_processed += 1
        if self.source_info.get("width") is None or self.source_info.get("height") is None:
            h, w = result.frame.image.shape[:2]
            self.source_info["width"] = int(w)
            self.source_info["height"] = int(h)
        if self.source_info.get("fps") is None:
            meta_fps = result.frame.meta.get("fps")
            if isinstance(meta_fps, (int, float)) and meta_fps > 0:
                self.source_info["fps"] = round(float(meta_fps), 3)

        for stage, ms in result.timings_ms.items():
            buf = self._stage_samples.get(stage)
            if buf is None:
                buf = array.array("f")
                self._stage_samples[stage] = buf
            buf.append(float(ms))

        for det in result.detections:
            self.leaves_total += 1
            if det.status == "accepted":
                self.leaves_accepted += 1
            elif det.status == "uncertain":
                self.leaves_uncertain += 1
            else:
                self.leaves_rejected += 1
            if det.species is not None:
                self.species_counts[det.species.species] += 1
            if det.health is not None:
                for label in det.health.disease.diseases:
                    self.disease_counts[label] += 1
                if det.health.severity.severity_grade is None:
                    self.severity_unavailable += 1

    def add_problem(
        self,
        *,
        level: str,
        code: str,
        message: str,
        count: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append a structured problem entry (deduplicated by code unless distinct)."""
        entry: dict[str, Any] = {
            "level": level.upper(),
            "code": code,
            "message": message,
            "count": int(count),
        }
        if extra:
            entry.update(extra)
        self._problems.append(entry)
        self._problem_keys.add(code)

    def record_exception(self, exc: BaseException, *, phase: str) -> None:
        """Classify an exception into structured problem codes plus an EXCEPTION record."""
        exc_type = type(exc).__name__
        msg = str(exc)
        tb = traceback.format_exc()
        low = msg.lower()

        load_stage = getattr(exc, "_leafbot_load_stage", None)
        if phase == "load" or load_stage is not None:
            stage_label = f" (stage={load_stage})" if load_stage else ""
            self.add_problem(
                level="ERROR",
                code="MODEL_LOAD_FAILED",
                message=f"Failed to load model{stage_label}: {msg}",
                count=1,
            )
        elif phase == "run":
            if (
                "not found" in low
                or "failed to open video" in low
                or "failed to open camera" in low
                or "requires a non-empty 'path'" in low
            ):
                self.add_problem(
                    level="ERROR",
                    code="SOURCE_OPEN_FAILED",
                    message=msg,
                    count=1,
                )
            elif "failed to decode" in low:
                self.add_problem(
                    level="ERROR",
                    code="FRAME_READ_FAILED",
                    message=msg,
                    count=1,
                )

        self.add_problem(
            level="ERROR",
            code="EXCEPTION",
            message=f"{exc_type}: {msg}",
            count=1,
            extra={"exception_type": exc_type, "traceback": tb},
        )

    def mean_timings_ms(self) -> dict[str, float]:
        """Return current mean ms per stage for periodic logging."""
        out: dict[str, float] = {}
        for stage, buf in self._stage_samples.items():
            if len(buf) > 0:
                arr = np.frombuffer(buf, dtype=np.float32)
                out[stage] = round(float(arr.mean()), 2)
        return out

    def stage_timing_stats(self) -> dict[str, dict[str, float]]:
        """Return `{stage: {mean, p95}}` in ms across all recorded frames."""
        out: dict[str, dict[str, float]] = {}
        for stage, buf in self._stage_samples.items():
            if len(buf) > 0:
                arr = np.frombuffer(buf, dtype=np.float32)
                out[stage] = {
                    "mean": round(float(arr.mean()), 3),
                    "p95": round(float(np.percentile(arr, 95)), 3),
                }
        return out

    def finalize_summary(
        self,
        *,
        status: str,
        dropped_frames: int = 0,
        frame_read_failures: int = 0,
        git_commit: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate post-run heuristics and return the full `run_summary.json` dict."""
        self.dropped_frames = int(dropped_frames)
        wall_s = max(1e-6, time.monotonic() - self.start_mono)
        end_utc = datetime.now(UTC).isoformat()
        avg_fps = self.frames_processed / wall_s if self.frames_processed > 0 else 0.0

        if frame_read_failures > 0 and "FRAME_READ_FAILED" not in self._problem_keys:
            self.add_problem(
                level="WARNING",
                code="FRAME_READ_FAILED",
                message=f"Source reported {frame_read_failures} failed frame read(s).",
                count=frame_read_failures,
            )

        expected = self.source_info.get("expected_frames")
        if (
            status == "ok"
            and self.mode == "sync"
            and isinstance(expected, int)
            and expected > 0
            and self.frames_processed != expected
        ):
            self.add_problem(
                level="WARNING",
                code="FRAME_COUNT_MISMATCH",
                message=(
                    f"Expected {expected} frame(s) from source, processed {self.frames_processed}."
                ),
                count=abs(expected - self.frames_processed),
            )

        if status == "ok" and self.frames_processed > 0 and self.leaves_total == 0:
            self.add_problem(
                level="WARNING",
                code="NO_DETECTIONS_IN_RUN",
                message=f"No leaves detected across {self.frames_processed} processed frame(s).",
                count=self.frames_processed,
            )

        if self.dropped_frames > 0:
            self.add_problem(
                level="WARNING",
                code="DROPPED_FRAMES",
                message=f"Dropped {self.dropped_frames} stale frame(s) in {self.mode} mode.",
                count=self.dropped_frames,
            )

        if (
            status == "ok"
            and not self.source_info.get("paced", False)
            and self.frames_processed >= LOW_FPS_MIN_FRAMES
            and avg_fps < self.low_fps_threshold
        ):
            self.add_problem(
                level="WARNING",
                code="LOW_FPS",
                message=(
                    f"Mean throughput {avg_fps:.2f} FPS is below "
                    f"threshold {self.low_fps_threshold:.1f} FPS."
                ),
                count=1,
            )

        return {
            "schema": SUMMARY_SCHEMA_VERSION,
            "status": status,
            "start_time_utc": self.start_utc,
            "end_time_utc": end_utc,
            "wall_seconds": round(wall_s, 3),
            "command_line": self.command_line,
            "config_path": self.config_path,
            "config_hash": self.config_hash,
            "level": self.level,
            "mode": self.mode,
            "git_commit": git_commit if git_commit is not None else detect_git_commit(),
            "versions": collect_versions(),
            "source": dict(self.source_info),
            "stages": dict(self.stages_info),
            "frames_processed": self.frames_processed,
            "dropped_frames": self.dropped_frames,
            "avg_fps": round(avg_fps, 3),
            "stage_timings_ms": self.stage_timing_stats(),
            "counts": {
                "leaves_total": self.leaves_total,
                "leaves_accepted": self.leaves_accepted,
                "leaves_uncertain": self.leaves_uncertain,
                "leaves_rejected": self.leaves_rejected,
                "species": dict(sorted(self.species_counts.items())),
                "diseases": dict(sorted(self.disease_counts.items())),
                "severity_unavailable": self.severity_unavailable,
            },
            "outputs": dict(self.outputs),
            "problems": list(self._problems),
        }


def write_run_summary(path: Path, summary: dict[str, Any]) -> Path:
    """Persist `run_summary.json` atomically with pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path
