"""Frame sampler: extract frames at target FPS from video files or recorded sessions (P2.4)."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class SampledFrame:
    """Metadata for one frame extracted by `sample_video_frames` or `sample_recording_frames`."""

    frame_id: int
    src_frame_idx: int
    timestamp_s: float
    filename: str
    path: Path
    session_id: str


@dataclass(frozen=True)
class SampleResult:
    """Summary returned after sampling frames."""

    out_dir: Path
    index_csv: Path
    frames: list[SampledFrame]
    source_fps: float
    target_fps: float


def _write_frames_csv(frames: list[SampledFrame], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_id", "src_frame_idx", "timestamp_s", "filename", "session_id"],
        )
        writer.writeheader()
        for item in frames:
            writer.writerow(
                {
                    "frame_id": item.frame_id,
                    "src_frame_idx": item.src_frame_idx,
                    "timestamp_s": f"{item.timestamp_s:.6f}",
                    "filename": item.filename,
                    "session_id": item.session_id,
                }
            )
    return csv_path


def sample_video_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    target_fps: float = 2.0,
    session_id: str | None = None,
    max_frames: int | None = None,
    jpeg_quality: int = 95,
) -> SampleResult:
    """Extract frames from a video file at `target_fps` into `out_dir` with `frames.csv`."""
    if target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    vid_path = Path(video_path)
    if not vid_path.is_file():
        raise FileNotFoundError(f"Video file not found: {vid_path}")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    sess = session_id or vid_path.stem

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {vid_path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.0:
            src_fps = 30.0
        interval_s = 1.0 / float(target_fps)
        next_sample_t = 0.0

        sampled: list[SampledFrame] = []
        src_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = src_idx / src_fps
            if ts + 1e-9 >= next_sample_t:
                fid = len(sampled)
                filename = f"{sess}_{fid:06d}.jpg"
                out_path = dest / filename
                if not cv2.imwrite(
                    str(out_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                ):
                    raise RuntimeError(f"Failed to write sampled frame: {out_path}")
                sampled.append(
                    SampledFrame(
                        frame_id=fid,
                        src_frame_idx=src_idx,
                        timestamp_s=ts,
                        filename=filename,
                        path=out_path,
                        session_id=sess,
                    )
                )
                while next_sample_t <= ts + 1e-9:
                    next_sample_t += interval_s
                if max_frames is not None and len(sampled) >= max_frames:
                    break
            src_idx += 1
    finally:
        cap.release()

    index_csv = _write_frames_csv(sampled, dest / "frames.csv")
    return SampleResult(
        out_dir=dest,
        index_csv=index_csv,
        frames=sampled,
        source_fps=src_fps,
        target_fps=float(target_fps),
    )


def sample_recording_frames(
    recording_dir: str | Path,
    out_dir: str | Path,
    *,
    target_fps: float = 2.0,
    session_id: str | None = None,
    max_frames: int | None = None,
) -> SampleResult:
    """Sample frames at `target_fps` from a `FrameRecorder` directory (`index.csv` + JPEGs)."""
    if target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    rec_dir = Path(recording_dir)
    index_path = rec_dir / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Recording index.csv not found: {index_path}")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    interval_s = 1.0 / float(target_fps)

    with index_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    sampled: list[SampledFrame] = []
    first_ts: float | None = None
    next_rel_t = 0.0
    timestamps: list[float] = []

    for row_idx, row in enumerate(rows):
        ts = float(row["timestamp"])
        timestamps.append(ts)
        if first_ts is None:
            first_ts = ts
        rel_t = ts - first_ts
        if rel_t + 1e-9 >= next_rel_t:
            src_img = rec_dir / str(row["filename"])
            if not src_img.is_file():
                continue
            fid = len(sampled)
            sess = session_id or str(row.get("session_id") or rec_dir.name)
            filename = f"{sess}_{fid:06d}{src_img.suffix.lower() or '.jpg'}"
            out_path = dest / filename
            shutil.copy2(src_img, out_path)
            sampled.append(
                SampledFrame(
                    frame_id=fid,
                    src_frame_idx=int(row.get("frame_id", row_idx)),
                    timestamp_s=rel_t,
                    filename=filename,
                    path=out_path,
                    session_id=sess,
                )
            )
            while next_rel_t <= rel_t + 1e-9:
                next_rel_t += interval_s
            if max_frames is not None and len(sampled) >= max_frames:
                break

    if len(timestamps) >= 2 and (timestamps[-1] - timestamps[0]) > 0.0:
        est_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    else:
        est_fps = float(target_fps)

    index_csv = _write_frames_csv(sampled, dest / "frames.csv")
    return SampleResult(
        out_dir=dest,
        index_csv=index_csv,
        frames=sampled,
        source_fps=est_fps,
        target_fps=float(target_fps),
    )
