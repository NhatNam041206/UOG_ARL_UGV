"""Frame recorder writing JPEG frames and index.csv under a recording directory."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

import cv2

from leafbot.core.types import Frame


def resolve_recording_dir(session_id: str, base_dir: str | Path | None = None) -> Path:
    """Resolve `recordings/<session>/` under `base_dir`, `ARTIFACT_ROOT`, or current dir."""
    if base_dir is not None:
        return Path(base_dir) / session_id
    artifact_root = os.environ.get("ARTIFACT_ROOT")
    if artifact_root:
        return Path(artifact_root) / "recordings" / session_id
    return Path("recordings") / session_id


class FrameRecorder:
    """Writes frames from any source as JPEG files plus an `index.csv` manifest."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        jpeg_quality: int = 95,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.jpeg_quality = int(jpeg_quality)
        self._csv_file: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None
        self.frames_written: int = 0

    def open(self) -> None:
        """Create the output directory and open `index.csv` for writing."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.output_dir / "index.csv"
        self._csv_file = index_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._csv_file,
            fieldnames=["frame_id", "timestamp", "filename", "session_id", "camera_id"],
        )
        self._writer.writeheader()

    def write(self, frame: Frame) -> Path:
        """Write a single Frame to JPEG and append its metadata row to `index.csv`."""
        if self._writer is None:
            self.open()
        assert self._writer is not None

        filename = f"frame_{frame.frame_id:06d}.jpg"
        out_path = self.output_dir / filename
        ok = cv2.imwrite(
            str(out_path),
            frame.image,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError(f"Failed to write recorded JPEG frame: {out_path}")

        self._writer.writerow(
            {
                "frame_id": frame.frame_id,
                "timestamp": repr(float(frame.timestamp)),
                "filename": filename,
                "session_id": frame.session_id,
                "camera_id": frame.camera_id,
            }
        )
        self.frames_written += 1
        return out_path

    def close(self) -> None:
        """Flush and close `index.csv`."""
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._writer = None

    def __enter__(self) -> FrameRecorder:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def record_source(
    source: Iterable[Frame],
    output_dir: str | Path,
    *,
    jpeg_quality: int = 95,
    max_frames: int | None = None,
) -> Path:
    """Record frames from any FrameSource/iterable to `output_dir` and return its path."""
    with FrameRecorder(output_dir, jpeg_quality=jpeg_quality) as recorder:
        for idx, frame in enumerate(source):
            if max_frames is not None and idx >= max_frames:
                break
            recorder.write(frame)
    return Path(output_dir)
