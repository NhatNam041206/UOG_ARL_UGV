"""JSON Lines output sink implementing the motion-module output contract (schema 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TextIO

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import FrameResult

OUTPUT_SCHEMA_VERSION = 1


class JsonlSinkConfig(StrictConfig):
    """Strict configuration for the JSON Lines output sink."""

    type: Literal["jsonl"] = "jsonl"
    path: str = "runs/"
    filename: str = "results.jsonl"


def frame_result_to_record(result: FrameResult) -> dict[str, Any]:
    """Serialize a FrameResult into the versioned JSON contract (design plan section 2.3)."""
    leaves: list[dict[str, Any]] = []
    for det in result.detections:
        conf = det.score_cal if det.score_cal is not None else det.score_raw
        leaf_item: dict[str, Any] = {
            "id": det.track_id,
            "box": [round(float(v), 2) for v in det.box_xyxy],
            "conf": round(float(conf), 4),
            "status": det.status,
        }
        if det.reject_reason is not None:
            leaf_item["reason"] = det.reject_reason
        leaves.append(leaf_item)

    record: dict[str, Any] = {
        "schema": OUTPUT_SCHEMA_VERSION,
        "frame_id": result.frame.frame_id,
        "ts": round(float(result.frame.timestamp), 6),
        "session": result.frame.session_id,
        "status": result.frame_status,
        "leaves": leaves,
        "latency_ms": round(float(result.timings_ms.get("total", 0.0)), 3),
        "backend": result.backend,
    }
    if result.frame_reject_reason is not None:
        record["reason"] = result.frame_reject_reason
    return record


@SINKS.register("jsonl", config_model=JsonlSinkConfig)
class JsonlSink:
    """Writes one JSON line per frame matching the motion-module contract."""

    name = "jsonl"
    config_model = JsonlSinkConfig

    def __init__(self, cfg: JsonlSinkConfig) -> None:
        self.cfg = cfg
        raw_path = Path(cfg.path)
        self.output_path = (
            raw_path if raw_path.suffix.lower() == ".jsonl" else raw_path / cfg.filename
        )
        self._file: TextIO | None = None

    def _ensure_open(self) -> TextIO:
        if self._file is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.output_path.open("w", encoding="utf-8")
        return self._file

    def write(self, result: FrameResult) -> None:
        """Append one contract JSON line for `result`."""
        fh = self._ensure_open()
        record = frame_result_to_record(result)
        fh.write(json.dumps(record, ensure_ascii=True) + "\n")
        fh.flush()

    def close(self) -> None:
        """Close the JSONL output file handle."""
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
