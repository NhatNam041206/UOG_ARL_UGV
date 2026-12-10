"""JSON Lines output sink implementing the motion-module output contract (schema 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TextIO

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import FrameResult

OUTPUT_SCHEMA_VERSION = 1
OUTPUT_SCHEMA_V2 = 2


class JsonlSinkConfig(StrictConfig):
    """Strict configuration for the JSON Lines output sink."""

    type: Literal["jsonl"] = "jsonl"
    path: str = "runs/"
    filename: str = "results.jsonl"


def frame_result_to_record(result: FrameResult) -> dict[str, Any]:
    """Serialize a FrameResult into versioned JSON (schema 1 at L1, schema 2 at L2+)."""
    is_v2 = result.level != "L1"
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

        if is_v2:
            if det.species is not None:
                leaf_item["species"] = det.species.species
                leaf_item["species_conf"] = (
                    round(float(det.species.species_conf), 4)
                    if det.species.species_conf is not None
                    else None
                )
                leaf_item["species_status"] = det.species.status
                if det.species.demo:
                    leaf_item["species_demo"] = True
                if det.species.ood_score is not None:
                    leaf_item["ood_score"] = round(float(det.species.ood_score), 4)
            if det.mask_result is not None:
                leaf_item["leaf_area_px"] = int(det.mask_result.leaf_area_px)
                leaf_item["mask_quality"] = round(float(det.mask_result.mask_quality), 4)
                leaf_item["mask_status"] = det.mask_result.status
                if det.mask_result.reason is not None:
                    leaf_item["mask_reason"] = det.mask_result.reason
                if det.mask_result.rle is not None:
                    leaf_item["mask_rle"] = det.mask_result.rle
            if det.health is not None:
                leaf_item["disease"] = list(det.health.disease.diseases)
                leaf_item["disease_scores"] = {
                    k: round(float(v), 4) for k, v in det.health.disease.scores.items()
                }
                leaf_item["disease_conf"] = round(float(det.health.disease.disease_conf), 4)
                leaf_item["severity_pct"] = (
                    round(float(det.health.severity.severity_pct), 2)
                    if det.health.severity.severity_pct is not None
                    else None
                )
                leaf_item["severity_grade"] = (
                    int(det.health.severity.severity_grade)
                    if det.health.severity.severity_grade is not None
                    else None
                )
                leaf_item["severity_scale"] = det.health.severity.severity_scale
                if det.health.severity.reason is not None:
                    leaf_item["severity_reason"] = det.health.severity.reason
                leaf_item["health_status"] = det.health.status
                if det.health.reason is not None:
                    leaf_item["health_reason"] = det.health.reason
            if det.heavy_cache_age is not None:
                leaf_item["cache_age_frames"] = int(det.heavy_cache_age)
        leaves.append(leaf_item)

    record: dict[str, Any] = {
        "schema": OUTPUT_SCHEMA_V2 if is_v2 else OUTPUT_SCHEMA_VERSION,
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
    if is_v2:
        record["level"] = result.level
        record["timings_ms"] = {k: round(float(v), 3) for k, v in result.timings_ms.items()}
        if result.classifier_name:
            record["classifier"] = result.classifier_name
        if result.segmenter_name:
            record["segmenter"] = result.segmenter_name
        if result.health_name:
            record["health"] = result.health_name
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
