"""CPU cost of the guard v2 stages for 5 boxes at 640x480 (AC-GUARD2-07) plus the full chain.

The person detector cost is reported separately. Uses real `wsl_v2` val frames resized to 640x480
and the OpenVINO INT8 detector for the end-to-end numbers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.confidence.box_refiner import BoxRefiner
from leafbot.confidence.leafness_guard import LeafnessGuard
from leafbot.confidence.persistence_gate import PersistenceGate
from leafbot.confidence.person_suppressor import PersonSuppressor
from leafbot.core.config import BoxRefinerConfig, PersistenceGateConfig, PersonSuppressorConfig
from leafbot.core.types import Detection, Frame
from scripts.guard2_common import DEFAULT_DATA_ROOT, DEFAULT_OUT, load_coco_split
from scripts.guard2_composite_bench import PERSON_ONNX
from scripts.guard2_fit import guard_cfg_from, v1_params

BOXES = [
    (40.0, 40.0, 220.0, 200.0),
    (240.0, 60.0, 420.0, 220.0),
    (430.0, 80.0, 600.0, 240.0),
    (80.0, 250.0, 280.0, 440.0),
    (320.0, 260.0, 540.0, 450.0),
]


def _stats(lat: list[float]) -> dict[str, float]:
    a = np.asarray(lat)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
    }


def _dets() -> list[Detection]:
    return [
        Detection(box_xyxy=b, score_raw=0.78, score_cal=0.78, track_id=i + 1)
        for i, b in enumerate(BOXES)
    ]


def _time(fn, frames: list[Frame], warm: int = 20) -> list[float]:
    for fr in frames[:warm]:
        fn(fr)
    out = []
    for fr in frames:
        t0 = time.perf_counter()
        fn(fr)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fit-json", type=Path, default=DEFAULT_OUT / "fit_eval.json")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    coco, _ = load_coco_split(DEFAULT_DATA_ROOT / "coco_val.json")
    frames: list[Frame] = []
    for i, im in enumerate(coco["images"][: args.n + 40]):
        img = cv2.imread(str(DEFAULT_DATA_ROOT / "images" / im["file_name"]))
        if img is None:
            continue
        frames.append(
            Frame(
                image=cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA),
                frame_id=i,
                timestamp=float(i),
                session_id="bench",
                camera_id="b",
                meta={"tracks": {j + 1: {"hits": 3, "misses": 0} for j in range(5)}},
            )
        )
    frames = frames[: args.n]
    fit = json.loads(args.fit_json.read_text()) if args.fit_json.exists() else None
    res: dict[str, Any] = {"n_frames": len(frames), "boxes_per_frame": 5}

    g1 = LeafnessGuard(guard_cfg_from(v1_params()))
    res["guard_v1"] = _stats(_time(lambda fr: g1.evaluate(_dets(), fr), frames))
    if fit:
        g2 = LeafnessGuard(guard_cfg_from(fit["params"]["v2_flatness"]))
        res["guard_v2_with_flatness"] = _stats(_time(lambda fr: g2.evaluate(_dets(), fr), frames))
        res["flatness_cue_extra_mean_ms"] = round(
            res["guard_v2_with_flatness"]["mean_ms"] - res["guard_v1"]["mean_ms"], 3
        )
    ref = BoxRefiner(BoxRefinerConfig(enabled=True))
    res["box_refiner"] = _stats(_time(lambda fr: ref.evaluate(_dets(), fr), frames))
    gate = PersistenceGate(PersistenceGateConfig(enabled=True))
    res["persistence_gate"] = _stats(_time(lambda fr: gate.evaluate(_dets(), fr), frames))
    cheap_total = res["box_refiner"]["mean_ms"] + res["persistence_gate"]["mean_ms"]
    cheap_total += res.get("flatness_cue_extra_mean_ms", 0.0)
    res["cheap_stages_extra_total_mean_ms"] = round(cheap_total, 3)

    sup = PersonSuppressor(
        PersonSuppressorConfig(enabled=True, weights=str(PERSON_ONNX), trigger="always", every_n=1)
    )
    res["person_detector_per_run"] = _stats(_time(lambda fr: sup.detect_persons(fr.image), frames))
    sup3 = PersonSuppressor(
        PersonSuppressorConfig(enabled=True, weights=str(PERSON_ONNX), trigger="always", every_n=3)
    )
    res["person_suppressor_every3_amortised"] = _stats(
        _time(lambda fr: sup3.evaluate(_dets(), fr), frames)
    )
    res["person_note"] = (
        "ONNX Runtime CPU, 2 threads, imgsz 320; amortised row runs the detector every 3rd frame"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cost_bench.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
