"""Reproducible CPU latency benchmark for Leafbot preprocess and ROI plugins (P5).

Measures pure `transform_image()` and full `process()` (including quality stats) latency
for preprocessing plugins, plus `extract()` latency for ROI plugins, on a deterministic
synthetic 640x480 BGR uint8 frame from `leafbot.testing.synth`.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

from leafbot.core.registry import PREPROCESSORS, ROIS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.testing.synth import generate_synthetic_frame

PREPROCESS_PRESETS: dict[str, tuple[str, dict[str, Any], int, int]] = {
    "none": ("none (P0)", {"method": "none"}, 5, 30),
    "clahe_lab": ("clahe_lab (P1)", {"method": "clahe_lab"}, 5, 30),
    "grayworld": ("grayworld (P2)", {"method": "grayworld"}, 5, 30),
    "auto_gamma": ("auto_gamma (P3)", {"method": "auto_gamma"}, 5, 30),
    "msrcr": ("msrcr (P4, fast_surround)", {"method": "msrcr", "fast_surround": True}, 2, 10),
    "msrcr_exact": ("msrcr (P4, exact_spatial)", {"method": "msrcr", "fast_surround": False}, 1, 3),
    "bilateral": (
        "bilateral (P5, bilateral)",
        {"method": "bilateral", "mode": "bilateral"},
        3,
        15,
    ),
    "nlmeans": ("bilateral (P5, nlmeans)", {"method": "bilateral", "mode": "nlmeans"}, 1, 3),
    "exg_mask": ("exg_mask (P6)", {"method": "exg_mask"}, 5, 30),
    "compose": (
        "compose (P7: gw+clahe)",
        {"method": "compose", "steps": [{"method": "grayworld"}, {"method": "clahe_lab"}]},
        5,
        30,
    ),
}

ROI_PRESETS: dict[str, tuple[str, dict[str, Any], int, int]] = {
    "full": ("full (R0)", {"type": "full"}, 5, 30),
    "static": (
        "static (R1, crop)",
        {"type": "static", "crop_xyxy": [0.05, 0.10, 0.95, 0.95], "normalized": True},
        5,
        30,
    ),
    "vegetation": ("vegetation (R2, pad=10%)", {"type": "vegetation", "pad_frac": 0.10}, 5, 30),
    "tiling": (
        "tiling (R4, 2x2 ov=0.2)",
        {"type": "tiling", "grid": [2, 2], "overlap": 0.20},
        5,
        30,
    ),
}


def _parse_csv_list(raw: str | None, valid_keys: dict[str, Any], kind: str) -> list[str]:
    if raw is None:
        return list(valid_keys)
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "skip":
        return []
    keys = [item.strip() for item in cleaned.split(",") if item.strip()]
    unknown = [k for k in keys if k not in valid_keys]
    if unknown:
        allowed = ", ".join(valid_keys)
        raise ValueError(f"Unknown {kind} plugin(s): {unknown}. Valid choices: {allowed}")
    return keys


def run_benchmark(
    *,
    plugins: list[str] | None = None,
    roi_plugins: list[str] | None = None,
    iters: int | None = None,
    warmup: int | None = None,
    seed: int = 42,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Run deterministic CPU latency benchmarks for selected preprocess and ROI plugins."""
    register_builtin_plugins()
    rng = np.random.default_rng(seed)
    img, _ = generate_synthetic_frame(rng, width=width, height=height, num_leaves=4)
    frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="bench", camera_id="cam0")

    selected_pre = list(PREPROCESS_PRESETS) if plugins is None else plugins
    selected_roi = list(ROI_PRESETS) if roi_plugins is None else roi_plugins

    pre_rows: list[dict[str, Any]] = []
    for key in selected_pre:
        label, cfg, def_warmup, def_iters = PREPROCESS_PRESETS[key]
        w_n = def_warmup if warmup is None else warmup
        i_n = def_iters if iters is None else iters
        plugin: Any = PREPROCESSORS.create(cfg["method"], cfg)
        for _ in range(w_n):
            plugin.transform_image(img)
            plugin.process(frame)

        x_times: list[float] = []
        for _ in range(i_n):
            t0 = time.perf_counter()
            plugin.transform_image(img)
            x_times.append((time.perf_counter() - t0) * 1000.0)

        p_times: list[float] = []
        for _ in range(i_n):
            t0 = time.perf_counter()
            plugin.process(frame)
            p_times.append((time.perf_counter() - t0) * 1000.0)

        xa = np.asarray(x_times, dtype=np.float64)
        pa = np.asarray(p_times, dtype=np.float64)
        xp50 = round(float(np.percentile(xa, 50)), 3)
        xp95 = round(float(np.percentile(xa, 95)), 3)
        pp50 = round(float(np.percentile(pa, 50)), 3)
        pp95 = round(float(np.percentile(pa, 95)), 3)
        pre_rows.append(
            {
                "key": key,
                "label": label,
                "warmup": w_n,
                "iters": i_n,
                "xform_p50_ms": xp50,
                "xform_p95_ms": xp95,
                "proc_p50_ms": pp50,
                "proc_p95_ms": pp95,
                "fits_10ms_xform": xp95 <= 10.0,
            }
        )

    roi_rows: list[dict[str, Any]] = []
    for key in selected_roi:
        label, cfg, def_warmup, def_iters = ROI_PRESETS[key]
        w_n = def_warmup if warmup is None else warmup
        i_n = def_iters if iters is None else iters
        plugin = ROIS.create(cfg["type"], cfg)
        crops: list[Any] = []
        for _ in range(w_n):
            crops = plugin.extract(frame)

        times: list[float] = []
        for _ in range(i_n):
            t0 = time.perf_counter()
            crops = plugin.extract(frame)
            times.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times, dtype=np.float64)
        roi_rows.append(
            {
                "key": key,
                "label": label,
                "warmup": w_n,
                "iters": i_n,
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "mean_ms": round(float(np.mean(arr)), 3),
                "crops": len(crops),
            }
        )

    return {
        "date_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "shape": list(img.shape),
        "dtype": str(img.dtype),
        "seed": seed,
        "preprocess": pre_rows,
        "roi": roi_rows,
    }


def format_report(data: dict[str, Any]) -> str:
    """Format benchmark results as aligned plain-text tables."""
    lines = [
        (
            f"Date (UTC): {data['date_utc']} | Host: {data['platform']} | "
            f"CPU: {data['cpu']} | Shape: {tuple(data['shape'])} {data['dtype']} | "
            f"Seed: {data['seed']}"
        ),
        "Note: Measured on a shared laptop CPU with no other tuning.",
    ]
    if data["preprocess"]:
        lines.extend(
            [
                "",
                "=== PREPROCESS PLUGINS (BGR uint8, CPU) ===",
                (
                    f"{'Plugin':30s} {'Iters':>5s} {'xform p50':>10s} {'xform p95':>10s} "
                    f"{'proc p50':>10s} {'proc p95':>10s} {'xform<=10ms':>12s}"
                ),
            ]
        )
        for row in data["preprocess"]:
            fits = "YES" if row["fits_10ms_xform"] else "NO"
            lines.append(
                f"{row['label']:30s} {row['iters']:5d} {row['xform_p50_ms']:10.3f} "
                f"{row['xform_p95_ms']:10.3f} {row['proc_p50_ms']:10.3f} "
                f"{row['proc_p95_ms']:10.3f} {fits:>12s}"
            )
    if data["roi"]:
        lines.extend(
            [
                "",
                "=== ROI PLUGINS extract() (BGR uint8, CPU) ===",
                (
                    f"{'Plugin':30s} {'Iters':>5s} {'p50 (ms)':>10s} {'p95 (ms)':>10s} "
                    f"{'mean (ms)':>10s} {'Crops':>6s}"
                ),
            ]
        )
        for row in data["roi"]:
            lines.append(
                f"{row['label']:30s} {row['iters']:5d} {row['p50_ms']:10.3f} "
                f"{row['p95_ms']:10.3f} {row['mean_ms']:10.3f} {row['crops']:6d}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `scripts/bench_preprocess.py`."""
    parser = argparse.ArgumentParser(
        description="Benchmark Leafbot preprocess and ROI plugin CPU latencies."
    )
    parser.add_argument(
        "--plugins",
        default=None,
        help="Comma-separated preprocess plugin keys (or 'skip' to skip). Default: all.",
    )
    parser.add_argument(
        "--roi-plugins",
        default=None,
        help="Comma-separated ROI plugin keys (or 'skip' to skip). Default: all.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Timed iterations per plugin (overrides per-plugin defaults).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Warm-up iterations per plugin (overrides per-plugin defaults).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Synthetic frame RNG seed.")
    parser.add_argument("--width", type=int, default=640, help="Synthetic frame width.")
    parser.add_argument("--height", type=int, default=480, help="Synthetic frame height.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    pre_keys = _parse_csv_list(args.plugins, PREPROCESS_PRESETS, "preprocess")
    roi_keys = _parse_csv_list(args.roi_plugins, ROI_PRESETS, "roi")
    data = run_benchmark(
        plugins=pre_keys,
        roi_plugins=roi_keys,
        iters=args.iters,
        warmup=args.warmup,
        seed=args.seed,
        width=args.width,
        height=args.height,
    )
    if args.as_json:
        print(json.dumps(data, indent=2))
    else:
        print(format_report(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
