"""Phase R3 Part C: Baseline FP/image (FPPI) & TNR evaluation on negative DEV half ONLY.

Strictly locks the `test` split (`split == "test"` is NEVER opened or evaluated).
Measures YOLO11n 640 ONNX FP32 and YOLO26n 512 OpenVINO INT8 before any guard, plus
evaluates the frozen wsl_v2-TRAIN-derived LeafnessGuard preview on DEV only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from leafbot.confidence.calibrate import load_calibrator  # noqa: E402
from leafbot.core.config import PostprocessConfig  # noqa: E402
from leafbot.core.registry import DETECTORS, register_builtin_plugins  # noqa: E402
from leafbot.core.types import Frame  # noqa: E402
from leafbot.postprocess.filters import apply_postprocess  # noqa: E402
from scripts.analysis.leaf_priors_features import extract_box_leaf_features  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
_ARTIFACT_ROOT = Path(
    os.environ.get("ARTIFACT_ROOT", str(Path.home() / "leafbot-run" / "artifacts"))
)
DEFAULT_NEG_ROOT = Path(
    os.environ.get("LEAFBOT_NEGATIVES_ROOT", str(REPO_ROOT.parent / "datasets_v2" / "negatives"))
)
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "negatives_manifest.csv"
DEFAULT_OV_XML = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "exports" / "yolo26n_512" / "ov_int8" / "model.xml"
)
DEFAULT_OV_CAL = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "eval" / "yolo26n_512_ov_int8" / "calibrator.json"
)
DEFAULT_Y11_ONNX = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "model.onnx"
DEFAULT_Y11_CAL = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "calibrator.json"
DEFAULT_PART_B_JSON = _ARTIFACT_ROOT / "runs" / "r3_leaf_priors" / "part_b_summary.json"
DEFAULT_OUT_JSON = _ARTIFACT_ROOT / "runs" / "r3_leaf_priors" / "part_c_dev_fppi.json"
DEFAULT_FIG_PATH = REPO_ROOT / "docs" / "research" / "figures" / "r3_part_c_negatives_fppi.png"


def wilson_ci_95(successes: int, n: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def garwood_poisson_fppi_ci_95(total_fp: int, n_images: int) -> tuple[float, float]:
    """Exact two-sided 95% Garwood Poisson confidence interval for FPPI = k / N."""
    if n_images <= 0:
        return (0.0, 0.0)
    lo = 0.0 if total_fp == 0 else float(0.5 * chi2.ppf(0.025, 2 * total_fp) / n_images)
    hi = float(0.5 * chi2.ppf(0.975, 2 * (total_fp + 1)) / n_images)
    return (round(lo, 4), round(hi, 4))


def summarize_group_fppi(per_img_fp_counts: list[int]) -> dict[str, Any]:
    n = len(per_img_fp_counts)
    total_fp = int(sum(per_img_fp_counts))
    zero_imgs = int(sum(1 for c in per_img_fp_counts if c == 0))
    fppi = round(total_fp / max(1, n), 4)
    tnr = round(zero_imgs / max(1, n), 4)
    return {
        "n_images": n,
        "total_fp_boxes": total_fp,
        "fppi": fppi,
        "fppi_ci95": list(garwood_poisson_fppi_ci_95(total_fp, n)),
        "empty_tnr": tnr,
        "empty_tnr_ci95": list(wilson_ci_95(zero_imgs, n)),
        "image_fpr": round(1.0 - tnr, 4),
        "max_boxes_single_image": int(max(per_img_fp_counts)) if per_img_fp_counts else 0,
    }


def _plot_fppi(results: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groups = ["easy", "hard", "other_plant"]
    g_labels = [
        "Easy Negatives\n(Indoor/Webcam)",
        "Hard Negatives\n(Green Non-Leaf)",
        "Other Plant\n(Coffee-Only Neg)",
    ]
    x = np.arange(len(groups))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    for ax, metric_key, title, ylabel in (
        (
            ax1,
            "fppi",
            "Operating Threshold (score_cal >= 0.55): FPPI",
            "False Positives / Image (FPPI)",
        ),
        (
            ax2,
            "image_fpr",
            "Operating Threshold (score_cal >= 0.55): Image FPR",
            "Fraction of Images with >=1 Box",
        ),
    ):
        v11 = [results["models"]["yolo11n_640_ort"]["cal_0.55"][g][metric_key] for g in groups]
        v26 = [results["models"]["yolo26n_512_ov_int8"]["cal_0.55"][g][metric_key] for g in groups]
        b1 = ax.bar(x - w / 2, v11, width=w, label="YOLO11n 640 ORT FP32", color="#4c78a8")
        b2 = ax.bar(x + w / 2, v26, width=w, label="YOLO26n 512 OV INT8", color="#2a7f62")
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(g_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Phase R3 Part C: Baseline False Positives on Public Negative DEV Half (Before Any Guard)",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline FPPI on Part C negative DEV split."
    )
    parser.add_argument("--neg-root", type=Path, default=DEFAULT_NEG_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--y11-onnx", type=Path, default=DEFAULT_Y11_ONNX)
    parser.add_argument("--y11-cal", type=Path, default=DEFAULT_Y11_CAL)
    parser.add_argument("--ov-xml", type=Path, default=DEFAULT_OV_XML)
    parser.add_argument("--ov-cal", type=Path, default=DEFAULT_OV_CAL)
    parser.add_argument("--part-b-json", type=Path, default=DEFAULT_PART_B_JSON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_FIG_PATH)
    args = parser.parse_args(argv)

    # Load manifest and STRICTLY select split == "dev" ONLY (test split stays locked)
    dev_rows: list[dict[str, str]] = []
    locked_test_counts: dict[str, int] = defaultdict(int)
    with args.manifest.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "dev":
                dev_rows.append(row)
            elif row["split"] == "test":
                locked_test_counts[row["group"]] += 1
            else:
                raise ValueError(f"Unexpected split value: {row['split']}")

    print(
        f"Evaluating DEV split ONLY: {len(dev_rows)} images "
        f"(LOCKED test split untouched: {dict(locked_test_counts)})",
        flush=True,
    )

    register_builtin_plugins()
    y11_det = DETECTORS.create(
        "onnx",
        {
            "type": "onnx",
            "weights": str(args.y11_onnx),
            "imgsz": 640,
            "conf": 0.25,
            "providers": ["CPUExecutionProvider"],
            "precision": "fp32",
        },
    )
    y11_det.load({})
    ov_det = DETECTORS.create(
        "openvino",
        {
            "type": "openvino",
            "weights": str(args.ov_xml),
            "imgsz": 512,
            "conf": 0.25,
            "device": "CPU",
            "performance_hint": "LATENCY",
            "num_threads": 6,
            "precision": "int8",
        },
    )
    ov_det.load({})

    detectors = {
        "yolo11n_640_ort": (y11_det, load_calibrator(args.y11_cal)),
        "yolo26n_512_ov_int8": (ov_det, load_calibrator(args.ov_cal)),
    }
    post_cfg = PostprocessConfig(min_box_px=24, nms_iou=0.6)

    # Load frozen wsl_v2-TRAIN-derived rules (from Part B) to preview non-tuned guard impact on DEV
    part_b_rules: dict[str, dict[str, Any]] = {}
    if args.part_b_json.is_file():
        pb = json.loads(args.part_b_json.read_text(encoding="utf-8"))
        for mn in detectors:
            fmap = pb["models"][mn]["cal_0.55"]["features"]
            part_b_rules[mn] = {
                fn: fmap[fn]["rule_98_train"]
                for fn in (
                    "exg_frac",
                    "lab_foliage_frac",
                    "hsv_foliage_frac",
                    "green_fill_ratio",
                    "blob_solidity",
                )
                if fn in fmap
            }

    counts_raw: dict[str, dict[str, list[int]]] = {mn: defaultdict(list) for mn in detectors}
    counts_op: dict[str, dict[str, list[int]]] = {mn: defaultdict(list) for mn in detectors}
    counts_op_by_source: dict[str, dict[str, list[int]]] = {
        mn: defaultdict(list) for mn in detectors
    }
    # Preview counts after frozen wsl_v2-TRAIN single-feature rules on DEV
    guard_preview_counts: dict[str, dict[str, dict[str, list[int]]]] = {
        mn: {fn: defaultdict(list) for fn in part_b_rules.get(mn, {})} for mn in detectors
    }

    t0 = time.perf_counter()
    for idx, row in enumerate(dev_rows):
        if row["split"] != "dev":
            raise PermissionError("Refusing to evaluate locked test split.")
        img_path = args.neg_root / row["rel_path"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read dev negative image: {img_path}")
        grp = row["group"]
        src_grp = f"{row['source']}|{grp}"
        frame = Frame(
            image=img,
            frame_id=idx,
            timestamp=float(idx),
            session_id="neg_dev",
            camera_id=row["source"],
        )

        for mn, (det, cal) in detectors.items():
            dets = det.detect([frame])[0]
            dets = apply_postprocess(dets, frame, post_cfg)
            n_raw = len(dets)
            op_dets = [d for d in dets if float(cal.predict_one(d.score_raw)) >= 0.55]
            n_op = len(op_dets)
            counts_raw[mn][grp].append(n_raw)
            counts_op[mn][grp].append(n_op)
            counts_op_by_source[mn][src_grp].append(n_op)

            if op_dets and mn in part_b_rules:
                feat_list = [extract_box_leaf_features(img, d.box_xyxy) for d in op_dets]
                for fn, rule in part_b_rules[mn].items():
                    thr = float(rule["threshold"])
                    kept = sum(
                        1
                        for f in feat_list
                        if (f[fn] >= thr if rule["direction"] == ">=" else f[fn] <= thr)
                    )
                    guard_preview_counts[mn][fn][grp].append(kept)
            else:
                for fn in part_b_rules.get(mn, {}):
                    guard_preview_counts[mn][fn][grp].append(0)

        if (idx + 1) % 250 == 0 or (idx + 1) == len(dev_rows):
            print(
                f"[neg_dev] {idx + 1}/{len(dev_rows)} ({time.perf_counter() - t0:.1f}s)", flush=True
            )

    summary: dict[str, Any] = {
        "split_evaluated": "dev_only",
        "locked_test_untouched_counts": dict(locked_test_counts),
        "operating_threshold_cal": 0.55,
        "models": {},
    }
    for mn in detectors:
        model_entry: dict[str, Any] = {
            "conf_0.25": {
                g: summarize_group_fppi(counts_raw[mn][g]) for g in ("easy", "hard", "other_plant")
            },
            "cal_0.55": {
                g: summarize_group_fppi(counts_op[mn][g]) for g in ("easy", "hard", "other_plant")
            },
            "cal_0.55_by_source": {
                k: summarize_group_fppi(v) for k, v in sorted(counts_op_by_source[mn].items())
            },
            "train_rule_preview_on_dev_cal_0.55": {},
        }
        # Combined non-leaf (easy + hard, strictly excluding other_plant)
        comb_raw = counts_raw[mn]["easy"] + counts_raw[mn]["hard"]
        comb_op = counts_op[mn]["easy"] + counts_op[mn]["hard"]
        model_entry["conf_0.25"]["non_leaf_all"] = summarize_group_fppi(comb_raw)
        model_entry["cal_0.55"]["non_leaf_all"] = summarize_group_fppi(comb_op)

        for fn, gmap in guard_preview_counts[mn].items():
            model_entry["train_rule_preview_on_dev_cal_0.55"][fn] = {
                "rule_from_wsl_v2_train": part_b_rules[mn][fn],
                "easy": summarize_group_fppi(gmap["easy"]),
                "hard": summarize_group_fppi(gmap["hard"]),
                "other_plant": summarize_group_fppi(gmap["other_plant"]),
            }
        summary["models"][mn] = model_entry

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot_fppi(summary, args.fig_out)
    print(f"Wrote {args.out_json} and {args.fig_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
