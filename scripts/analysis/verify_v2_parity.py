"""Verify ONNX plugin parity against the v2 training scripts' own eval on 32 val items.

Checks:
1. I2 (`onnx_species` vs `v2_train_i2` PyTorch `best.pt` on 32 `i2_species` val items)
2. I3 (`onnx_unet_box` vs `v2_train_i3` PyTorch `best.pt` on 32 `i3_leafmask` raw disk val items)
3. I4 (`onnx_disease` vs `v2_train_i4` PyTorch `best.pt` on 32 `i4_disease` val items + severity)

Every model must achieve `max_abs_diff < 1e-4` on predicted probabilities (and logits/masks).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import v2_train_common as C  # noqa: E402
import v2_train_i2 as T2  # noqa: E402
import v2_train_i3 as T3  # noqa: E402
import v2_train_i4 as T4  # noqa: E402
from v2_train_sets import read_csv  # noqa: E402

from leafbot.classifiers.onnx_species import OnnxSpeciesClassifier, OnnxSpeciesConfig  # noqa: E402
from leafbot.health.onnx_disease import (  # noqa: E402
    OnnxDiseaseAssessor,
    OnnxDiseaseConfig,
    grade_from_lesion_pct,
)
from leafbot.segmenters.onnx_unet_box import OnnxUnetBoxConfig, OnnxUnetBoxSegmenter  # noqa: E402


def verify_i2(run_dir: Path, n: int = 32) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    va_rows, va_img = T2.load_split("val")
    y_va = np.array([1 if r["label"] == "coffee" else 0 for r in va_rows], dtype=np.float32)
    va_ds = C.ClsDataset(va_img[:n], y_va[:n], None, out_size=cfg["imgsz"], train=False)

    model = timm.create_model(cfg["model"], pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    xs = torch.stack([va_ds[i][0] for i in range(n)])
    with torch.no_grad():
        ref_logits = model(xs.float()).numpy()[:, 0]
    ref_probs = 1.0 / (1.0 + np.exp(-ref_logits))

    plugin = OnnxSpeciesClassifier(
        OnnxSpeciesConfig(
            weights=str(run_dir / "model.onnx"),
            imgsz=int(cfg["imgsz"]),
            threshold=float(met["val"]["threshold"]),
        )
    )
    plugin.load({})
    crops_bgr = [cv2.cvtColor(np.asarray(va_img[i]), cv2.COLOR_RGB2BGR) for i in range(n)]
    got_probs = plugin.predict_probs(crops_bgr)
    res_list = plugin.classify(crops_bgr)

    diff = np.abs(ref_probs - got_probs)
    return {
        "n_items": n,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pass_lt_1e4": bool(float(diff.max()) < 1e-4),
        "sample_species": [r.species for r in res_list[:6]],
    }


def verify_i3(run_dir: Path, n: int = 32) -> dict[str, Any]:
    va = T3.load_split("val")
    va_ds = T3.SegDataset(va["imgs"][:n], va["msks"][:n], va["gt"][:n], va["jit"][:n], train=False)

    model, _ = T3.build_model(pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    xs = torch.stack([va_ds[i][0] for i in range(n)])
    with torch.no_grad():
        ref_logits = model(xs.float()).numpy()[:, 0]
    ref_probs = 1.0 / (1.0 + np.exp(-ref_logits))

    plugin = OnnxUnetBoxSegmenter(
        OnnxUnetBoxConfig(
            weights=str(run_dir / "model.onnx"),
            imgsz=T3.S,
            pad_frac=None,  # Full-image parity mode matching v2_train_i3.SegDataset
        )
    )
    plugin.load({})

    got_probs = []
    mask_iou_diffs = []
    for i in range(n):
        row = va["rows"][i]
        raw_bgr = cv2.imread(str(T3.D / row["path"]), cv2.IMREAD_COLOR)
        assert raw_bgr is not None, f"Failed to read {T3.D / row['path']}"
        box = tuple(float(v) for v in json.loads(row["box_jittered"]))
        mres = plugin.segment(raw_bgr, [box])[0]
        got_probs.append(plugin.last_prob_maps[0])
        # Verify full-res thresholded mask IoU parity too
        gt_mask = cv2.imread(str(T3.D / row["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        ref_full = (
            cv2.resize(
                ref_probs[i].astype(np.float32),
                (int(row["w"]), int(row["h"])),
                interpolation=cv2.INTER_LINEAR,
            )
            > 0.5
        )
        mask_iou_diffs.append(abs(T3.iou(ref_full, gt_mask) - T3.iou(mres.mask, gt_mask)))

    got_arr = np.stack(got_probs, axis=0)
    diff = np.abs(ref_probs - got_arr)
    return {
        "n_items": n,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "max_fullres_iou_diff": float(max(mask_iou_diffs)),
        "pass_lt_1e4": bool(float(diff.max()) < 1e-4),
    }


def verify_i4(run_dir: Path, n: int = 32) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    va_rows, va_img, y_va, m_va, classes = T4.load_split("val")
    va_ds = C.ClsDataset(va_img[:n], y_va[:n], m_va[:n], out_size=cfg["imgsz"], train=False)

    model = timm.create_model(cfg["model"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    xs = torch.stack([va_ds[i][0] for i in range(n)])
    with torch.no_grad():
        ref_logits = model(xs.float()).numpy()
    ref_probs = 1.0 / (1.0 + np.exp(-ref_logits))

    plugin = OnnxDiseaseAssessor(
        OnnxDiseaseConfig(
            weights=str(run_dir / "model.onnx"),
            imgsz=int(cfg["imgsz"]),
            classes=list(classes),
            thresholds={k: float(v) for k, v in met["thresholds"].items()},
            severity_cut_points_pct=[
                float(x) for x in met["severity"]["cut_points_pct_fit_on_train"]
            ],
        )
    )
    plugin.load({})
    crops_bgr = [cv2.cvtColor(np.asarray(va_img[i]), cv2.COLOR_RGB2BGR) for i in range(n)]
    got_probs = plugin.predict_probs(crops_bgr)

    # Also check BRACOL 0-4 severity cut points parity on val severity_masks.csv
    sev_rows = [r for r in read_csv(T4.D / "severity_masks.csv") if r["split"] == "val"]
    cuts = [float(x) for x in met["severity"]["cut_points_pct_fit_on_train"]]
    preds = [grade_from_lesion_pct(float(r["lesion_pct"]), cuts) for r in sev_rows]
    gts = [int(r["severity_native"]) for r in sev_rows]
    grade_acc = float(np.mean([p == g for p, g in zip(preds, gts, strict=True)]))

    diff = np.abs(ref_probs - got_probs)
    return {
        "n_items": n,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pass_lt_1e4": bool(float(diff.max()) < 1e-4),
        "severity_val_n": len(sev_rows),
        "severity_val_grade_acc": round(grade_acc, 6),
        "severity_metrics_val_grade_acc": round(float(met["severity"]["val"]["grade_acc"]), 6),
        "severity_exact_match": abs(grade_acc - float(met["severity"]["val"]["grade_acc"])) < 1e-9,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ONNX plugin parity against training eval.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path.home() / "leafbot-run" / "artifacts" / "runs" / "train_v2",
    )
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    out = {
        "i2_species": verify_i2(args.runs_dir / "i2" / "mnv4_s42", n=args.n),
        "i3_unet_box": verify_i3(args.runs_dir / "i3" / "unet_r18_s42", n=args.n),
        "i4_disease": verify_i4(args.runs_dir / "i4" / "cnatto_s42", n=args.n),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not all(v["pass_lt_1e4"] for v in out.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
