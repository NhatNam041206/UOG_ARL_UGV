# Leafbot Vision Evaluation Guide

This guide explains the evaluation harness (`leafbot/eval/`), the classical vegetation baseline (`classical_exg`, C0), metric definitions, CLI commands, and how to read the leaderboard and failure gallery.

All evaluation runs execute the exact same unified `Pipeline` class (`leafbot/core/pipeline.py`) used by the CLI and web app, and every metric is computed through a single `pycocotools` implementation (`leafbot/eval/coco_eval.py`) so all detectors are compared fairly.

---

## 1. Strict Evaluation Rules

1. **Validation split only before freeze (P9):** Never open, train on, or tune against `splits/test.txt`. `leafbot eval detect --split test` refuses to run unless `--allow-test-freeze` is passed at phase P9.
2. **Every number comes from a run folder with `run.json`:** Each evaluation or benchmark writes `run.json` (git SHA, config hash, weights hash, dataset version, hardware, library versions). `leafbot eval compare` refuses any run directory missing a valid `run.json`.
3. **Latency benchmarks run on the laptop only:** `leafbot eval bench` refuses to run on Google Colab unless `--allow-cloud` is explicitly passed for debugging.
4. **No data in git:** Runs, synthetic assets, and reports live under `ARTIFACT_ROOT` or temporary/ignored `runs/` and `reports/` folders.

---

## 2. Classical Baseline Detectors (`classical_exg`, C0)

`leafbot/detectors/classical_exg.py` provides four zero-parameter CPU baseline variants that every learned model must beat:

| Variant (`--set detector.variant=...`) | Method |
|---|---|
| `exg_otsu` | Excess Green (`2G - R - B`) + floored Otsu threshold + morphological open/close |
| `exg_exr` | Excess Green minus Excess Red (`3G - 2.4R - B`) + floored Otsu + morphology |
| `hsv` | HSV green color range threshold + morphology |
| `watershed` | `exg_otsu` mask + distance transform + watershed split for touching leaves |

---

## 3. Metrics Reference

| Group | Metric(s) | Meaning |
|---|---|---|
| **Accuracy** | `map_50` (acceptance target: **>= 0.85**), `map_50_95` | COCO AP at IoU 0.50 and IoU 0.50:0.95 via `pycocotools` |
| **Operating Point** | `precision_at_op`, `recall_at_op`, `f1_at_op`, `tp`, `fp`, `fn` | Precision/recall at `confidence.accept_threshold` (default `0.55`, IoU `0.50`); `ignore` boxes are excluded from both FP and FN |
| **Size Recall** | `recall_small`, `recall_medium`, `recall_large` | COCO AR@100 across small (`<32^2`), medium (`32^2..96^2`), and large (`>=96^2`) GT areas (`null` if no GT in bucket) |
| **Slices** | `slices.<tag>.<value>.*` | Per-tag metrics (`lighting`, `occlusion`, `background`, `session_id`) joined from `manifest.csv` |
| **Negatives** | `negatives.fp_per_image`, `clean_image_rate` | False positives per image on leaf-free frames (soil, gravel, shadows) |
| **Speed** | `fps`, `p50_ms`, `p95_ms`, `stages.*`, `peak_vram_mb`, `cpu_percent`, `gpu_temp_c`, `dropped_frames` | 50 warm-up + 500 timed 640×480 frames on laptop (target: **>= 10 FPS**) |

---

## 4. Commands

*(Run with `python -m leafbot.cli` from a worktree with `PYTHONPATH` set to the worktree root, or `leafbot` from an editable install.)*

### 4.1 Generate synthetic data and a slice manifest for local verification

```bash
python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_dataset; from leafbot.eval.slices import write_synthetic_manifest; ds = generate_synthetic_dataset(Path('runs/eval_synth'), seed=42); write_synthetic_manifest(ds.val_folder, ds.root / 'manifest.csv')"
```

### 4.2 Run COCO evaluation (`eval detect`)

```bash
python -m leafbot.cli eval detect --detector classical_exg --dataset runs/eval_synth --split val --negatives runs/eval_synth/images/negatives --dataset-version synth_v1 --out runs/eval/c0_exg_otsu
```

With a different C0 variant and the synthetic `manifest.csv` for per-tag slice metrics (writes `slices` into `runs/eval/c0_watershed/metrics.json`):

```bash
python -m leafbot.cli eval detect --detector classical_exg --set detector.variant=watershed --dataset runs/eval_synth --split val --manifest runs/eval_synth/manifest.csv --negatives runs/eval_synth/images/negatives --dataset-version synth_v1 --out runs/eval/c0_watershed
```

### 4.3 Run laptop latency benchmark (`eval bench`)

Standard protocol (50 warm-up + 500 timed frames at 640×480):

```bash
python -m leafbot.cli eval bench --detector classical_exg --frames 500 --warmup 50 --video runs/eval_synth/sample.mp4 --dataset-version synth_v1 --out runs/eval/c0_exg_otsu
```

Writing `bench.json` into the same run folder as `metrics.json` allows `compare` to populate both accuracy and speed columns in one leaderboard row.

### 4.4 Build the leaderboard (`eval compare`)

```bash
python -m leafbot.cli eval compare --metrics runs/eval/c0_exg_otsu/metrics.json --metrics runs/eval/c0_watershed/metrics.json --out reports/leaderboard.md
```

This writes both `reports/leaderboard.md` and `reports/leaderboard.csv`.

---

## 5. Reading the Outputs

Each evaluation run folder contains:

```text
runs/eval/<run_name>/
  run.json          # provenance: git_sha, config_hash, weights_hash, dataset_version, hardware, library_versions
  detections.json   # COCO-format raw detections
  metrics.json      # mAP, operating-point P/R, size recalls, slices, negatives
  bench.json        # (optional) laptop latency, FPS, per-stage p50/p95, CPU/GPU telemetry
  pr_curve.png      # IoU=0.50 precision-recall curve
  failures/         # top-N FP and FN overlay images + failures/index.json
```

### Leaderboard (`leaderboard.md` / `leaderboard.csv`)
- Rows are sorted by `mAP@0.5` descending.
- Acceptance targets (`mAP@0.5 >= 0.85`) are judged on the locked final `test` split only. Rows from `synth*` datasets are labelled `synthetic`, and `val` rows are labelled `PASS (val)` / `MISS (val)` for comparison only.
- **Speed** highlights `PASS` (`FPS >= 10.0`), `MISS`, or `N/A` (when no laptop benchmark has been attached).

### Failure Gallery (`failures/`)
- `fp_001_img<id>.jpg` …: highest-confidence false positives.
- `fn_001_img<id>.jpg` …: images with the most / largest missed ground-truth leaves.
- Color legend on overlays: **Green** = Ground Truth (`GT`), **Cyan** = True Positive (`TP`), **Red** = False Positive (`FP`), **Yellow** = False Negative (`FN`).
