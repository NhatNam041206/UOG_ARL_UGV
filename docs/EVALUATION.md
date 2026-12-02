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
  calibration.json  # (optional) val calibration ECE, AURC, and reject threshold summary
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

---

## 6. Image Size and Object Scale

1. **Camera-resolution evaluation (`640x480`):** All local labeling, acceptance evaluation, `min_box_px` (24 px), labeling ignore rules (16 px short side), and size-bucket thresholds are defined in `640x480` camera-frame pixels. Public datasets are never scale-normalized on export until the local median leaf size is measured from local data (until then, `--scale-to-median-leaf-px` stays off and `leafbot data stats` / `INVENTORY.md` provides the scale report).
2. **Default vs. data-driven size buckets:**
   - By default, `leafbot eval detect` uses standard COCO area buckets (`small < 32^2`, `medium: 32^2..96^2`, `large >= 96^2` px²) and records `"area_ranges_source": "coco_default"` along with `"area_ranges"` in `metrics.json`.
   - Once local validation ground truth is available, pass `--area-ranges-from <gt.json>` to derive data-driven small/medium/large thresholds as terciles (33.3rd and 66.7th percentiles) of active leaf area at `640x480` frame scale:

```bash
python -m leafbot.cli eval detect \
  --detector classical_exg \
  --dataset runs/eval_synth \
  --split val \
  --area-ranges-from runs/eval_synth/annotations/coco_val.json \
  --out runs/eval/c0_terciles
```

   - `metrics.json` records `"area_ranges_source": "derived"`, the exact `"area_ranges"` thresholds used, and `"area_ranges_meta"` (source GT file, tercile thresholds, active GT count, and reference frame height) so every reported size-bucket recall is fully traceable.


## 7. Tracking Stability (`eval video`)

`leafbot eval video` runs the same `Pipeline` as the CLI and the web app (detector, tracker, confidence) over one clip and reports temporal stability (plan section 4.2, `video_eval.py`). It needs no ground truth.

```bash
python -m leafbot.cli eval video \
  --video <clip.mp4 | recording-dir> \
  [--source-type video|replay] \
  [--detector classical_exg] [--config configs/pipeline/default.yaml] [--set tracker.enabled=true] \
  --out <ARTIFACT_ROOT>/runs/eval/<run_name>
```

- `--video` is a video file (`--source-type video`, the default) or a recorded session directory with `index.csv` (`--source-type replay`).
- `--out` defaults to `runs/eval/video_latest`. In practice point it at `ARTIFACT_ROOT` so the run folder stays out of the repo.
- The output folder holds `run.json` (git SHA, config hash, hardware, library versions, clip path, tracker) and `video_metrics.json`. Every number printed or reported comes from these files.
- The sink list is cleared for this command, so no overlay or JSONL is written. Use `eval video` for numbers only.

### Metrics

| Metric | Meaning |
|---|---|
| `num_frames`, `num_tracks`, `mean_track_length` | Frames processed; distinct track IDs; average frames per track |
| `id_switches`, `id_switches_per_100_frames` | Without ground truth: a box that overlaps (IoU ≥ 0.5) a box in the previous frame changes track ID while the old ID does not continue elsewhere |
| `flicker_toggles`, `flicker_transitions`, `flicker_rate` | Within each track's active span, how often presence toggles (present ↔ absent) over consecutive frames; `flicker_rate` = toggles / transitions |
| `confidence_jitter` | Mean absolute frame-to-frame change of the confidence of the same track |

### Executed example (synthetic clip)

The clip is generated by `leafbot/testing/synth.py` at runtime (50 frames, 10 fps, 320×240, seed 42); nothing is committed. Commands and output were copied from a real terminal run.

```bash
python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_video; \
generate_synthetic_video(Path('synthetic_clip.mp4'), seed=42, num_frames=50, fps=10.0, width=320, height=240)"

python -m leafbot.cli eval video --video synthetic_clip.mp4 --out eval_video_run
```

```
Video eval done (classical_exg, tracker=bytetrack): frames=50, tracks=2, id_switches_per_100_frames=0.0000, flicker_rate=0.0000 -> eval_video_run
```

`eval_video_run/video_metrics.json` (excerpt): `"num_frames": 50`, `"num_tracks": 2`, `"id_switches": 0`, `"flicker_toggles": 0`, `"flicker_transitions": 98`, `"flicker_rate": 0.0`, `"backend": "classical_exg"`, `"tracker": "bytetrack"`.

This clip only shows that the command runs end to end. Real stability numbers come from recorded field clips in `ARTIFACT_ROOT` (plan 5.2) and must be read from their run folders.
