# Handoff: P3

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3` (branch `phase/P3`, base `5e78bbc`)
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; Claude commits after review).
> Hardware note: **No GPU is present in this environment** (`torch 2.9.1+cpu`, `gpu_present: false`, `peak_vram_mb: null`, `gpu_temp_c: null`). All benchmarks and evaluations ran on laptop CPU using synthetic data.

## Done

- **P3.1 Classical detectors & postprocess merging:**
  - `leafbot/detectors/classical_exg.py`: Implemented `ClassicalExgDetector` (`classical_exg`, C0 baseline) with all four configurable variants (`exg_otsu`, `exg_exr`, `hsv`, `watershed`) using strict `ClassicalExgConfig`, floored Otsu thresholding to avoid soil false positives, morphological open/close, distance-transform local-peak watershed splitting, and `Detector` protocol compliance (`load`, `warmup`, `detect`, `info`).
  - `leafbot/postprocess/merge.py`: Implemented `compute_iou`, class-agnostic `nms_detections`, and `wbf_detections`.
  - Tests: `tests/unit/test_classical_exg.py` (all 4 variants on leaves + soil negatives, watershed touching-leaf split, ≥ 30 FPS CPU speed check, NMS/WBF) and `tests/contract/test_detector_contract.py` (contract checks across `dummy` and all 4 C0 variants).
- **P3.2 COCO evaluation:**
  - `leafbot/eval/coco_eval.py`: Implemented `evaluate_coco_dicts`, `compute_operating_point_pr`, and `evaluate_detector_on_coco` using `pycocotools` (`mAP@0.5`, `mAP@0.5:0.95`, operating-threshold P/R/F1, small/medium/large AR@100, `ignore` regions excluded from both FP and FN, `pr_curve.png` export, unified `Pipeline` execution, and test-split guard refusing `split="test"` before P9 freeze).
  - Tests: `tests/unit/test_coco_eval.py` (matches direct `pycocotools` reference to 4 decimals on a toy set with small/medium/large boxes and an `ignore` region; verifies `split="test"` refusal).
- **P3.3 Slices and negatives:**
  - `leafbot/eval/slices.py`: Implemented `load_manifest_tags` and `evaluate_slices` computing COCO metrics per manifest tag (`lighting`, `occlusion`, `background`, `session_id`) embedded into `metrics.json["slices"]`.
  - `leafbot/eval/negatives.py`: Implemented `evaluate_negatives` running the unified `Pipeline` over leaf-free negative images and reporting `fp_per_image`, `clean_image_rate`, and per-image counts into `metrics.json["negatives"]`.
  - Tests: `tests/unit/test_eval_harness.py`.
- **P3.4 Benchmark:**
  - `leafbot/eval/bench.py`: Implemented laptop-only `benchmark_pipeline` (refuses Google Colab unless `--allow-cloud` is passed; 50 warm-up + 500 timed frames at 640×480; per-stage and end-to-end `p50_ms`, `p95_ms`, `mean_ms`, `fps`, `peak_vram_mb`, `cpu_percent`, `gpu_temp_c`, `dropped_frames`; writes `run.json` + `bench.json`).
  - Tests: `tests/unit/test_eval_harness.py` (including Colab refusal check).
- **P3.5 Compare and gallery:**
  - `leafbot/eval/compare.py`: Implemented `compare_runs` and `render_leaderboard_markdown` merging `metrics.json` (+ optional sibling `bench.json`) into `leaderboard.md` and `leaderboard.csv`, highlighting targets (`mAP@0.5 >= 0.85`, `FPS >= 10.0`).
  - `leafbot/eval/gallery.py`: Implemented `generate_failure_gallery` rendering top-N FP and FN overlays (`failures/fp_*.jpg`, `failures/fn_*.jpg`, `failures/index.json`).
  - Tests: `tests/unit/test_eval_harness.py`.
- **P3.6 Run records:**
  - `leafbot/eval/run_record.py`: Implemented `build_run_record`, `write_run_record`, and `validate_run_record` (`git_sha`, `config_hash`, `weights_hash`, `dataset_version`, `hardware`, `library_versions`); enforced in `compare_runs` so any run folder missing `run.json` fails `compare`.
  - Tests: `test_compare_fails_without_run_json` in `tests/unit/test_eval_harness.py`.
- **P3.7 Docs, CLI `eval` wiring, and smoke extension:**
  - `docs/EVALUATION.md`: Documents evaluation rules, C0 variants, metrics meaning, CLI commands, and how to read the leaderboard and failure gallery.
  - `leafbot/cli.py`: Updated ONLY the `eval_cmd` function (`eval detect`, `eval bench`, `eval compare`).
  - `leafbot/testing/smoke.py` & `tests/e2e/test_smoke.py`: Extended `leafbot smoke --level cpu` with step 7 (`classical_baseline`) and step 8 (`coco_eval_and_compare`).

## Checks

All commands were executed inside `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3`.

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
101 files already formatted
```

- `python -m pytest tests -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 61 items

tests\contract\test_detector_contract.py .....                           [  8%]
tests\e2e\test_smoke.py ..                                               [ 11%]
tests\unit\test_check_env.py ..                                          [ 14%]
tests\unit\test_classical_exg.py .......                                 [ 26%]
tests\unit\test_cli.py ...........                                       [ 44%]
tests\unit\test_coco_eval.py ..                                          [ 47%]
tests\unit\test_config.py .................                              [ 75%]
tests\unit\test_eval_harness.py .....                                    [ 83%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 86%]
tests\unit\test_registry.py ..                                           [ 90%]
tests\unit\test_sources_and_recorder.py ......                           [100%]

============================= 61 passed in 16.56s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=686432
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
Smoke test (cpu) passed: 8/8 checks.
```

- Full 4-variant C0 evaluation (`val` + `manifest.csv` slices + synthetic negatives), laptop benchmark (`50` warm-up + `500` timed frames at `640x480`, **CPU-only — no GPU present**), and leaderboard build (exact reproducible commands):
```bash
python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_dataset; from leafbot.eval.slices import write_synthetic_manifest; ds = generate_synthetic_dataset(Path('runs/eval_synth'), seed=42); write_synthetic_manifest(ds.val_folder, ds.root / 'manifest.csv')"
for v in exg_otsu exg_exr hsv watershed; do
  python -m leafbot.cli eval detect --detector classical_exg --set detector.variant=$v --dataset runs/eval_synth --split val --manifest runs/eval_synth/manifest.csv --negatives runs/eval_synth/images/negatives --dataset-version synth_v1 --out runs/eval/2026-12-01_c0_$v
  python -m leafbot.cli eval bench --detector classical_exg --set detector.variant=$v --frames 500 --warmup 50 --video runs/eval_synth/sample.mp4 --dataset-version synth_v1 --out runs/eval/2026-12-01_c0_$v
done
python -m leafbot.cli eval compare --metrics runs/eval/2026-12-01_c0_exg_otsu/metrics.json --metrics runs/eval/2026-12-01_c0_exg_exr/metrics.json --metrics runs/eval/2026-12-01_c0_hsv/metrics.json --metrics runs/eval/2026-12-01_c0_watershed/metrics.json --out reports/leaderboard.md
```
Output → exit 0:
```text
Eval detect done (classical_exg:exg_otsu): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_exg_otsu
Bench done (classical_exg:exg_otsu): FPS=100.48, p50=9.69 ms, p95=13.32 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:exg_exr): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_exg_exr
Bench done (classical_exg:exg_exr): FPS=76.53, p50=12.83 ms, p95=16.45 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:hsv): mAP@0.5=0.7715, mAP@0.5:0.95=0.6212, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_hsv
Bench done (classical_exg:hsv): FPS=120.18, p50=8.08 ms, p95=10.50 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:watershed): mAP@0.5=0.9629, mAP@0.5:0.95=0.8311, P@op=0.9375, R@op=1.0000 -> runs\eval\2026-12-01_c0_watershed
Bench done (classical_exg:watershed): FPS=56.05, p50=17.54 ms, p95=21.84 ms, gpu_present=False, dropped=0
Wrote leaderboard (4 run(s)) to reports\leaderboard.md and reports\leaderboard.csv.
```

- `git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3 status --short` & `git ls-files '*.jpg' '*.png' '*.mp4'` → exit 0 (zero tracked media files):
```text
 M leafbot/cli.py
 M leafbot/detectors/classical_exg.py
 M leafbot/eval/bench.py
 M leafbot/eval/coco_eval.py
 M leafbot/eval/compare.py
 M leafbot/eval/gallery.py
 M leafbot/eval/negatives.py
 M leafbot/eval/slices.py
 M leafbot/postprocess/merge.py
 M leafbot/testing/smoke.py
 M tests/e2e/test_smoke.py
?? docs/EVALUATION.md
?? leafbot/eval/run_record.py
?? tests/contract/test_detector_contract.py
?? tests/unit/test_classical_exg.py
?? tests/unit/test_coco_eval.py
?? tests/unit/test_eval_harness.py
```

## Results

All numbers below are generated by the exact commands above on **synthetic data** (`synth_v1`, default `generate_synthetic_dataset(Path('runs/eval_synth'), seed=42)` — 4 synthetic val images, 3 synthetic soil negatives, 5 s 640×480 video) on this laptop (**CPU-only, no GPU present**: Intel64 Family 6 Model 141 Stepping 1, 16 logical CPUs, `torch 2.9.1+cpu`, `gpu_present: false`, `peak_vram_mb: null`, `gpu_temp_c: null`).

Run folders (git-ignored under `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3\runs\eval\`, each containing `run.json`, `metrics.json`, `bench.json`, `detections.json`, `pr_curve.png`, `failures/`):
- `runs/eval/2026-12-01_c0_watershed/`
- `runs/eval/2026-12-01_c0_exg_otsu/`
- `runs/eval/2026-12-01_c0_exg_exr/`
- `runs/eval/2026-12-01_c0_hsv/`

Generated leaderboard (`reports/leaderboard.md` & `reports/leaderboard.csv`):

> Note: Acceptance targets are judged on the locked final `test` split only; `val` and `synthetic` rows are informational and for comparison only.

| Run | Backend | Dataset | Split | mAP@0.5 | Target | mAP@0.5:0.95 | P@op | R@op | FP/img | FPS | Speed | p50 (ms) | p95 (ms) | Config | Git |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| 2026-12-01_c0_watershed | classical_exg:watershed | synth_v1 | val | 0.9629 | synthetic | 0.8311 | 0.9375 | 1.0000 | 0.000 | 56.0 | **PASS** | 17.54 | 21.84 | `d2d9d3beb6eb` | `5e78bbc931ef` |
| 2026-12-01_c0_exg_otsu | classical_exg:exg_otsu | synth_v1 | val | 0.7761 | synthetic | 0.6918 | 0.9231 | 0.8000 | 0.000 | 100.5 | **PASS** | 9.69 | 13.32 | `45a9c4d69906` | `5e78bbc931ef` |
| 2026-12-01_c0_exg_exr | classical_exg:exg_exr | synth_v1 | val | 0.7761 | synthetic | 0.6918 | 0.9231 | 0.8000 | 0.000 | 76.5 | **PASS** | 12.83 | 16.45 | `c278a69a802b` | `5e78bbc931ef` |
| 2026-12-01_c0_hsv | classical_exg:hsv | synth_v1 | val | 0.7715 | synthetic | 0.6212 | 0.9231 | 0.8000 | 0.000 | 120.2 | **PASS** | 8.08 | 10.51 | `e7c69094f3b3` | `5e78bbc931ef` |

*(Note: Synthetic mAP@0.5 figures verify harness and baseline functionality only; real field accuracy will be measured once real local data is available.)*

## Deviations from plan

- **No GPU present on laptop:** This laptop currently has CPU-only PyTorch (`torch 2.9.1+cpu`, no CUDA device detected), so `bench.json` records `gpu_present: false`, `peak_vram_mb: null`, and `gpu_temp_c: null`. GPU VRAM and temperature telemetry paths are wired in `leafbot/eval/bench.py` and will populate automatically once CUDA is enabled.
- **Synthetic data only (no real datasets / Colab / Drive):** Real public/local datasets and Google Drive are unavailable here, so C0 evaluation, slices, negatives, failure gallery, and leaderboard verification were executed on synthetic data generated by `leafbot/testing/synth.py`.
- **CLI entry point (`python -m leafbot.cli eval <action>`):** Implemented `eval detect`, `eval bench`, and `eval compare` inside the single `eval_cmd` function of `leafbot/cli.py` (rather than adding a separate `leafbot-eval` script entry in `pyproject.toml`, since `pyproject.toml` is read-only for this worktree).
- **Added `leafbot/eval/run_record.py`:** Placed shared P3.6 `run.json` generation and validation helpers in `leafbot/eval/run_record.py` so `coco_eval.py`, `bench.py`, and `compare.py` share one provenance schema.

## Requests to Claude

- None required for P3 functionality. (Optional for merge/integration: update `CLAUDE.md` `Current phase` line after P2 + P3 are merged; optionally add preset YAML files under `configs/detectors/` for the 4 C0 variants if desired.)

## Open issues / questions for the boss

1. Re-run `leafbot eval bench` on the RTX 3050 Ti laptop once CUDA PyTorch is installed to record GPU VRAM and temperature baselines before P6/P7.
2. Review and approve P3 for merge into `main`.
