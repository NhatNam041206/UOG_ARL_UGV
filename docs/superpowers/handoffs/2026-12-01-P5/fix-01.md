# Fix 01: P5 (Review Round 1 of 3)

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5` (branch `phase/P5`)
> Addressing: `review-01.md` (`RV01-001`)

## Fixes Applied

### RV01-001 (MINOR): Reproducible latency benchmark script & doc/report trace
1. **Added `scripts/bench_preprocess.py`:**
   - Deterministic benchmark script using a seeded synthetic 640x480 BGR `uint8` frame from `leafbot.testing.synth.generate_synthetic_frame`.
   - CLI options: `--plugins`, `--roi-plugins`, `--iters`, `--warmup`, `--seed`, `--width`, `--height`, `--json`.
   - Measures pure `transform_image()` and full `process()` (including quality stats) p50/p95 CPU latency for every preprocessing plugin (`P0`–`P7`, plus `msrcr_exact` and `nlmeans`) and `extract()` p50/p95/mean latency for every ROI plugin (`R0`, `R1`, `R2`, `R4`).
2. **Re-ran `python scripts/bench_preprocess.py --seed 42` and updated docs & report:**
   - Replaced the latency tables in `docs/PLUGINS_PREPROCESS_ROI.md` (sections 1.2 and 2) and `docs/superpowers/handoffs/2026-12-01-P5/report.md` with the exact script output.
   - Recorded the exact command (`python scripts/bench_preprocess.py --seed 42`), date (`2026-12-01`), and the explicit note that the figures are from a shared laptop CPU with no other tuning.
3. **Added unit test (`tests/unit/test_preprocess_plugins.py`):**
   - `test_bench_preprocess_script_runs_cheap_plugins()` runs `scripts/bench_preprocess.py --plugins none,grayworld --roi-plugins skip --iters 3 --warmup 1 --json` in a subprocess and asserts exit 0, `(480, 640, 3)` shape, exact plugin list, and valid timings.

## Checks

All checks were run from `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5`.

- `python scripts/bench_preprocess.py --seed 42` → exit 0:
```text
Date (UTC): 2026-12-01 | Host: Windows-10-10.0.26300-SP0 | CPU: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel | Shape: (480, 640, 3) uint8 | Seed: 42
Note: Measured on a shared laptop CPU with no other tuning.

=== PREPROCESS PLUGINS (BGR uint8, CPU) ===
Plugin                         Iters  xform p50  xform p95   proc p50   proc p95  xform<=10ms
none (P0)                         30      0.050      0.137     11.842     17.987          YES
clahe_lab (P1)                    30      4.267      5.333     12.542     20.986          YES
grayworld (P2)                    30      1.969      2.559     12.046     17.738          YES
auto_gamma (P3)                   30      0.879      1.100     14.584     17.679          YES
msrcr (P4, fast_surround)         10    164.633    255.809    189.242    253.679           NO
msrcr (P4, exact_spatial)          3   1029.239   1103.305   1067.250   1099.066           NO
bilateral (P5, bilateral)         15     35.960     42.911     47.340     84.532           NO
bilateral (P5, nlmeans)            3   1906.623   1932.648   1970.704   2061.831           NO
exg_mask (P6)                     30      8.983     10.075     21.026     40.436           NO
compose (P7: gw+clahe)            30      8.532     11.554     20.987     43.020           NO

=== ROI PLUGINS extract() (BGR uint8, CPU) ===
Plugin                         Iters   p50 (ms)   p95 (ms)  mean (ms)  Crops
full (R0)                         30      0.001      0.001      0.001      1
static (R1, crop)                 30      0.061      0.073      0.063      1
vegetation (R2, pad=10%)          30      7.769      9.198      7.638      1
tiling (R4, 2x2 ov=0.2)           30      0.086      0.098      0.088      4
```

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
133 files already formatted
```

- `python -m pytest -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 121 items

tests\contract\test_detector_contract.py .....                           [  4%]
tests\e2e\test_smoke.py ..                                               [  5%]
tests\unit\test_check_env.py ..                                          [  7%]
tests\unit\test_classical_exg.py .......                                 [ 13%]
tests\unit\test_cli.py ...........                                       [ 22%]
tests\unit\test_coco_eval.py ..                                          [ 23%]
tests\unit\test_config.py .................                              [ 38%]
tests\unit\test_data_convert.py .....                                    [ 42%]
tests\unit\test_data_download.py ......                                  [ 47%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 50%]
tests\unit\test_data_splits.py ...                                       [ 52%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 56%]
tests\unit\test_eval_harness.py ......                                   [ 61%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 62%]
tests\unit\test_preprocess_plugins.py .....................              [ 80%]
tests\unit\test_registry.py ..                                           [ 81%]
tests\unit\test_roi_plugins.py ..........                                [ 90%]
tests\unit\test_sources_and_recorder.py ......                           [ 95%]
tests\unit\test_tta_and_flips.py ......                                  [100%]

============================ 121 passed in 50.15s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=659470
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
Smoke test (cpu) passed: 8/8 checks.
```
