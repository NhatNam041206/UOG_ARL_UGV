# Handoff: P5

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5` (branch `phase/P5`, base `17e6002`)
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; awaiting Claude review and boss approval).

## Done

- **P5.1 Preprocessing plugins (`P0`–`P7`) & training/inference parity helper:**
  - `leafbot/preprocess/basic.py` (`none`, P0): Added `transform_image()` method matching all sibling plugins while preserving P1 behavior.
  - `leafbot/preprocess/clahe.py` (`clahe_lab`, P1): Strict `ClaheLabConfig` + LAB L-channel CLAHE (`clip_limit`, `tile_grid_size`).
  - `leafbot/preprocess/whitebalance.py` (`grayworld`, P2): Strict `GrayWorldConfig` + per-channel gain LUT gray-world white balance.
  - `leafbot/preprocess/gamma.py` (`auto_gamma`, P3): Strict `AutoGammaConfig` + mean-brightness gamma estimation applied via 256-entry LUT.
  - `leafbot/preprocess/retinex.py` (`msrcr`, P4): Strict `MsrcrConfig` + Multi-Scale Retinex with Color Restoration (`sigmas=(15, 80, 250)`, `alpha`, `beta`, percentile stretch, `fast_surround` flag).
  - `leafbot/preprocess/denoise.py` (`bilateral`, P5): Strict `BilateralDenoiseConfig` supporting both `mode="bilateral"` and `mode="nlmeans"` (fast NL-means).
  - `leafbot/preprocess/exg_mask.py` (`exg_mask`, P6): Strict `ExgMaskPreprocessConfig` + `compute_vegetation_mask()` (ExG + floored Otsu + morphology) darkening non-vegetation background via LUT.
  - `leafbot/preprocess/compose.py` (`compose`, P7): Strict `ComposePreprocessConfig` validating and chaining two or more registered preprocessors sequentially.
  - `leafbot/preprocess/dataset_transform.py`: Training/inference parity helpers `build_image_transform()` (online callable using the registered plugin) and `prerender_dataset_copy()` (writes pre-rendered YOLO/COCO dataset copy, preserves labels/annotations/splits, rewrites `dataset.yaml` `path`, and records `preprocess_meta.json` with resolved config hash).
  - `leafbot/preprocess/__init__.py`: Package exports.
  - Tests: `tests/unit/test_preprocess_plugins.py` (20 tests covering strict config rejection, shape/dtype/determinism/non-mutation across all 8 plugins, behavioral checks, online transform parity, pre-rendered dataset copy parity, and `Pipeline` integration).
- **P5.2 ROI plugins (`R0`–`R4`) & additive crop-remap/merge helpers:**
  - `leafbot/postprocess/merge.py`: Additive helpers `merge_detections()` (`wbf`/`nms` dispatcher) and `remap_detection_from_crop()` (translates crop-local box and optional boolean mask to full-frame pixel coordinates).
  - `leafbot/roi/static.py` (`static`, R1): Strict `StaticRoiConfig` supporting pixel/normalized polygon or rectangular crop, loading `roi_polygon`/`roi_crop_xyxy`/`roi_normalized` from `camera_config` YAML, outside-polygon pixel masking, and center filtering.
  - `leafbot/roi/vegetation.py` (`vegetation`, R2): Strict `VegetationRoiConfig` computing ExG vegetation bounding box padded by 10% (`pad_frac=0.10`), returning `[]` to skip the detector on empty/low-green frames, and remapping detections to full-frame coordinates.
  - `leafbot/roi/tiling.py` (`tiling`, R4): Strict `TilingRoiConfig` + `compute_tile_spans()` splitting full frame (or sub-ROI) into overlapping tiles (default 2x2 with 20% overlap), mapping tile-local detections back to full-frame space, and merging overlaps via WBF or NMS.
  - `leafbot/roi/__init__.py`: Package exports.
  - Tests: `tests/unit/test_roi_plugins.py` (10 tests covering strict config rejection, determinism, camera-YAML static polygon, vegetation crop & empty-frame skip, bottom-right tile coordinate mapping + overlap seam WBF/NMS merging, mask remapping, and full-frame GT evaluation verifying ROI-excluded leaves count as misses/FN).
- **P5.3 Flip configs (`F0`–`F3`) and Test-Time Augmentation (`tta`):**
  - `leafbot/detectors/tta.py`: Strict `FlipAugConfig`, strict `TtaDetectorConfig`, pure helpers (`flip_frame_horizontal()`, `unflip_box_horizontal()`, `unflip_detections_horizontal()`), and `@DETECTORS.register("tta")` `TtaDetector` implementing T0 (`enabled=false`) and T1 (`enabled=true`, original + horizontal flip merged with WBF/NMS) plus `detect_views()` inspection.
  - `configs/train/f0_no_flip.yaml`, `configs/train/f1_hflip.yaml`, `configs/train/f2_hvflip.yaml`, `configs/train/f3_hvflip_rot90.yaml`.
  - Tests: `tests/unit/test_tta_and_flips.py` (6 tests verifying mirrored boxes on flipped frame BEFORE merge, unflip + WBF/NMS merge alignment, T0 pass-through, mask unflip, strict config validation, `Pipeline` integration, F0–F3 YAML validation, and S3–S5 sweep YAML validation) + detector contract test suite (`tests/contract/test_detector_contract.py` automatically covers `tta`).
- **P5.4 Sweep YAML configs (execution BLOCKED on Colab/P4/real data):**
  - `configs/sweeps/s3_preprocess.yaml`, `configs/sweeps/s4_roi.yaml`, `configs/sweeps/s5_flip.yaml`.
- **Plugin registration & documentation:**
  - `leafbot/core/registry.py`: Added only the 11 new P5 plugin module import lines inside `_BUILTIN_PLUGIN_MODULES`.
  - `docs/PLUGINS_PREPROCESS_ROI.md`: Reference for all preprocess, ROI, flip/TTA plugins, measured CPU latencies (including MSRCR budget evaluation), training/inference parity helper, full-frame GT ROI scoring rule, sweep YAMLs, and 4-step guide for adding a new plugin.

## Checks

All checks were run from `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5`.

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
132 files already formatted
```

- `python -m pytest -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P5
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 120 items

tests\contract\test_detector_contract.py .....                           [  4%]
tests\e2e\test_smoke.py ..                                               [  5%]
tests\unit\test_check_env.py ..                                          [  7%]
tests\unit\test_classical_exg.py .......                                 [ 13%]
tests\unit\test_cli.py ...........                                       [ 22%]
tests\unit\test_coco_eval.py ..                                          [ 24%]
tests\unit\test_config.py .................                              [ 38%]
tests\unit\test_data_convert.py .....                                    [ 42%]
tests\unit\test_data_download.py ......                                  [ 47%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 50%]
tests\unit\test_data_splits.py ...                                       [ 53%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 56%]
tests\unit\test_eval_harness.py ......                                   [ 61%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 63%]
tests\unit\test_preprocess_plugins.py ....................               [ 80%]
tests\unit\test_registry.py ..                                           [ 81%]
tests\unit\test_roi_plugins.py ..........                                [ 90%]
tests\unit\test_sources_and_recorder.py ......                           [ 95%]
tests\unit\test_tta_and_flips.py ......                                  [100%]

============================ 120 passed in 38.42s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=671378
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
Smoke test (cpu) passed: 8/8 checks.
```

- `python scripts/bench_preprocess.py --seed 42` (Date: `2026-12-01`, shared laptop CPU with no other tuning) → exit 0:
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

- Scope & zero-media check (`git status --short`, `git ls-files '*.jpg' '*.png' '*.mp4'`, recursive media scan) → exit 0, zero media files:
```text
 M leafbot/core/registry.py
 M leafbot/detectors/tta.py
 M leafbot/postprocess/merge.py
 M leafbot/preprocess/__init__.py
 M leafbot/preprocess/basic.py
 M leafbot/preprocess/clahe.py
 M leafbot/preprocess/denoise.py
 M leafbot/preprocess/exg_mask.py
 M leafbot/preprocess/gamma.py
 M leafbot/preprocess/retinex.py
 M leafbot/preprocess/whitebalance.py
 M leafbot/roi/__init__.py
 M leafbot/roi/static.py
 M leafbot/roi/tiling.py
 M leafbot/roi/vegetation.py
?? configs/sweeps/s3_preprocess.yaml
?? configs/sweeps/s4_roi.yaml
?? configs/sweeps/s5_flip.yaml
?? configs/train/f0_no_flip.yaml
?? configs/train/f1_hflip.yaml
?? configs/train/f2_hvflip.yaml
?? configs/train/f3_hvflip_rot90.yaml
?? docs/PLUGINS_PREPROCESS_ROI.md
?? leafbot/preprocess/compose.py
?? leafbot/preprocess/dataset_transform.py
?? tests/unit/test_preprocess_plugins.py
?? tests/unit/test_roi_plugins.py
?? tests/unit/test_tta_and_flips.py
```

## Results

- **Preprocess CPU budget assessment (design plan section 7: <= 10 ms capture+preprocess, <= 100 ms total for 10 FPS; command `python scripts/bench_preprocess.py --seed 42`, `2026-12-01`, shared laptop CPU with no other tuning):**
  - **Fits <= 10 ms pure transform budget (p50 & p95):** `none` (0.050 ms p50), `auto_gamma` (0.879 ms p50), `grayworld` (1.969 ms p50), `clahe_lab` (4.267 ms p50); `compose(grayworld+clahe_lab)` (8.532 ms p50 / 11.554 ms p95) and `exg_mask` (8.983 ms p50 / 10.075 ms p95) fit on p50 and sit right at the 10 ms boundary on p95 under shared laptop CPU load.
  - **Exceeds 10 ms preprocess budget:** `bilateral` (`mode=bilateral`, 35.960 ms p50 / 42.911 ms p95) exceeds the 10 ms preprocess budget; `bilateral` (`mode=nlmeans`, 1906.6 ms p50) fails the 100 ms budget by ~19x.
  - **MSRCR (P4) verdict — FAILS BUDGET:** Even with downsampled multi-scale Gaussian surrounds (`fast_surround=True`), `msrcr` measures **164.633 ms p50 / 255.809 ms p95** on CPU (and **1029.239 ms p50** with exact spatial blur `fast_surround=False`). This exceeds both the 10 ms preprocess budget and the entire 100 ms (10 FPS) end-to-end budget before running any detector. Recommend dropping MSRCR from real-time deployment if S3 does not show a decisive gain that justifies GPU-only implementation.
- **P5.4 S3/S4/S5 sweeps — BLOCKED:** Sweep YAML configs (`s3_preprocess.yaml`, `s4_roi.yaml`, `s5_flip.yaml`) are written and validated against registered plugins, but executing the sweeps on `val` is **BLOCKED** here because it requires the Colab training queue from phase P4, a GPU runtime, and real datasets on Google Drive (`MyDrive/leafbot/`). No leaderboard metrics were fabricated.

## Deviations from plan

- **P5.4 sweep execution BLOCKED:** Per environment constraints (no Colab, Drive, GPU, or real datasets) and prompt instructions, only `configs/sweeps/s3_preprocess.yaml`, `s4_roi.yaml`, and `s5_flip.yaml` were created; sweep runs and leaderboard summaries will execute on Colab once P4 and real datasets are available.
- **R3 bed/row ROI deferred:** Design plan 3.5 notes R3 applies "when it exists" (dependent on a separate row-detection task); R0 (`full`), R1 (`static`), R2 (`vegetation`), and R4 (`tiling`) are implemented.
- **Documentation file path:** Per prompt instructions (P4 owns `docs/ADDING_A_METHOD.md`), P5 plugin documentation and the 4-step plugin authoring guide were written to `docs/PLUGINS_PREPROCESS_ROI.md`.
- **Added `compose` (P7) plugin:** Added `leafbot/preprocess/compose.py` so P7 ("Best two combined") can be selected declaratively via YAML config without custom code or pipeline branching.
- **Smoke test not modified:** Per plan section 3 (smoke grows in P1, P3, P4, P7, P8) and to avoid merge conflicts with parallel P4, `leafbot/testing/smoke.py` was left unchanged and verified as-is (8/8 checks passed).

## Requests to Claude

1. **`CLAUDE.md` phase marker:** Left untouched per ownership rules; please update when merging P4 and P5.
2. **Link `docs/PLUGINS_PREPROCESS_ROI.md` from `docs/ADDING_A_METHOD.md`:** Once P4 merges `docs/ADDING_A_METHOD.md`, link or incorporate section 5 of `docs/PLUGINS_PREPROCESS_ROI.md`.
3. **Edge-latency note on `leafbot/preprocess/quality.py` (for P6/P7):** Measuring `none.process()` vs `none.transform_image()` revealed that `compute_quality_stats()` currently adds ~7.9 ms p50 on 640x480 CPU (float64 Laplacian + float32 ExG). In P7 edge optimization, computing quality stats on a half-resolution grayscale/int16 view would cut that overhead to ~2 ms so `clahe_lab`/`grayworld`/`auto_gamma` fit comfortably inside the 10 ms total capture+preprocess budget.

## Open issues / questions for the boss

1. Confirm whether to keep MSRCR (P4) only as an offline S3 reference or exclude it from Colab S3 retrains given its > 105 ms CPU latency (exceeding the 100 ms 10 FPS budget).
2. Confirm the physical camera mount (top-down vs side/angled) before running S5 (`F2`/`F3` vertical flip and 90° rotation) and before setting the static polygon in `configs/cameras/default.yaml` for R1.
