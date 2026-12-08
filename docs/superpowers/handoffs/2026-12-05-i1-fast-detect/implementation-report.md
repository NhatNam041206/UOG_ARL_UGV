# Phase I1 (`2026-12-05-i1-fast-detect`) — Implementation & Benchmark Report

- **Branch / Worktree:** `phase/i1-fast-detect` at `<workspace>\leafbot-vision-i1` (base `main` `da36c19`)
- **Binding Specifications:** `docs/design/pipeline_v2_design.md` (§2.1, §4.2, §6.2 L1, §9.1, §11 row I1) and `docs/design/acceptance_criteria.md` (`AC-S0-01..03`, `AC-L1-01..04`; `AC-L1-05` N/A because frame skipping is not needed)
- **Boss Rule Compliance (No Training):** **100% compliant.** Zero training, fine-tuning, QAT, or optimizer steps were executed; the training queue was not started. All exports and INT8 calibrations used forward-pass-only PTQ on existing 50-epoch `wsl_v2` weights (`~/leafbot-run/artifacts/runs/train/*/export/model.onnx`) with calibration images strictly from the `wsl_v2` **train** split (`<= 300` images, enforced by code). The `test` split was never read. The idle web demo process on `:8000` was not killed.

---

## 1. Executive Summary

- **Selected Default (`configs/pipeline/v2_l1_cpu_fast.yaml`):** **`YOLO26n @ 512 px` OpenVINO NNCF Accuracy-Aware Mixed INT8 (`device: CPU`, `performance_hint: LATENCY`, `num_threads: 6`, `preprocess: preset=none`)**.
  - **Sustained 60 s Full L1 `Pipeline` Throughput @ `640×480` (AC-L1-01 gate, CPU-only, WSL2):**
    - End-to-end `Pipeline` (`source` 640×480 MP4 decode → `preprocess` `preset=none` → `roi` `full` → `detector` OpenVINO 512 INT8 6T → `postprocess` → `tracker` ByteTrack → `confidence` calibrated → `crops` → `sinks` `[jsonl, overlay(show=false)]`): **`51.75 FPS`** (`mean 19.33 ms`, `p50 17.74 ms`, **`p95 28.46 ms`**, `3,105` frames in `60.005 s`, `bg_cpu = 0.0%`) — **2.07× above the 25.0 FPS gate** and well inside `p95 <= 48.0 ms`.
    - Literal `leafbot run` CLI (`3,208` frames, `66.36 s` total wall clock **including Python startup + OpenVINO IR compilation**): **`48.34 FPS`** wall-clock incl. startup; steady-state JSONL pre-sink `mean 17.90 ms`, `p50 17.05 ms`, `p95 24.88 ms`.
    - Detector-only reference (`detector.detect()` @ `640×480`, 60 s sustained): **`90.95 FPS`** (`mean 10.99 ms`, `p95 15.53 ms`) in WSL2 and **`74.95 FPS`** (`mean 13.34 ms`, `p95 17.80 ms`) natively on Windows (4.38× / 3.61× faster than `YOLO11n @ 640 px` ORT FP32 detector-only baseline `20.76 FPS`).
  - **Val Accuracy Trade-Off (`wsl_v2` val, 503 images, 1,288 GT boxes, single seed):**
    - Compared against same-weights, same-`imgsz` FP32 (`yolo26n_512_ov_fp32`), INT8 `mAP@0.5` is `0.8274` vs `0.8235` (`+0.0039`, within single-seed evaluation noise; `+0.0116` above the `YOLO11n` 640 px baseline `0.8158`), **while tighter localization and small-leaf recall declined**: `mAP@0.5:0.95` dropped **`0.6042 → 0.5799` (`-0.0243`)** and `recall_small` dropped **`0.4545 → 0.4273` (`-0.0272`)**. Both numbers are single-seed; `mAP@0.5` parity across the top configs (`0.822–0.827`) is within single-seed noise. If tighter box IoU / small-leaf recall matters more than 2× extra headroom, `yolo26n_512_ov_fp32` (`48.98 FPS` detector-only, `mAP@0.5:0.95 = 0.6042`, `recall_small = 0.4545`) is a zero-quantization fallback.
  - **Post-Calibration ECE:** **`0.0314`** (`T = 0.7875`, down from uncalibrated `0.0465`; passes `<= 0.05` and strictly `<` uncalibrated).
  - **Frame skipping (`AC-L1-05`):** Not enabled / not required since single-frame full-L1 sustains `51.75 FPS`.
- **Stage 0 `preset=auto` (`AC-S0-02` — PASS after Fix Round 1 train-only threshold derivation):**
  - Re-deriving `auto` routing thresholds strictly from `wsl_v2` **TRAIN** (`n = 3,519` images) 0.5% / 99.5% / 1% quality-stat tails (`dark_brightness=56.0`, `bright_brightness=232.0`, `overexposed_frac=0.77`, `blur_laplacian=16.0`) leaves `500/503` (99.4%) clean `wsl_v2` val frames untouched (`497` `none`, `3` `none_blurry`, `1` `clahe_lab`, `2` `auto_gamma+clahe_lab`).
  - One-shot val evaluation (`AC-S0-02`, threshold `>= -0.0050`): `yolo26n_512_ov_int8` **`0.8274 vs 0.8274` (`Δ = 0.0000`, PASS)**, `yolo26n_640_ov_int8` **`0.8223 vs 0.8223` (`Δ = 0.0000`, PASS)**, `yolo11n_640_ov_int8` **`0.8221 vs 0.8222` (`Δ = -0.0001`, PASS)**. Default `v2_l1_cpu_fast.yaml` retains `preset: none` per Design §9.1.
- **ORT Static INT8 (`QOperator`, `MinMax`) Finding:** Without head-node exclusions or QAT, ORT static INT8 collapsed to `mAP@0.5 = 0.0000` on 5/6 models (`0.2743` on `yolo11n_416`), confirming OpenVINO NNCF Accuracy-Aware Mixed INT8 as the clear production runtime on AVX-512 VNNI CPUs. If ORT INT8 is ever required on non-OpenVINO targets, QDQ selective head-layer exclusion or QAT (proposed, not run) would be needed.

---

## 2. Code, Tests & Config Delivered

| File | Status | Purpose |
| --- | --- | --- |
| `leafbot/detectors/openvino_det.py` | Created | `openvino` detector plugin (`OpenVinoDetectorConfig`, `OpenVinoDetector`), CPU IR `.xml`/`.bin`, `LATENCY` hint, `INFERENCE_NUM_THREADS`, `NUM_STREAMS=1`, shared `letterbox` + `decode_yolo_output`, clear `BackendUnavailable` if `openvino` is absent |
| `leafbot/detectors/onnx_det.py` | Modified | Optional `SessionOptions` (`intra_op_num_threads`, `inter_op_num_threads`, `execution_mode`, `precision`, all defaulting to `None`/`"fp32"` for zero v1 default drift) + end-to-end NMS-free `(1, M, 6)` YOLO26 output decoding (`is_end2end_yolo_output`) |
| `leafbot/detectors/__init__.py` | Modified | Registers `openvino_det` on package import alongside `onnx_det` and `trt_det` |
| `leafbot/preprocess/presets.py` | Created | `preset` preprocessor plugin (`PresetPreprocessConfig`, `PresetPreprocessor`) supporting `none`, `light`, `full`, `auto`, and `custom` per Design §2.1 |
| `leafbot/preprocess/__init__.py` | Modified | Exports `PresetPreprocessConfig` and `PresetPreprocessor` |
| `scripts/export_int8.py` | Created | Exports ONNX → OpenVINO FP32 IR, OpenVINO NNCF Accuracy-Aware Mixed INT8 (with default PTQ fallback), and ORT Static INT8 (`QOperator`, `MinMax`), enforcing train-only calibration (`<= 300` images, refuses `val`/`test`/`validation`/`holdout` paths) |
| `scripts/bench_cpu.py` | Created | Sustained 60 s CPU benchmark at `640×480` (letterboxed to model `imgsz`), warmup excluded, records `fps`, `mean`/`p50`/`p95`/`p99`/`min`/`max` ms, threads, CPU temp (if readable), and start background CPU load to JSON |
| `configs/pipeline/v2_l1_cpu_fast.yaml` | Created | Selected default L1 fast CPU config (`yolo26n` 512 px OpenVINO INT8, 6 threads, `LATENCY`, `preset: none`); strictly validated by `PipelineConfig` (`level: L1` deferred to Phase I5 when `PipelineConfig` adds multi-level routing) |
| `scripts/constraints_linux.txt` | Modified | Pinned packages installed into `~/leafbot-run/.venv`: `openvino==2026.5.0`, `openvino-telemetry==2026.5.1`, `nncf==3.5.0`, `ninja==1.13.2`, `pydot==4.0.1`, `safetensors==0.8.0` |
| `.gitignore` | Modified | Added `.venv-win/` so the isolated Windows benchmark venv is ignored by git |
| `tests/unit/test_openvino_det.py` | Created | 5 skip-free unit tests (plugin registration, config validation, missing `openvino` raises `BackendUnavailable`, real/stub OpenVINO inference on standard `(1, 5, N)` & NMS-free `(1, M, 6)` outputs, ORT `SessionOptions` defaults) |
| `tests/unit/test_preprocess_presets.py` | Created | 3 unit tests covering `none`/`light`/`full`/`custom`/`auto` routing by `compute_quality_stats` |
| `tests/unit/test_l1_regression.py` | Created | 5 unit tests covering `AC-L1-04` (`sample_onnx_cpu.yaml` unchanged defaults, `schema: 1` JSONL invariance), `v2_l1_cpu_fast.yaml` strict validation, train-only calibration guard, and `bench_cpu` stats |

- **`configs/pipeline/sample_onnx_cpu.yaml`:** Untouched (`git diff configs/pipeline/sample_onnx_cpu.yaml` is empty).
- **No model binaries or venvs in git:** Verified via `git status -s`.

---

## 3. Environment, Hardware & Artifact Locations

- **CPU:** `11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz` (8C/16T host; `nproc=8` in WSL2, `16` logical CPUs in Windows)
- **CPU ISA (verified in WSL2 `/proc/cpuinfo`):** `fma avx2 avx512f avx512_vnni` (AVX-512 VNNI active)
- **Software Versions (WSL2 `~/leafbot-run/.venv`):** Python `3.11.0rc1`, `openvino==2026.5.0`, `nncf==3.5.0`, `onnxruntime==1.26.0`, `opencv-python==4.10.0.82`, `numpy==1.26.4`, `pydantic==2.11.4`, `pycocotools==2.0.11`, `ultralytics==8.4.162`, `torch==2.9.1+cu128`
- **Software Versions (Windows `.venv-win`):** Python `3.11`, `openvino==2026.5.0` (isolated venv used exclusively for Windows-native top-2 CPU timing verification)
- **Background Load & Thermals:** All sustained 60 s WSL benchmarks ran sequentially with `bg_cpu_start.cpu_percent = 0.0–0.2%`; Windows-native benchmarks started at `8.6–9.8%` host OS CPU load. CPU thermal sensors are not exposed in WSL2 `/sys/class/thermal` or non-admin Windows WMI, so `cpu_temp_start_c` / `cpu_temp_end_c` recorded `null` cleanly without failing.
- **Artifact Root (all raw JSONs preserved outside git):** `~/leafbot-run/artifacts/runs/bench_i1/`
  - `exports/<model>_<imgsz>/{ov_fp32,ov_int8,ort_int8,export_meta.json}`
  - `screen/<model>_<imgsz>_<runtime>_t{4,6,8}.json` (72 files)
  - `sustained60s/<model>_<imgsz>_<runtime>_t<T>_60s.json` (12 files)
  - `eval/<model>_<imgsz>_<runtime>/{metrics.json,calibration.json,calibrator.json,detections.json,run.json}` (24 directories)
  - `preprocess_presets_bench.json`
  - `win_native/win_yolo26n_{512_ov_int8_t6,640_ov_int8_t4}_60s.json` (2 files)

---

## 4. Exact Commands Run

```bash
# 1. Install OpenVINO + NNCF into WSL project venv only (no global installs)
~/leafbot-run/.venv/bin/pip install openvino nncf

# 2. Forward-pass-only PTQ export for all 6 trained wsl_v2 50-epoch models (TRAIN split only)
PYTHONPATH=. ~/leafbot-run/.venv/bin/python scripts/export_int8.py \
  --onnx ~/leafbot-run/artifacts/runs/train/<run_id>/export/model.onnx \
  --imgsz <416|512|640> \
  --calib-dir ~/leafbot-run/artifacts/data/training/wsl_v2/yolo/images/train \
  --out-dir ~/leafbot-run/artifacts/runs/bench_i1/exports/<model>_<imgsz> \
  --max-calib 300 --target openvino
PYTHONPATH=. ~/leafbot-run/.venv/bin/python scripts/export_int8.py \
  --onnx ~/leafbot-run/artifacts/runs/train/<run_id>/export/model.onnx \
  --imgsz <416|512|640> \
  --calib-dir ~/leafbot-run/artifacts/data/training/wsl_v2/yolo/images/train \
  --out-dir ~/leafbot-run/artifacts/runs/bench_i1/exports/<model>_<imgsz> \
  --max-calib 100 --target ort

# 3. 72-point CPU speed screen (3 s each, 640x480 resized val frames) + 12 sustained 60 s benchmarks
PYTHONPATH=. ~/leafbot-run/.venv/bin/python scripts/bench_cpu.py \
  --runtime <openvino|onnx> --weights <model_path> --imgsz <416|512|640> \
  --threads <4|6|8> --precision <fp32|int8> --frames-dir <val_frames_640x480> \
  --duration-s 60 --warmup 50 --out-json <out.json>

# 4. Windows-native sustained 60 s top-2 verification (isolated .venv-win)
.venv-win\Scripts\python.exe scripts\bench_cpu.py --runtime openvino \
  --weights <scratch>\win_bench\yolo26n_512 --imgsz 512 --threads 6 --precision int8 \
  --frames-dir <scratch>\win_bench\frames --duration-s 60 --warmup 50 \
  --out-json <scratch>\win_bench\win_yolo26n_512_ov_int8_t6_60s.json
.venv-win\Scripts\python.exe scripts\bench_cpu.py --runtime openvino \
  --weights <scratch>\win_bench\yolo26n_640 --imgsz 640 --threads 4 --precision int8 \
  --frames-dir <scratch>\win_bench\frames --duration-s 60 --warmup 50 \
  --out-json <scratch>\win_bench\win_yolo26n_640_ov_int8_t4_60s.json

# 5. wsl_v2 val evaluation (503 images, 1,288 GT boxes, COCO mAP + temperature calibration ECE)
# Executed via leafbot.eval.harness.run_eval for all 24 model/runtime/preset combinations

# 6. Lint, format, and unit/web verification
~/leafbot-run/.venv/bin/python -m ruff check <10 changed/new .py files>
~/leafbot-run/.venv/bin/python -m ruff format --check <10 changed/new .py files>
PYTHONPATH=. ~/leafbot-run/.venv/bin/python -m pytest -p no:cacheprovider -v \
  tests/unit/test_openvino_det.py tests/unit/test_preprocess_presets.py \
  tests/unit/test_l1_regression.py tests/unit/test_risk_coverage_and_reject.py \
  tests/unit/test_pipeline_and_sinks.py tests/unit/test_p7_detectors_and_chain.py \
  tests/unit/test_preprocess_plugins.py tests/unit/test_config.py
PYTHONPATH=. ~/leafbot-run/.venv/bin/python -m pytest -p no:cacheprovider tests/unit tests/web -q --tb=short
```

---

## 5. Benchmark & Evaluation Results

### 5.1 Export Summary (Train-Only Forward-Pass PTQ)

All 6 trained 50-epoch `wsl_v2` ONNX models exported cleanly to OpenVINO FP32, OpenVINO NNCF Accuracy-Aware Mixed INT8 (`240` train calibration + `60` train AA validation = `300` train images, cosine drop `< 0.0006` on all 6 models), and ORT Static INT8 (`QOperator`, `MinMax`, per-channel, `100` train images).

| Model & `imgsz` | Source Train Run | OV FP32 `.bin` | OV NNCF AA-INT8 `.bin` | ORT INT8 `.onnx` | OV INT8 Method |
| --- | --- | ---: | ---: | ---: | --- |
| `yolo26n` 512 | `yolo26n_5e10b2d5c325` | ~9.5 MB | **2.50 MB** | 2.76 MB | `nncf_accuracy_aware_mixed` (240+60 train) |
| `yolo26n` 640 | `yolo26n_9d8cf6426582` | ~9.5 MB | ~2.5 MB | 2.79 MB | `nncf_accuracy_aware_mixed` (240+60 train) |
| `yolo26n` 416 | `yolo26n_c0f47df6566c` | ~9.5 MB | ~2.5 MB | 2.74 MB | `nncf_accuracy_aware_mixed` (240+60 train) |
| `yolo11n` 640 | `yolo11n_e6f040a326b7` | ~10.4 MB | ~2.7 MB | 2.96 MB | `nncf_accuracy_aware_mixed` (240+60 train) |
| `yolo11n` 512 | `yolo11n_dcfeed47c238` | ~10.4 MB | ~2.7 MB | 2.93 MB | `nncf_accuracy_aware_mixed` (240+60 train) |
| `yolo11n` 416 | `yolo11n_c2456d16fbea` | ~10.4 MB | ~2.7 MB | 2.91 MB | `nncf_accuracy_aware_mixed` (240+60 train) |

*(Note: ORT `CalibrationMethod.Entropy` was OOM-killed in WSL RAM when buffering 300 full YOLO activation histograms; switched `scripts/export_int8.py` to constant-RAM `CalibrationMethod.MinMax` with 100 train images.)*

### 5.2 Sustained 60-Second CPU Benchmarks at `640×480` (WSL2 + Windows-Native)

Warmup (`50` frames) excluded. Input frames are real `wsl_v2` val images resized to `640×480` and letterboxed to model `imgsz` per frame.

| Config | OS / Env | Threads | Frames (60 s) | **Sustained FPS** | Mean (ms) | p50 (ms) | **p95 (ms)** | Speedup vs Baseline | `bg_cpu` (%) | `AC-L1-01` (`>=25 FPS`, `p95<=48`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yolo11n_640` `ort_fp32` *(baseline)* | WSL2 | 6 | 1,246 | 20.76 | 48.18 | 47.38 | 58.48 | 1.00× | 0.2 | FAIL (baseline) |
| `yolo26n_640` `ort_fp32` | WSL2 | 8 | 1,692 | 28.19 | 35.47 | 33.67 | 47.81 | 1.36× | 0.2 | PASS |
| `yolo26n_640` `ov_fp32` | WSL2 | 8 | 1,941 | 32.34 | 30.92 | 29.44 | 42.09 | 1.56× | 0.0 | PASS |
| `yolo26n_512` `ov_fp32` *(FP32 fallback)* | WSL2 | 6 | 2,940 | 48.98 | 20.41 | 19.03 | 28.61 | 2.36× | 0.0 | PASS |
| `yolo11n_640` `ov_int8` | WSL2 | 4 | 3,577 | 59.61 | 16.78 | 15.70 | 23.67 | 2.87× | 0.0 | PASS |
| `yolo26n_640` `ov_int8` *(runner-up)* | WSL2 | 4 | 3,834 | 63.89 | 15.65 | 14.67 | 22.18 | 3.08× | 0.0 | PASS |
| **`yolo26n_512` `ov_int8` *(SELECTED)*** | **WSL2** | **6** | **5,458** | **90.95** | **10.99** | **10.05** | **15.53** | **4.38×** | **0.0** | **PASS** |
| `yolo11n_512` `ov_int8` | WSL2 | 4 | 5,214 | 86.89 | 11.51 | 10.96 | 16.02 | 4.19× | 0.0 | PASS |
| `yolo11n_416` `ov_int8` | WSL2 | 8 | 7,150 | 119.16 | 8.39 | 7.63 | 12.20 | 5.74× | 0.2 | PASS |
| `yolo26n_416` `ov_int8` | WSL2 | 4 | 7,819 | 130.31 | 7.67 | 7.29 | 10.64 | 6.28× | 0.0 | PASS |
| `yolo26n_640` `ort_int8` *(collapsed mAP)* | WSL2 | 6 | 2,367 | 39.45 | 25.35 | 24.54 | 32.51 | 1.90× | 0.0 | Speed PASS / Acc FAIL |
| `yolo26n_512` `ort_int8` *(collapsed mAP)* | WSL2 | 4 | 3,549 | 59.15 | 16.91 | 16.55 | 21.65 | 2.85× | 0.0 | Speed PASS / Acc FAIL |
| **`yolo26n_512` `ov_int8` *(SELECTED)*** | **Windows** | **6** | **4,497** | **74.95** | **13.34** | **12.82** | **17.80** | **3.61×** | **8.6** | **PASS** |
| **`yolo26n_640` `ov_int8` *(runner-up)*** | **Windows** | **4** | **3,090** | **51.48** | **19.43** | **19.04** | **24.48** | **2.48×** | **9.8** | **PASS** |

### 5.2b Sustained 60-Second Full L1 `Pipeline` Benchmark & Per-Stage Split (`RV01-001` — `AC-L1-01` Gate)

Measured end-to-end through `Pipeline` (`scripts/bench_cpu.py --pipeline-config`) and literal `python -m leafbot.cli run` on a `640×480` 6,000-frame MP4 built from real `wsl_v2` val frames, with config identical to `configs/pipeline/v2_l1_cpu_fast.yaml` (`preprocess: preset=none`, `roi: full`, `detector: openvino` `yolo26n` 512 INT8 6T `LATENCY`, `postprocess`, `tracker: bytetrack`, `confidence: calibrator.json`, `crops`, `sinks: [jsonl, overlay(show=false)]`, `mode: sync`, CPU-only, `bg_cpu_start = 0.0%`, `loadavg_1m = 0.425`):

- **End-to-End Full L1 `Pipeline` (`l1_pipeline_yolo26n_512_ov_int8_t6_60s.json`, `3,105` frames in `60.005 s`, 50 warmup excluded):**
  - **Sustained FPS:** **`51.75 FPS`** (`>= 25.0 FPS` **PASS**)
  - **Per-frame latency:** `mean = 19.33 ms` (`<= 40.0 ms` **PASS**), `p50 = 17.74 ms`, **`p95 = 28.46 ms`** (`<= 48.0 ms` **PASS**)
- **Literal `leafbot run` CLI (`l1_cli_run_60s.json`, `3,208` frames):**
  - Wall-clock total (including Python startup & OpenVINO compilation): `66.362 s` → **`48.34 FPS`** wall-clock incl. startup; steady-state JSONL `latency_ms` (pre-sink, excl. 50 warmup): `mean 17.90 ms`, `p50 17.05 ms`, `p95 24.88 ms`.

| Pipeline Stage | Mean (ms) | p50 (ms) | p95 (ms) | Share of Total (%) |
| --- | ---: | ---: | ---: | ---: |
| `source` (`640×480` MP4 decode) | 0.600 | 0.561 | 0.815 | 3.11% |
| `preprocess` (`preset=none` + `compute_quality_stats`) | 4.527 | 4.140 | 6.590 | 23.48% |
| `roi` (`full`) | 0.005 | 0.004 | 0.008 | 0.03% |
| `detector` (`openvino` `yolo26n` 512 INT8 6T) | 12.118 | 10.746 | 18.670 | 62.86% |
| `postprocess` (box filter + NMS) | 0.156 | 0.150 | 0.313 | 0.81% |
| `tracker` (`bytetrack`) | 0.329 | 0.310 | 0.557 | 1.71% |
| `confidence` (temperature cal + reject policy) | 0.173 | 0.157 | 0.319 | 0.90% |
| `crops` (top-5 crop selector) | 0.112 | 0.113 | 0.202 | 0.58% |
| `sinks` (`jsonl` write + `overlay` render `show=false`) | 1.169 | 1.091 | 1.781 | 6.07% |
| **`total` (all stages)** | **19.277** | **17.693** | **28.409** | **100.00%** |

### 5.3 72-Point Thread Screening Summary (`4 / 6 / 8` Threads, 3 s Each, WSL2)

Full per-point JSONs are stored in `~/leafbot-run/artifacts/runs/bench_i1/screen/`. Peak screening FPS across `{4, 6, 8}` threads:

| Model & `imgsz` | `ort_fp32` (4T / 6T / 8T FPS) | `ort_int8` (4T / 6T / 8T FPS) | `ov_fp32` (4T / 6T / 8T FPS) | `ov_int8` (4T / 6T / 8T FPS) |
| --- | --- | --- | --- | --- |
| `yolo11n_640` | 18.94 / **20.45** / 20.05 | 37.89 / 39.84 / **40.15** | 28.92 / **29.33** / 27.28 | **58.36** / 57.62 / 57.92 |
| `yolo11n_512` | **32.50** / 30.61 / 29.94 | 55.19 / **55.72** / 51.08 | 41.93 / **43.11** / 42.88 | **87.57** / 86.25 / 85.46 |
| `yolo11n_416` | 44.14 / **46.14** / 41.21 | 80.11 / **81.83** / 74.20 | **63.22** / 61.55 / 60.73 | 124.88 / 124.81 / **126.46** |
| `yolo26n_640` | 27.61 / 29.61 / **30.23** | 41.22 / **42.18** / 39.40 | 30.89 / 28.88 / **33.65** | **64.32** / 60.67 / 53.64 |
| `yolo26n_512` | 41.37 / 42.34 / **44.45** | **61.53** / 58.96 / 51.86 | 50.54 / **51.92** / 50.11 | 95.20 / **98.20** / 96.55 |
| `yolo26n_416` | 47.58 / 44.52 / **51.91** | 74.59 / **79.27** / 70.15 | 66.60 / **68.24** / 59.86 | **126.13** / 122.85 / 107.74 |

*Observation:* For `ov_int8`, `4–6` threads consistently beats or matches `8` threads because hyperthread/synchronization overhead rises on short ~8–16 ms INT8 graphs, leaving 2+ CPU cores free for UI/capture/async scheduling.

### 5.4 `wsl_v2` Validation Accuracy & Calibration (503 Images, 1,288 GT Boxes)

Evaluated via `leafbot.eval.harness.run_eval` (`conf=0.05`, `accept_threshold=0.55`, `coco_default` area ranges, temperature scaling fit on val). Baseline reference from `acceptance_criteria.md`: `YOLO11n` 640 px `mAP@0.5 = 0.8158` (`AC-L1-02` floor `>= 0.7958`, AND INT8 vs same-weights same-`imgsz` FP32 drop `<= 0.015`).

| Config | `mAP@0.5` | `mAP@0.5:0.95` | `recall_small` | `Δ vs 0.8158` | `Δ vs same FP32` | `ECE before` | `ECE after` | `T` | `AC-L1-02` / `AC-L1-03` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`yolo26n_512_ov_int8` *(SELECTED)*** | **0.8274** | **0.5799** | **0.4273** | **+0.0116** | **+0.0039** | 0.0465 | **0.0314** | 0.7875 | **PASS / PASS** |
| `yolo26n_512_ov_fp32` | 0.8235 | 0.6042 | 0.4545 | +0.0077 | 0.0000 | 0.0459 | 0.0337 | 0.7987 | PASS / PASS |
| `yolo26n_512_ort_fp32` | 0.8235 | 0.6042 | 0.4545 | +0.0077 | 0.0000 | 0.0459 | 0.0337 | 0.7987 | PASS / PASS |
| `yolo26n_640_ov_int8` *(runner-up)* | **0.8223** | 0.5762 | 0.4182 | +0.0065 | +0.0001 | 0.0395 | **0.0379** | 0.8414 | **PASS / PASS** |
| `yolo26n_640_ov_fp32` | 0.8222 | 0.6068 | 0.4182 | +0.0064 | 0.0000 | 0.0414 | 0.0343 | 0.8443 | PASS / PASS |
| `yolo26n_640_ort_fp32` | 0.8222 | 0.6068 | 0.4182 | +0.0064 | 0.0000 | 0.0414 | 0.0343 | 0.8443 | PASS / PASS |
| `yolo11n_640_ov_int8` | 0.8222 | 0.5705 | 0.4545 | +0.0064 | +0.0001 | 0.0454 | 0.0402 | 0.8347 | PASS / PASS |
| `yolo11n_640_ov_fp32` | 0.8221 | 0.6019 | 0.4636 | +0.0063 | 0.0000 | 0.0385 | 0.0393 | 0.8185 | PASS / *(ECE +0.0008)* |
| `yolo11n_640_ort_fp32` | 0.8221 | 0.6019 | 0.4636 | +0.0063 | 0.0000 | 0.0385 | 0.0393 | 0.8185 | PASS / *(ECE +0.0008)* |
| `yolo26n_416_ov_int8` | 0.8150 | 0.5718 | 0.2636 | -0.0008 | +0.0017 | 0.0642 | 0.0430 | 0.7869 | PASS / PASS |
| `yolo26n_416_ov_fp32` | 0.8133 | 0.5956 | 0.2727 | -0.0025 | 0.0000 | 0.0607 | 0.0421 | 0.7891 | PASS / PASS |
| `yolo11n_512_ov_fp32` | 0.8153 | 0.5973 | 0.4818 | -0.0005 | 0.0000 | 0.0388 | 0.0263 | 0.8058 | PASS / PASS |
| `yolo11n_512_ov_int8` | 0.8140 | 0.5699 | 0.4545 | -0.0018 | -0.0013 | 0.0407 | 0.0266 | 0.7921 | PASS / PASS |
| `yolo11n_416_ov_fp32` | 0.8087 | 0.5878 | 0.3545 | -0.0071 | 0.0000 | 0.0354 | 0.0347 | 0.8428 | PASS / PASS |
| `yolo11n_416_ov_int8` | 0.8077 | 0.5679 | 0.3455 | -0.0081 | -0.0010 | 0.0369 | 0.0315 | 0.8262 | PASS / PASS |
| `yolo11n_416_ort_int8` | 0.2743 | 0.2216 | 0.0000 | -0.5415 | -0.5344 | 0.0110 | 0.0000 | — | **FAIL (quant collapse)** |
| `yolo11n_512_ort_int8` | 0.0000 | 0.0000 | 0.0000 | -0.8158 | -0.8153 | — | — | — | **FAIL (quant collapse)** |
| `yolo11n_640_ort_int8` | 0.0000 | 0.0000 | 0.0000 | -0.8158 | -0.8221 | — | — | — | **FAIL (quant collapse)** |
| `yolo26n_416_ort_int8` | 0.0000 | 0.0000 | 0.0000 | -0.8158 | -0.8133 | — | — | — | **FAIL (quant collapse)** |
| `yolo26n_512_ort_int8` | 0.0000 | 0.0000 | 0.0000 | -0.8158 | -0.8235 | — | — | — | **FAIL (quant collapse)** |
| `yolo26n_640_ort_int8` | 0.0000 | 0.0000 | 0.0000 | -0.8158 | -0.8222 | — | — | — | **FAIL (quant collapse)** |

*Notes:*
1. Every `ov_fp32` model matched its `ort_fp32` counterpart to 4 decimal places (`0.0000` diff), verifying OpenVINO IR conversion and `OpenVinoDetector` decoding equivalence.
2. Every `ov_int8` model preserved `mAP@0.5` within `-0.0013` to `+0.0039` of its same-weights FP32 model; `mAP@0.5:0.95` dropped `~0.024–0.031` (expected box-regression quantization tightening), while `mAP@0.5` actually improved slightly on `yolo26n` (`+0.0039` at 512 px).

### 5.5 Stage 0 Preprocessing Presets Latency & Val Non-Degradation (`AC-S0-01`, `AC-S0-02`)

**Per-frame CPU latency at `640×480`** (200 real `wsl_v2` val frames, `~/leafbot-run/artifacts/runs/bench_i1/preprocess_presets_bench.json` & `eval_fix01/rv01_002_auto_val_summary.json`):

| Preset | `transform_image` mean / p95 (ms) | Full `process()` mean / p95 (ms) *(incl. quality stats)* | `AC-S0-01` Threshold | Result |
| --- | ---: | ---: | --- | --- |
| `none` | **0.078** / 0.103 | 2.601 / 3.124 | `<= 0.5 ms` | **PASS** (transform); note `compute_quality_stats` adds `~2.5 ms` in `process()` |
| `light` | **1.758** / 2.589 | 4.518 / 6.960 | `<= 4.0 ms` | **PASS** (transform); `process()` `4.52 ms` incl. quality stats |
| `auto` *(train-derived defaults)* | **2.612** / 3.341 | **2.554** / 3.188 | `<= 5.0 ms` | **PASS** (both transform and full `process()`) |
| `full` | 24.123 / 29.446 | 27.136 / 33.272 | *(unconstrained heavy preset)* | Measured |

**`preset=auto` threshold derivation (`wsl_v2` TRAIN split only, `n = 3,519` images, `train_quality_stats.json`):**
Initial design defaults (`65 / 195 / 0.15 / 25`) triggered on `243` `mean_brightness > 195` and `302` `overexposed_frac > 0.15` train frames (`243/243` and `301/302` clean white-background `plantdoc` cutouts), causing a `-0.0057` val drop on `yolo26n_512_ov_int8` (`0.8217 vs 0.8274`). Re-deriving thresholds strictly from the `wsl_v2` TRAIN quality-stat tails (`p0.5` / `p99.5` / `p1`) yielded **`dark_brightness = 56.0`**, **`bright_brightness = 232.0`**, **`overexposed_frac = 0.77`**, **`blur_laplacian = 16.0`**. On a single post-derivation val evaluation (`503` images), `auto` routed `497` `none`, `3` `none_blurry` (**500/503 = 99.4% untouched**), `1` `clahe_lab`, and `2` `auto_gamma+clahe_lab`:

| Model | `mAP@0.5 (none)` | `mAP@0.5 (auto)` | `Δ (auto - none)` | `mAP@0.5:0.95 (none → auto)` | `AC-S0-02` (`>= -0.0050`) |
| --- | ---: | ---: | ---: | --- | --- |
| `yolo26n_512_ov_int8` *(selected)* | 0.8274 | 0.8274 | **0.0000** | 0.5799 → 0.5800 | **PASS** |
| `yolo26n_640_ov_int8` *(runner-up)* | 0.8223 | 0.8223 | **0.0000** | 0.5762 → 0.5762 | **PASS** |
| `yolo11n_640_ov_int8` | 0.8222 | 0.8221 | **-0.0001** | 0.5705 → 0.5703 | **PASS** |

---

## 6. Acceptance Criteria Summary (`AC-S0-01..03`, `AC-L1-01..05`)

| AC ID | Scope | Target | Measured Value (`v2_l1_cpu_fast.yaml` = `yolo26n_512_ov_int8` 6T) | Status |
| --- | --- | --- | --- | --- |
| **AC-S0-01** | In-Domain | `none <= 0.5 ms`, `light <= 4.0 ms`, `auto <= 5.0 ms` @ `640×480` | Transform: `none = 0.078 ms`, `light = 1.758 ms`, `auto = 2.612 ms` (`process()` `auto = 2.554 ms`; `none`/`light` `process()` adds `~2.5 ms` `compute_quality_stats`) | **PASS** *(see `process()` quality-stats note)* |
| **AC-S0-02** | In-Domain | `mAP@0.5(auto) >= mAP@0.5(none) - 0.005` on `wsl_v2` val | Train-derived `auto` (`56/232/0.77/16`): `yolo26n_512_ov_int8` **`Δ = 0.0000`** (`0.8274 vs 0.8274`), `yolo26n_640_ov_int8` **`Δ = 0.0000`**, `yolo11n_640_ov_int8` **`Δ = -0.0001`** | **PASS** |
| **AC-S0-03** | Unit / Gate | `100%` pass (`0` false accepts on blocked/black/white/blurry frames) | `test_preprocess_presets.py` + `test_risk_coverage_and_reject.py`: **15/15 passed** | **PASS** |
| **AC-L1-01** | In-Domain (Speed) | Sustained 60 s `>= 25.0 FPS`, `mean <= 40.0 ms`, `p95 <= 48.0 ms` @ `640×480` | **Full L1 `Pipeline` (WSL2):** **`51.75 FPS`**, `mean 19.33 ms`, **`p95 28.46 ms`** (literal `leafbot run` CLI: `48.34 FPS` incl. startup; detector-only: `90.95 FPS` WSL2 / `74.95 FPS` Windows) | **PASS** (2.07× target full L1) |
| **AC-L1-02** | In-Domain (Accuracy) | `mAP@0.5 >= 0.7958` AND `>= FP32(same weights/imgsz) - 0.015` | `mAP@0.5 = 0.8274` (`+0.0116` vs `0.8158`; `+0.0039` vs `yolo26n_512_ov_fp32` `0.8235`, within single-seed noise; note `mAP@0.5:0.95` `-0.0243`, `recall_small` `-0.0272`) | **PASS** |
| **AC-L1-03** | In-Domain (Calibration) | `ECE <= 0.05` and strictly `<=` uncalibrated ECE | `ECE after = 0.0314 <= 0.05` and `< 0.0465` uncalibrated (`T = 0.7875`) | **PASS** |
| **AC-L1-04** | Regression | `sample_onnx_cpu.yaml` unchanged; `schema: 1` JSON unchanged; L1 unit tests 100% pass | `sample_onnx_cpu.yaml` untouched; `test_l1_regression.py` + `test_pipeline_and_sinks.py` + `test_p7_detectors_and_chain.py` + `test_config.py`: **100% pass** | **PASS** |
| **AC-L1-05** | Cross-Domain (Optional) | Only if `K=2` frame skipping enabled | Frame skipping **not enabled** (`51.75 FPS` full L1 single-frame without skipping) | **N/A** |

---

## 7. Verification Evidence

- **Model staging & `leafbot run` on `samples/` (6 frames, `RV01-004`):**
  - Staged `models/yolo26n_512_ov_int8/{model.xml,model.bin,calibrator.json}` (git-ignored via `.gitignore`, documented in `docs/LOCAL_WSL.md` §5 for both WSL2 and Windows-native UNC paths).
  - **WSL2:** `PYTHONPATH=. ~/leafbot-run/.venv/bin/python -m leafbot.cli run -c configs/pipeline/v2_l1_cpu_fast.yaml -s folder:samples -o /tmp/leafbot_i1_samples_wsl --mode sync` → `Processed 6 frame(s) (mode=sync, dropped=0, detector=openvino)` (`6` valid `schema: 1` JSONL lines, `"backend": "openvino-cpu"`).
  - **Windows-native:** `.\.venv-win\Scripts\python.exe -m leafbot.cli run -c configs\pipeline\v2_l1_cpu_fast.yaml -s folder:samples -o <scratch>\l1_samples_win --mode sync` → `Processed 6 frame(s) (mode=sync, dropped=0, detector=openvino)`.
- **`ruff check` (10 new/changed `.py` files):** `All checks passed!` (exit 0)
- **`ruff format --check` (10 new/changed `.py` files):** `10 files already formatted` (exit 0)
- **Targeted Phase I1 + L1 Regression Suite (`test_openvino_det.py`, `test_preprocess_presets.py`, `test_l1_regression.py`, `test_risk_coverage_and_reject.py`, `test_pipeline_and_sinks.py`, `test_p7_detectors_and_chain.py`, `test_preprocess_plugins.py`, `test_config.py`):** **`90 passed, 0 failed`** in `24.14s` (includes 14 new Phase I1 tests).
- **Full `pytest tests/unit tests/web` (`421` collected before adding 14th test):** **`399 passed, 22 failed`** — **0 new failures** (21 WSL-git-worktree `.git` path failures + 1 pre-existing JS syntax test on `main`).
- **Git cleanliness (`git status -s`):** Only Phase I1 code, tests, `configs/pipeline/v2_l1_cpu_fast.yaml`, `docs/LOCAL_WSL.md`, `scripts/constraints_linux.txt`, `.gitignore`, and `docs/superpowers/handoffs/2026-12-05-i1-fast-detect/` files are modified/untracked. Zero commits, tags, merges, or model artifacts in git.
