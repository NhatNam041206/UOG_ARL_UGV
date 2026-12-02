# Fix Round 1: 2026-12-02-wslgpu

Addresses [review-01.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/docs/superpowers/handoffs/2026-12-02-wslgpu/review-01.md) (RV01-001, RV01-002, RV01-003).

## Issue dispositions

### RV01-001 — `FIXED` (MAJOR: unique training filenames, hard-fail collision guard, `wsl_v2` rebuild)

- **Audit of all four canonical datasets (`blackgram`, `bracot`, `plantdoc`, `rocole`):**
  ```text
  [blackgram] images=587  distinct_file_name=587  distinct_basename=587  dup_full=0  dup_base=0  max_basename_bytes=10   dup_parent_stem=0
  [bracot]    images=300  distinct_file_name=300  distinct_basename=300  dup_full=0  dup_base=0  max_basename_bytes=19   dup_parent_stem=0
  [plantdoc]  images=2593 distinct_file_name=2592 distinct_basename=2576 dup_full=1  dup_base=17 max_basename_bytes=215  dup_parent_stem=0
  [rocole]    images=1560 distinct_file_name=1560 distinct_basename=1560 dup_full=0  dup_base=0  max_basename_bytes=12   dup_parent_stem=0
  ```
  - `blackgram`, `bracot`, and `rocole` have zero basename or relative-path collisions.
  - `plantdoc` had 16 pairs with identical basenames across `TEST/` and `TRAIN/` (`0.jpg`, `0000.jpg`, `1421_0.jpeg?itok=FMtmgePj.jpg`, `2013Corn_GrayLeafSpot_0815_0003.JPG.jpg`, `2015070295153021.jpg`, `5816740026_d42ef24413_Phytophthora-Infestans.jpg`, `IMG_42231.jpg`, `backus-056-potato-blight.jpg`, `blueberry-leaves-normal-above-and-iron-deficient-below-bgahf8.jpg`, `corn-gray-leaf-spot-f4.jpg`, `early-blight-septoria-ls-fig-3.jpg`, `earlyblightpotato.jpg`, `image.jpg`, `irish-blight-symptoms-on-potato-leaves-atmf8b.jpg`, `tomato_V8.jpg`, `tylcv-seminar-1-638.jpg`) plus 1 duplicate `TRAIN/Early-blight.jpg` where one record is already excluded as `ambiguous`.
- **Code fix ([leafbot/data/colab.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/data/colab.py)):**
  - Added `_unique_training_filename(dataset, rel_file_name, max_bytes=240)` preserving the immediate parent/split folder plus a deterministic 8-char SHA-256 of the full POSIX relative path (`<dataset>__<parent>_<hash>__<basename>`, bounded to 240 bytes for ext4 `NAME_MAX`).
  - Added hard-fail collision checks in `prepare_training_data` raising `ValueError` immediately if any two records map to the same output filename **or** the same YOLO `.txt` label stem.
- **Unit tests ([tests/unit/test_local_driver.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/tests/unit/test_local_driver.py)):**
  - `test_prepare_training_data_preserves_same_named_images_in_different_folders`: verifies two `0.jpg` files in `TRAIN/` (`220x376`) and `TEST/` (`480x360`) remain distinct on disk with matching pixel dimensions and `coco_images == distinct_file_names == yolo_images == yolo_labels`.
  - `test_prepare_training_data_fails_hard_on_duplicate_filename`: verifies two non-ambiguous records mapping to the same filename fail hard with `ValueError("Duplicate training filename")`.
- **Rebuilt dataset `wsl_v2` verification (artifact root & local stage):**
  ```json
  {
    "artifact_root": {
      "disk_images": 5028,
      "splits": {
        "train": { "coco_images": 3519, "distinct_file_names": 3519, "coco_boxes": 9602, "yolo_images": 3519, "yolo_labels": 3519 },
        "val":   { "coco_images": 503,  "distinct_file_names": 503,  "coco_boxes": 1289, "yolo_images": 503,  "yolo_labels": 503 },
        "test":  { "coco_images": 1006, "distinct_file_names": 1006, "coco_boxes": 5997 }
      }
    },
    "local_stage": {
      "disk_images": 5028,
      "splits": {
        "train": { "coco_images": 3519, "distinct_file_names": 3519, "coco_boxes": 9602, "yolo_images": 3519, "yolo_labels": 3519 },
        "val":   { "coco_images": 503,  "distinct_file_names": 503,  "coco_boxes": 1289, "yolo_images": 503,  "yolo_labels": 503 },
        "test":  { "coco_images": 1006, "distinct_file_names": 1006, "coco_boxes": 5997 }
      }
    }
  }
  ```
  `leakage`: `"none (assert_no_split_leakage passed)"`; `test` split remains locked and untouched.

### RV01-002 — `FIXED` (MINOR: report 4(a) Done summary accuracy)

- Updated [report.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/docs/superpowers/handoffs/2026-12-02-wslgpu/report.md#L19) so the Done bullet for 4(a) explicitly distinguishes total VRAM (`4095.5 MiB`) from peak VRAM allocated (`200.12 MiB` FP32 / `296.12 MiB` FP16).

### RV01-003 — `FIXED` (approved scope extension: TRT 11 FP16, bound ORT naming, GPU dist version fallbacks, host-independent tests)

- **(a) TensorRT 11 FP16 support ([leafbot/export/trt_build.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/export/trt_build.py)):**
  - Guarded `getattr(builder, "platform_has_fast_fp16", True)`.
  - TensorRT 11.5 removed both `Builder.platform_has_fast_fp16` **and** weak-typing `BuilderFlag.FP16` (enforcing strong typing). When `hasattr(trt.BuilderFlag, "FP16")` is `False` and `fp16=True`, `build_fp16_engine` converts the ONNX graph to strongly-typed FP16 with FP32 I/O preserved via `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)` into a temp file and builds with `NetworkDefinitionCreationFlag.STRONGLY_TYPED` (`fp16_mode: "strongly_typed_fp16_onnx"`). TensorRT 10 continues to use `BuilderFlag.FP16` (`fp16_mode: "builder_flag_fp16"`).
  - Unit test: `test_trt_build_fp16_supports_trt10_and_trt11_builders` in [tests/unit/test_p7_detectors_and_chain.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/tests/unit/test_p7_detectors_and_chain.py).
- **(b) Bound ORT session provider naming ([leafbot/detectors/onnx_det.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/detectors/onnx_det.py)):**
  - `OnnxDetector.load` now sets `self._providers` and `self.name` from `self._session.get_providers()` (actually bound providers), not the requested list, so silent CPU fallbacks are reported honestly as `onnxruntime-cpu`.
  - Unit test: `test_onnx_detector_names_from_bound_session_provider`.
- **(c) GPU distribution version fallbacks ([leafbot/runtime/backends.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/runtime/backends.py), [leafbot/export/trt_build.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/export/trt_build.py), [leafbot/eval/run_record.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/eval/run_record.py)):**
  - `ort_version()` falls back `onnxruntime` -> `onnxruntime-gpu` -> `onnxruntime.__version__`.
  - `tensorrt_status()` falls back `tensorrt` -> `tensorrt-cu12` -> `tensorrt-cu13` -> bindings -> `tensorrt.__version__`.
  - `engine_version_info()` uses `tensorrt_status()[1]`; `collect_library_versions()` uses `ort_version()` when `"onnxruntime"` metadata is missing.
  - Unit test: `test_version_fallbacks_for_gpu_distributions`.
  - Verified live in WSL (`leafbot export info`):
    ```json
    {
      "platform": "Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.35",
      "python": "3.11.0rc1",
      "onnxruntime": "1.26.0",
      "onnxruntime_providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
      "tensorrt": "11.5.0.63",
      "cuda_runtime": "12.8",
      "nvidia_driver": "610.60",
      "gpu_name": "NVIDIA GeForce RTX 3050 Ti Laptop GPU"
    }
    ```
- **(d) Host-independent CPU/GPU assertions ([leafbot/testing/smoke.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/testing/smoke.py), [leafbot/runtime/realtime_bench.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/runtime/realtime_bench.py), [tests/unit/test_p7_detectors_and_chain.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/tests/unit/test_p7_detectors_and_chain.py), [tests/unit/test_p7_runtime.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/tests/unit/test_p7_runtime.py)):**
  - Pinned `"providers": ["CPUExecutionProvider"]` in CPU-specific tests (`smoke.py` when `level == "cpu"`, `test_onnx_detector_runs_on_cpu_with_contract_and_determinism`, `test_realtime_benchmark_paced_reports_consistent_numbers`), added CUDA-conditional tests (`test_onnx_detector_auto_selects_cuda_when_bound_else_cpu`, `smoke.py` `level == "colab"`), updated `test_onnx_detector_explicit_unavailable_provider_fails` to use `["NonExistentExecutionProvider"]`, mocked `sys.modules["tensorrt"] = None` in `test_tensorrt_build_is_blocked_here_with_a_clear_reason`, and added `pipeline.detector.warmup(1)` before paced capture in `benchmark_realtime`.

---

## S0 rerun on `wsl_v2` (val ONLY; test split locked)

Run folder: `/home/nhatnam/leafbot-run/artifacts/runs/train/yolo26n_1b96e018f069` (`model_id: yolo26n_n_640_1b96e018f069`), val eval folder: `/home/nhatnam/leafbot-run/artifacts/runs/eval/val_yolo26n_1b96e018f069`, atomic mirror: `/home/nhatnam/leafbot-run/ckpt_mirror/yolo26n_1b96e018f069`.

| Metric | `wsl_v1` (`yolo26n_5b73a3739f12`) | `wsl_v2` (`yolo26n_1b96e018f069`) | Delta |
|---|---:|---:|---:|
| Train YOLO images / labels | 3,503 (16 overwritten) | **3,519** (0 collisions) | +16 |
| Val images / active GT boxes | 503 / 1,337 | 503 / 1,288 | -49 GT |
| Ultralytics best `mAP50` (val) | 0.83309 (ep 15) | **0.84765** (ep 14; ep 15: 0.84382) | +0.01456 |
| Ultralytics best `mAP50-95` (val) | 0.61309 (ep 15) | **0.61972** (ep 14; ep 15: 0.61778) | +0.00663 |
| P3 COCO `map_50` (val) | 0.803439 | **0.809162** | +0.005723 |
| P3 COCO `map_50_95` (val) | 0.589632 | **0.593887** | +0.004255 |
| `recall_small` (`<1024 px²`) | 0.255556 | **0.390909** | +0.135353 |
| `recall_medium` (`1024..9216 px²`) | 0.425166 | **0.465285** | +0.040119 |
| `recall_large` (`>9216 px²`) | 0.722089 | **0.730074** | +0.007985 |
| `precision_at_op` / `recall_at_op` (`0.55`) | 0.852284 / 0.655946 | **0.867432** / 0.645186 | +0.0151 / -0.0108 |
| Val calibration ECE (before -> after) | 0.041716 -> 0.038742 | 0.041579 -> **0.035528** | -0.003214 |
| Train time (`results.csv` / trainer wall) | 1746.06 s / 1879.84 s | 2126.57 s / 2278.61 s (`2.4951 min/ep`) | — |

**Why the numbers differ:**
1. Fixing RV01-001 eliminated the 16 PlantDoc `TRAIN`/`TEST` filename overwrites, so all 3,519 training images are paired with their true ground-truth boxes (no mismatched image sizes/labels during training or validation).
2. Because training filenames now include the parent folder and relative-path hash (`plantdoc__TRAIN_<hash>__...`), deterministic `seed=42` group splitting partitioned the 5,028-image pool into a fresh leakage-free 3519/503/1006 split (`1,288` active val GT boxes vs `1,337` in `wsl_v1`).

---

## `wsl_v2` ONNX + TensorRT 11.5 FP16 export, parity, and 200-frame benchmarks

- **`leafbot export onnx` (`model_s0_v2.onnx`, opset 17, 20 synthetic images):**
  `raw_max_abs_diff = 0.000763` (`pass`), `max_box_diff_px = 0.000122` (`pass`), `onnx_sha256 = 96762a0b5e5ad17399bf63c8ee6ed586697d95ca63b2d1810bd87fe3a4d49173`.
- **`leafbot export trt --fp16` (`model_s0_v2_fp16.engine`, TensorRT `11.5.0.63`, `fp16_mode: "strongly_typed_fp16_onnx"`):**
  `engine_sha256 = 1877ec886cf2346790b5f17f1ffa98fd3ec081819a15e4667e3ba8ff4185b76d`, `versions.onnxruntime = "1.26.0"`, `versions.tensorrt = "11.5.0.63"`.
- **20 real `wsl_v2` `val` images box agreement (top-20 anchors):**
  ```json
  {
    "val_images_checked": 20,
    "ort_cuda_active_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "pytorch_vs_ort_cuda_top20_box_max_diff_px": 0.101791,
    "pytorch_vs_trt_fp16_top20_box_max_diff_px": 0.714111
  }
  ```
- **200-frame 640×480 `leafbot eval bench` (`--frames 200 --warmup 50`):**
  - **TensorRT 11.5 FP16** (`/home/nhatnam/leafbot-run/artifacts/runs/eval/bench_trt_fp16_v2_200`):
    `Bench done (tensorrt): FPS=61.84, p50=15.60 ms, p95=22.60 ms, gpu_present=True, dropped=0`
    (`mean_ms=16.171`, `detector p50=10.2984 ms`, `detector p95=16.9476 ms`, `peak_vram_mb=4.85`, `gpu_temp_c=70.0`).
  - **ONNX Runtime CUDA (`1.26.0`)** (`/home/nhatnam/leafbot-run/artifacts/runs/eval/bench_onnx_cuda_v2_200`):
    `Bench done (onnxruntime-cuda): FPS=45.64, p50=20.44 ms, p95=33.41 ms, gpu_present=True, dropped=0`
    (`mean_ms=21.9095`, `detector p50=15.7472 ms`, `detector p95=26.3107 ms`, `gpu_temp_c=73.0`; measured immediately post-training while GPU was warm at 73 °C).

---

## Verification checks

### Windows (`D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-wslgpu`)
- `python -m ruff check .` -> `All checks passed!`
- `python -m ruff format --check .` -> `206 files already formatted`
- `python -m pytest -p no:cacheprovider tests -W ignore` -> `411 passed, 2 deselected in 494.11s (0:08:14)`
- `python -m leafbot.cli smoke --level cpu` -> `Smoke test (cpu) passed: 27/27 checks.`

### WSL Linux (`source ~/leafbot-run/env.sh && python -m pytest -p no:cacheprovider tests -W ignore`)
- Result: **`23 failed, 388 passed, 2 deselected in 306.11s (0:05:06)`**
- Zero failures in `test_p7_detectors_and_chain.py`, `test_p7_runtime.py`, `test_local_driver.py`, or `p7_onnx_cpu_pipeline` inside `smoke.py`.
- Exact list of all 23 failures (exclusively the Windows `.git` worktree file in `leafbot/freeze/freeze.py:72` + missing `node` binary):
  1. `tests/e2e/test_smoke.py::test_smoke_cpu_passes` (`FreezeRefused` at step 21 `freeze_synthetic_create`: Windows `.git` worktree file)
  2. `tests/unit/test_cli.py::test_cli_smoke_cpu` (`FreezeRefused` at step 21 `freeze_synthetic_create`: Windows `.git` worktree file)
  3. `tests/unit/test_train_smoke_levels.py::test_colab_smoke_creates_and_cleans_temp_folder_under_artifact_root` (`FreezeRefused` at step 21 `freeze_synthetic_create`: Windows `.git` worktree file)
  4–22. All 19 tests in `tests/unit/test_freeze_final.py` (`FreezeRefused`: Windows `.git` worktree file pointing to `D:/...`):
     - `test_freeze_records_every_required_field_and_verifies`
     - `test_verify_detects_edited_content_via_freeze_hash`
     - `test_verify_detects_config_hash_mismatch_even_with_recomputed_freeze_hash`
     - `test_verify_detects_changed_split_file`
     - `test_verify_detects_changed_weights_and_calibrator`
     - `test_freeze_never_overwrites_an_existing_file`
     - `test_freeze_refuses_missing_split_file`
     - `test_final_refuses_unverified_freeze`
     - `test_final_refuses_synthetic_freeze_in_real_mode`
     - `test_dry_run_refuses_real_freeze`
     - `test_real_run_requires_approval_file_naming_the_freeze`
     - `test_check_gates_never_creates_approval_or_lock`
     - `test_dry_run_writes_labelled_report_without_verdicts_or_lock`
     - `test_real_run_once_then_second_run_refused_by_lock`
     - `test_lock_is_taken_before_test_split_is_opened`
     - `test_report_is_generated_from_run_folder_only`
     - `test_real_report_marks_targets_pass_or_miss`
     - `test_cli_freeze_verify_exit_codes`
     - `test_cli_freeze_dry_run_then_eval_final_refusals`
  23. `tests/web/test_pages_and_static.py::test_all_javascript_files_have_valid_syntax` (`Node.js expected on PATH`)
