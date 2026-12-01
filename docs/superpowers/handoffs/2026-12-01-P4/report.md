# Handoff: 2026-12-01-P4

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4` (branch `phase/P4`, base commit `17e6002`).
Environment: Windows 11, Python 3.11.0, CPU-only (`torch 2.9.1+cpu`, `ultralytics 8.4.162`, `onnx 1.22.0`, `onnxruntime 1.28.0`, `pycocotools 2.0.11`, `ruff 0.15.5`, `pytest 9.0.2`). No GPU, Google Colab, Google Drive, real datasets, `rfdetr`, or `mmdet` packages are available in this local environment.

---

## Done

- **P4.1 Artifact store (`leafbot/storage.py`, `tests/unit/test_storage.py`):** Implemented `get_artifact_root()`, `is_colab()`, `sha256_file()`, `sha256_bytes()`, atomic write/copy helpers (`atomic_write_bytes`, `atomic_write_text`, `atomic_write_json`, `atomic_copy` using temp file + `fsync` + `os.replace` with cleanup on mid-write interruption), and `ArtifactStore` path helpers (`data_exports_dir`, `train_run_dir`, `train_checkpoints_dir`, `eval_run_dir`, `queue_path`, `registry_path`, `reports_dir`, `verify_sha256sums`).
- **P4.2 Run identity and status (`leafbot/train/run_state.py`, `tests/unit/test_train_state_and_sync.py`):** Implemented `TrainRunConfig(StrictConfig)` (with open `family: str` so custom trainer plugins register cleanly), deterministic `compute_run_id()` (excluding machine-local paths), `RunState`, `RunStateStore` (enforcing `pending/running/interrupted/done/failed` transitions and treating `running` runs with heartbeats older than 30 min as `interrupted`), and `HeartbeatThread` (2-min default daemon thread).
- **P4.3 Checkpoint sync (`leafbot/train/checkpoint_sync.py`, `tests/unit/test_train_state_and_sync.py`):** Implemented `CheckpointSyncer` to atomically copy `last.pt`, `best.pt`, `results.csv`, `status.json`, and periodic `epoch_<NNN>.pt` snapshots (keeping last `keep_snapshots=3`), `deduplicate_results_csv()`, and `find_resumable_checkpoint()` which validates `last.pt` via `torch.load` and falls back to the newest valid `epoch_<NNN>.pt` snapshot with a warning log if `last.pt` is corrupted.
- **P4.4 Unified train with auto-resume (`leafbot/train/train.py`, `leafbot/train/ultralytics_train.py`, `leafbot/train/rfdetr_train.py`, `leafbot/train/mmdet_train.py`, `leafbot/export/onnx_export.py`):**
  - Implemented pluggable `TRAINERS` registry (`@register_trainer`) and unified `train(run_cfg, store=..., resume="auto", stop_after_epoch=...)` writing `run.json` + `status.json` + heartbeat.
  - Implemented Ultralytics wrapper (`pick_batch_size`, `resolve_device`, `FLIP_AUGMENTATION`, `_patch_checkpoint_for_resume`, `on_model_save` Drive sync hook so unstripped `last.pt` is synced before `final_eval()`, and `YOLO(last.pt).train(resume=True)`).
  - Implemented lazy-import `rfdetr_train.py` and `mmdet_train.py` wrappers with kwargs/CLI builders (`resume=` / `--resume`) and clear install instructions when optional packages are missing.
  - Implemented minimal `leafbot/export/onnx_export.py` (`export_ultralytics_to_onnx` opset 17 + `verify_onnx_numerical_parity` comparing PyTorch vs ONNX Runtime CPU outputs).
- **P4.5 Kill-and-resume test (`tests/unit/test_train_kill_resume_real.py`):** Executed for real on CPU with synthetic data (`yolo26n.yaml`, `imgsz=160`, `epochs=2`, `workers=0`): stops cleanly after epoch 1, resumes at epoch 2 with unique rows `[1, 2]` in `results.csv`, loads `best.pt` in `UltralyticsDetector`, exports ONNX opset 17 passing numerical parity, and verifies corrupted `last.pt` logs a warning and falls back to `epoch_001.pt`.
- **P4.6 Training queue (`leafbot/train/queue.py`, `leafbot/train/cli.py`, `leafbot/cli.py`, `tests/unit/test_train_queue_and_registry.py`):** Implemented `expand_sweep()` (`base_config` + `base` + `runs` + `vary`), `run_queue()` (writes `queue/<name>.json`, skips `done`, resumes `interrupted`/stale, respects `--retry-failed` and `--max-hours`, optionally runs P3 val eval, ONNX export, and registration), and `get_queue_status()`. Mounted `train` (`run`, `queue`, `status`) and `models` (`list`, `sync`) subcommands in `leafbot/cli.py`.
- **P4.7 Detector backends (`leafbot/detectors/ultralytics_det.py`, `leafbot/detectors/rfdetr_det.py`, `leafbot/detectors/mmdet_det.py`, `leafbot/core/registry.py`, `tests/contract/test_detector_contract.py`):** Implemented full `UltralyticsDetector` (boxes + optional masks, params, FLOPs, SHA-256 weights hash, AGPL-3.0) and lazy-import `RfDetrDetector` and `MmDetDetector` (Apache-2.0); registered `rfdetr_det` and `mmdet_det` inside `_BUILTIN_PLUGIN_MODULES` in `leafbot/core/registry.py`.
- **P4.8 Model registry (`leafbot/train/registry.py`, `leafbot/train/cli.py`, `tests/unit/test_train_queue_and_registry.py`):** Implemented `ModelEntry`, `ModelRegistry` (`registry/models.yaml`), and `sync_models()` (atomic copy + SHA-256 verification of only registry + selected weights/ONNX/calibrators), plus `leafbot models list` and `leafbot models sync --from ... --to ...`.
- **P4.9 Train + compare notebook (`notebooks/leafbot_train_compare.ipynb`, `leafbot/train/notebook_helpers.py`):** Built valid nbformat v4.5 Colab notebook covering all 10 subsections (0 Settings, 1 Setup, 1b Smoke test, 2 Data, 3 Queue status, 4 Train, 5 Evaluate, 6 Compare, 7 Register & export, 8 Quick preview). Validated via JSON/nbformat parsing and AST inspection confirming zero training loops/functions/classes inside notebook cells (package calls only). Colab execution is pending.
- **P4.10 S1–S2 sweeps (`configs/train/base.yaml`, `configs/sweeps/s1_models_tier1.yaml`, `configs/sweeps/s1_models_tier2.yaml`, `configs/sweeps/s2_imgsz.yaml`):** Created base recipe and Tier 1 (6 runs), Tier 2 (6 runs), and S2 input-size (3 models × 3 sizes = 9 runs) sweep YAMLs and verified expansion via tests and `train status`. Actual training execution is **BLOCKED** (requires Colab Pro GPU and real datasets).
- **P4.11 Docs (`docs/TRAINING.md`, `docs/ADDING_A_METHOD.md`):** Written and verified: `test_p411_custom_dummy_backend_registered_and_trained_through_queue` follows `docs/ADDING_A_METHOD.md` to register a new backend and train it through `run_queue`.
- **Smoke test extension (`leafbot/testing/smoke.py`, `tests/e2e/test_smoke.py`):** Extended `leafbot smoke --level cpu` from 8 to 11 steps: adds tiny CPU YOLO26n train (epoch 1) → stop → resume to epoch 2, P3 COCO val eval of trained `best.pt`, ONNX opset 17 export with parity check, and `ModelRegistry` register + `sync_models` verification.

---

## Checks

### 1. Lint and Format (`ruff check` and `ruff format --check`)

Command:
```powershell
cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; ruff check --no-cache .; ruff format --check --no-cache .
```

Output:
```text
All checks passed!
134 files already formatted
```

### 2. Full Test Suite (`python -m pytest tests -v`)

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m pytest tests -v
```

Output:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 106 items

tests\contract\test_detector_contract.py ........                        [  7%]
tests\e2e\test_smoke.py ..                                               [  9%]
tests\unit\test_check_env.py ..                                          [ 11%]
tests\unit\test_classical_exg.py .......                                 [ 17%]
tests\unit\test_cli.py ...........                                       [ 28%]
tests\unit\test_coco_eval.py ..                                          [ 30%]
tests\unit\test_config.py .................                              [ 46%]
tests\unit\test_data_convert.py .....                                    [ 50%]
tests\unit\test_data_download.py ......                                  [ 56%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 60%]
tests\unit\test_data_splits.py ...                                       [ 63%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 66%]
tests\unit\test_eval_harness.py ......                                   [ 72%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 74%]
tests\unit\test_registry.py ..                                           [ 76%]
tests\unit\test_sources_and_recorder.py ......                           [ 82%]
tests\unit\test_storage.py .....                                         [ 86%]
tests\unit\test_train_kill_resume_real.py .                              [ 87%]
tests\unit\test_train_queue_and_registry.py .......                      [ 94%]
tests\unit\test_train_state_and_sync.py ......                           [100%]

================= 106 passed, 9 warnings in 118.70s (0:01:58) =================
```

### 3. P4.5 Real CPU Kill-and-Resume + Corrupted `last.pt` Fallback + ONNX Parity

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m pytest tests/unit/test_train_kill_resume_real.py -v --log-cli-level=INFO
```

Output:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 1 item

tests/unit/test_train_kill_resume_real.py::test_real_cpu_kill_and_resume_and_corrupted_last_fallback 
-------------------------------- live log call --------------------------------
INFO     leafbot.train.ultralytics_train:ultralytics_train.py:200 Resuming run 'yolo26n_358a42479393' from last.pt (after epoch 1 -> target 2).
WARNING  leafbot.train.checkpoint_sync:checkpoint_sync.py:174 Corrupted checkpoint detected at C:\Users\DELL\AppData\Local\Temp\pytest-of-DELL\pytest-121\test_real_cpu_kill_and_resume_0\drive_artifacts\runs\train\yolo26n_63e824b0ca0b\checkpoints\last.pt for run 'yolo26n_63e824b0ca0b'; scanning epoch snapshots.
WARNING  leafbot.train.checkpoint_sync:checkpoint_sync.py:182 Falling back to snapshot epoch_001.pt (epoch 1) for run 'yolo26n_63e824b0ca0b'.
PASSED                                                                   [100%]

======================= 1 passed, 2 warnings in 39.06s ========================
```

### 4. End-to-End Smoke Test (`python -m leafbot.cli smoke --level cpu`)

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m leafbot.cli smoke --level cpu
```

Output (training progress truncated; final summary verbatim):
```text
Resuming training C:\Users\DELL\AppData\Local\Temp\leafbot_train_yolo26n_5d0a307f1979_bzm7h6e4\project\yolo26n_5d0a307f1979\weights\last.pt from epoch 2 to 2 total epochs
...
ONNX: starting export with onnx 1.22.0 opset 17...
ONNX: export success  1.6s, saved as 'C:\Users\DELL\AppData\Local\Temp\leafbot_smoke_zw0ckml1\drive_artifacts\runs\train\yolo26n_5d0a307f1979\checkpoints\best.onnx' (9.1 MB)
...
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=667266
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
[PASS] train_and_resume_cpu: run_id=yolo26n_5d0a307f1979, resumed_from=1, final_epoch=2, csv_epochs=2
[PASS] eval_trained_yolo: backend=yolo_ultralytics, mAP@0.5=0.0000
[PASS] export_onnx_and_register: opset=17, max_diff=1.5e-05, synced_id=yolo26n_n_160_5d0a307f1979
Smoke test (cpu) passed: 11/11 checks.
```

### 5. CLI Verification (`train --help`, `models --help`, `train status`)

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m leafbot.cli train --help; python -m leafbot.cli models --help; python -m leafbot.cli train status --sweep configs/sweeps/s1_models_tier1.yaml --dataset-version combined_v1 --artifact-root $env:TEMP\leafbot_doc_check
```

Output:
```text
RUN_ID                       STATUS       EPOCH      BEST_MAP50   ETA_H   
yolo26n_409e5961a40a         pending      0/50       -            -       
yolo26s_52b14863f198         pending      0/50       -            -       
yolo11n_564c76f5e1b2         pending      0/50       -            -       
yolov8n_a457e3628d16         pending      0/50       -            -       
rfdetr-n_bcf85f1ea127        pending      0/50       -            -       
yolo26n-seg_928d5d5960c3     pending      0/50       -            -       
```

### 6. Git Hygiene & Ownership Check

Command:
```powershell
git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4 status -s
git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4 ls-files '*.jpg' '*.png' '*.mp4' '*.pt' '*.onnx'
```

Output:
```text
 M leafbot/cli.py
 M leafbot/core/registry.py
 M leafbot/detectors/mmdet_det.py
 M leafbot/detectors/rfdetr_det.py
 M leafbot/detectors/ultralytics_det.py
 M leafbot/export/onnx_export.py
 M leafbot/storage.py
 M leafbot/testing/smoke.py
 M leafbot/train/checkpoint_sync.py
 M leafbot/train/mmdet_train.py
 M leafbot/train/queue.py
 M leafbot/train/registry.py
 M leafbot/train/rfdetr_train.py
 M leafbot/train/run_state.py
 M leafbot/train/train.py
 M leafbot/train/ultralytics_train.py
 M tests/contract/test_detector_contract.py
 M tests/e2e/test_smoke.py
?? configs/sweeps/s1_models_tier1.yaml
?? configs/sweeps/s1_models_tier2.yaml
?? configs/sweeps/s2_imgsz.yaml
?? configs/train/base.yaml
?? docs/ADDING_A_METHOD.md
?? docs/TRAINING.md
?? leafbot/train/cli.py
?? leafbot/train/notebook_helpers.py
?? notebooks/leafbot_train_compare.ipynb
?? tests/unit/test_storage.py
?? tests/unit/test_train_kill_resume_real.py
?? tests/unit/test_train_queue_and_registry.py
?? tests/unit/test_train_state_and_sync.py
```
(Tracked media/weight query returned empty output.)

---

## Results

- No real dataset training runs or real leaderboard rows were produced in this local CPU-only environment.
- All training, resume, evaluation, ONNX export, and model registry sync checks ran on deterministic synthetic data (`leafbot/testing/synth.py`) inside temporary directories and passed end to end (ONNX opset 17 max absolute diff vs PyTorch: `1.5e-05` on synthetic 160×160 frames during `leafbot smoke --level cpu`).

---

## Deviations from plan

- **BLOCKED — P4.4 full Colab GPU runs (`YOLO26n` and `RF-DETR-N` on Colab):** Google Colab, Google Drive, GPU hardware, and real datasets are not available here. Ultralytics `yolo26n.yaml` was verified on CPU synthetic data (`imgsz=160`, 2 epochs with stop/resume); `rfdetr` and `mmdet` are optional packages not installed locally, so their trainers and detectors are implemented with lazy imports and clear `ImportError` messages, and tested for config validation, `info()` contract keys, argument/command construction, and missing-package errors.
- **BLOCKED / PENDING — P4.9 live Colab execution of `notebooks/leafbot_train_compare.ipynb`:** Validated structurally (valid JSON / nbformat 4.5, all 10 sections from plan 2.1 present, AST check confirms zero training loops/functions/classes in cells — only settings and package/CLI calls). End-to-end execution on a fresh Colab runtime and post-disconnect rerun remain pending until Colab access is available.
- **BLOCKED — P4.10 S1–S2 sweeps execution:** Sweep YAMLs (`configs/train/base.yaml`, `configs/sweeps/s1_models_tier1.yaml`, `configs/sweeps/s1_models_tier2.yaml`, `configs/sweeps/s2_imgsz.yaml`) are authored and verified to expand cleanly (`6`, `6`, and `9` runs respectively), but actual GPU training sweeps cannot run locally and await Colab Pro execution.
- **Technical detail noted during P4.3/P4.4 implementation:** Ultralytics 8.4.162 calls `on_fit_epoch_end` an extra time inside `final_eval()` (with `epoch += 1` after stripping optimizer state from `last.pt`). Hooking `on_model_save` instead ensures Drive receives the unstripped `last.pt` strictly once per completed training epoch and preserves clean resume after an early stop.

---

## Requests to Claude

1. After reviewing and merging `phase/P4`, please update the `Current phase:` line in `CLAUDE.md` (we left `CLAUDE.md` untouched per file ownership rules).
2. Confirm whether `tests/e2e/test_smoke.py` step-count update (`8 -> 11` matching the P4 extension of `leafbot/testing/smoke.py`) looks good.

---

## Open issues / questions for the boss

1. When Colab Pro and the exported real dataset (`combined_v1`) are ready on Google Drive, run `notebooks/leafbot_train_compare.ipynb` starting with `leafbot smoke --level colab`, then `s1_models_tier1`, `s1_models_tier2`, and `s2_imgsz` (after updating `s2_imgsz.yaml` with the actual S1 top-3 winners).
2. Confirm whether `rfdetr` should be added to an optional extra in `pyproject.toml` (e.g., `[train]`) once Colab install versions are pinned.
