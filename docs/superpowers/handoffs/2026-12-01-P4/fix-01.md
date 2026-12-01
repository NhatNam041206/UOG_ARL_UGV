# Fix Round 01: P4 (2026-12-01)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4` (branch `phase/P4`, base `17e6002`).
Addresses `review-01.md` (fix round 1 of 3; only RV01-001). No commit, push, tag, or merge; `CLAUDE.md` and `pyproject.toml` untouched.

---

## Issue Responses

### RV01-001 (MINOR) — **FIXED**
- **What changed:**
  - `leafbot/testing/smoke.py`:
    - Added a single parameter table `SMOKE_LEVEL_PARAMS` (`SmokeLevelParams` + `get_smoke_level_params()`):
      - `cpu`: `imgsz=160`, `epochs=2`, `interrupt_after_epoch=1`, `device="cpu"`, `use_artifact_root_temp=False`, `hard_kill_subprocess=False`.
      - `colab`: `imgsz=320`, `epochs=3`, `interrupt_after_epoch=1`, `device="0"`, `use_artifact_root_temp=True`, `hard_kill_subprocess=True`.
    - For `colab`, creates a temporary directory (`leafbot_smoke_colab_*`) directly under `get_artifact_root()` via `contextlib.ExitStack` + `tempfile.TemporaryDirectory(..., dir=str(artifact_base))`, guaranteeing **only** that temporary directory is deleted on exit and nothing else under `ARTIFACT_ROOT` is touched.
    - Added `run_subprocess_kill_and_resume()` which runs `python -m leafbot.cli train run ...` in a separate `subprocess.Popen` (logging to a temp file to avoid pipe deadlocks), polls `status.json` + `last.pt` until `epoch >= interrupt_after_epoch`, hard-kills the child with `proc.kill()`, and resumes training via `train(..., resume="auto")`.
    - Added optional `params_override` and `skip_colab_check` keyword arguments on `run_smoke()` so unit tests and reviewers can exercise the `colab` path or separate-process hard-kill step cleanly on CPU.
  - `tests/unit/test_train_smoke_levels.py`:
    - `test_smoke_level_parameter_table`: verifies both `cpu` and `colab` parameter entries.
    - `test_colab_smoke_creates_and_cleans_temp_folder_under_artifact_root`: verifies `run_smoke(level="colab", skip_colab_check=True)` uses `imgsz=320`, `epochs=3`, `device="0"`, `interrupt_after_epoch=1`, creates its temp folder under `ARTIFACT_ROOT`, removes only that folder on exit, and preserves sibling files (with training/eval/ONNX mocked).
    - `test_subprocess_hard_kill_and_resume_on_cpu`: runs `run_subprocess_kill_and_resume()` for real on CPU (`yolo26n.yaml`, `imgsz=160`, `epochs=3`, `interrupt_after_epoch=1`) and verifies `killed=True`, `1 <= killed_at_epoch < 3`, `resumed=True`, `completed_epoch=3`, and unique `results.csv` epochs `[1, 2, 3]`.
- **Pending Colab verification:** Executing `leafbot smoke --level colab` live on a Google Colab GPU runtime with Google Drive mounted remains **PENDING / BLOCKED** locally (no Colab runtime or CUDA GPU on this machine; verified below that `smoke --level colab` refuses cleanly here).

---

## Verification Output

### 1. Lint & Format (`ruff check` and `ruff format --check`)

Command:
```powershell
cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; ruff check --no-cache .; ruff format --check --no-cache .
```

Output:
```text
All checks passed!
135 files already formatted
```

### 2. New Unit & Subprocess Hard-Kill Tests (`tests/unit/test_train_smoke_levels.py`)

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m pytest tests/unit/test_train_smoke_levels.py -v
```

Output:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 3 items

tests\unit\test_train_smoke_levels.py ...                                [100%]

============================= 3 passed in 36.53s ==============================
```

### 3. Full Test Suite (`python -m pytest tests -v`)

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
collected 109 items

tests\contract\test_detector_contract.py ........                        [  7%]
tests\e2e\test_smoke.py ..                                               [  9%]
tests\unit\test_check_env.py ..                                          [ 11%]
tests\unit\test_classical_exg.py .......                                 [ 17%]
tests\unit\test_cli.py ...........                                       [ 27%]
tests\unit\test_coco_eval.py ..                                          [ 29%]
tests\unit\test_config.py .................                              [ 44%]
tests\unit\test_data_convert.py .....                                    [ 49%]
tests\unit\test_data_download.py ......                                  [ 55%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 58%]
tests\unit\test_data_splits.py ...                                       [ 61%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 65%]
tests\unit\test_eval_harness.py ......                                   [ 70%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 72%]
tests\unit\test_registry.py ..                                           [ 74%]
tests\unit\test_sources_and_recorder.py ......                           [ 79%]
tests\unit\test_storage.py .....                                         [ 84%]
tests\unit\test_train_kill_resume_real.py .                              [ 85%]
tests\unit\test_train_queue_and_registry.py .......                      [ 91%]
tests\unit\test_train_smoke_levels.py ...                                [ 94%]
tests\unit\test_train_state_and_sync.py ......                           [ 100%]

================= 109 passed, 9 warnings in 139.55s (0:02:19) =================
```

### 4. CLI Smoke Checks (`--level cpu` and `--level colab`)

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m leafbot.cli smoke --level cpu
```

Output (summary lines verbatim):
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=666384
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
[PASS] train_and_resume_cpu: run_id=yolo26n_5d0a307f1979, imgsz=160, resumed_from=1, final_epoch=2, csv_epochs=2
[PASS] eval_trained_yolo: backend=yolo_ultralytics, mAP@0.5=0.0000
[PASS] export_onnx_and_register: opset=17, max_diff=1.5e-05, synced_id=yolo26n_n_160_5d0a307f1979
Smoke test (cpu) passed: 11/11 checks.
```

Command:
```powershell
$env:PYTHONPATH = "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4"; cd D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P4; python -m leafbot.cli smoke --level colab
```

Output (exit code 1):
```text
Smoke test FAILED (colab): Colab smoke level requires a Google Colab GPU runtime with Drive mounted (is_colab=False, cuda_available=False).
```
