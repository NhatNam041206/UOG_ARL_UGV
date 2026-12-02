# Handoff: 2026-12-02-wslgpu

## Done

- **Task 1 — WSL2 GPU environment setup**:
  - Added [scripts/wsl_setup.sh](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/scripts/wsl_setup.sh) (idempotent, re-runnable, zero `sudo`, Python 3.11 venv on WSL ext4 at `~/leafbot-run/.venv`, `ARTIFACT_ROOT=~/leafbot-run/artifacts`, editable install of `leafbot[train,web,dev]`, CUDA 12.8 PyTorch + torchvision wheels, `onnxruntime-gpu==1.26.0`, `~/leafbot-run/env.sh` helper exporting `LD_LIBRARY_PATH` for pip-bundled NVIDIA CUDA 12 / cuDNN 9 `.so` libs, ends with `scripts/check_env.py`).
  - Added [scripts/constraints_linux.txt](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/scripts/constraints_linux.txt) derived from [constraints.txt](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/constraints.txt) (deviations listed below).
  - Added [docs/LOCAL_WSL.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/docs/LOCAL_WSL.md), updated [docs/TRAINING.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/docs/TRAINING.md), and added a cross-link in [docs/COLAB.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/docs/COLAB.md).
- **Task 2 — Native Linux data pipeline in WSL**:
  - Ran `locate_dataset` -> `convert_to_canonical` -> `eda_for_dataset` -> `summarize_eda` -> `prepare_training_data` (`wsl_v1`, seed 42, group split + leakage check) on WSL ext4 reading `/mnt/d/GW_UNIVERSITY/ARL/UGV/colab_datasets` read-only.
  - Closed the PlantDoc Linux filename open item: 183 files with `?`, 44 files with `&`, and 20 case-differing pairs (10 JPG + 10 XML pairs) extracted natively on ext4 with **no** `_name_map.json` and **exact** count parity with Windows.
- **Task 3 — Drive-free local training driver**:
  - Added [leafbot/train/local_driver.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/train/local_driver.py) (`LocalTrainConfig`, `run_local_pipeline`, `sync_run_checkpoints_atomically`).
  - Added `leafbot train local` CLI subcommand in [leafbot/train/cli.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/train/cli.py) and thin wrapper [scripts/run_local.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/scripts/run_local.py).
  - Added optional `batch`, `workers`, `device`, `heartbeat_interval_s` overrides to `expand_sweep` / `run_queue` in [leafbot/train/queue.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/train/queue.py) (default `None`, preserving Colab behaviour and exact deterministic `run_id`).
  - Fixed `resolve_device("auto")` in [leafbot/train/ultralytics_train.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/leafbot/train/ultralytics_train.py) so `configs/train/base.yaml` (`device: auto`) resolves to `"0"` on CUDA or `"cpu"` instead of passing `"auto"` to Ultralytics.
  - Added fast synthetic unit tests in [tests/unit/test_local_driver.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/tests/unit/test_local_driver.py).
- **Task 4 — GPU proof (a -> b -> c -> d)**:
  - (a) PyTorch CUDA FP32/FP16 4096×4096 matmul verified on RTX 3050 Ti (`4095.5 MiB` total VRAM; peak VRAM allocated `200.12 MiB` FP32 / `296.12 MiB` FP16).
  - (b) YOLO26n 2-epoch batch probe at `imgsz=640`, `workers=2` on `wsl_v1`: `batch=16` fit on first attempt (`peak_vram_allocated=2390.3 MiB`, `peak_vram_reserved=2568.0 MiB`, `nvidia-smi` peak `3683.0 MiB`).
  - (c) Separate-process hard-kill (`kill_process_tree`) after epoch 1 + automatic resume to epoch 2 verified on GPU (`results.csv` epochs `[1, 2]`, zero duplicates).
  - (d) Full `configs/sweeps/s0_first_run.yaml` (YOLO26n, 15 epochs, `imgsz=640`, `batch=16`, `workers=2`, `device=0`) run end to end via `leafbot train local` on `wsl_v1`, evaluated on `val` ONLY (locked `test` split untouched).
- **Task 5 — ONNX export, 20-image parity, latency benchmark, TensorRT attempt**:
  - Exported S0 `best.pt` to opset-17 ONNX (`model_s0.onnx`), verified raw + 20-image synthetic box parity via `leafbot export onnx`, and verified 20 real `val` image PyTorch vs ONNX (`CUDAExecutionProvider` and `CPUExecutionProvider`) box agreement (`< 1 px`).
  - Benchmarked 200 timed 640×480 frames (+ 50 warmup) via `leafbot eval bench` on `CUDAExecutionProvider` (`60.19 FPS`, `p50=15.78 ms`, `p95=22.99 ms`).
  - Installed `tensorrt-cu12==11.5.0.63` in the venv without `sudo`: FP16 build is **not done** due to TensorRT 11 removing `Builder.platform_has_fast_fp16` in `leafbot/export/trt_build.py:109` (out-of-scope file); FP32 build (`--no-fp16`) succeeded and benchmarked at `65.70 FPS`, `p50=14.42 ms`, `p95=22.72 ms`.
- **Task 6 — Verification on Windows and WSL**:
  - All Windows checks (`ruff check`, `ruff format --check`, `pytest`, `leafbot smoke --level cpu`) passed.
  - Full `pytest` executed once in WSL Linux with exact results and failure causes documented below.

---

## Checks

### 1. WSL environment (`scripts/wsl_setup.sh` + `scripts/check_env.py`)

**CUDA index choice:** `https://download.pytorch.org/whl/cu128` (`torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`).
- **Why:** Current PyTorch 2.9 Linux pip install docs (`pytorch.org/get-started/locally`) recommend `cu128` (CUDA 12.8) for PyTorch 2.9+. The WSL2 host driver is `610.60` (WSL `610.47.03`, `CUDA UMD Version: 13.3`) on an RTX 3050 Ti Laptop GPU (`sm_86`), which supports CUDA 12.8 natively, and `2.9.1+cu128` / `0.24.1+cu128` match the exact versions pinned in `constraints.txt`.

**`scripts/constraints_linux.txt` deviations from `constraints.txt`:**
1. Dropped Windows-only pin `colorama==0.4.6`.
2. Replaced `torch==2.9.1` and `torchvision==0.24.1` with `torch==2.9.1+cu128` and `torchvision==0.24.1+cu128`.
3. Added `onnxruntime-gpu==1.26.0` (replacing CPU `onnxruntime==1.28.0` after editable install). `onnxruntime-gpu>=1.27.0` on PyPI switched to CUDA 13 (`libcublasLt.so.13`, `nvidia-cudnn-cu13`), which fails to load against CUDA 12 libraries and conflicts with PyTorch `cu128`'s `nvidia-cudnn-cu12`; `1.26.0` is the newest PyPI CUDA 12 + cuDNN 9 wheel.
4. Linux-only transitive runtime packages installed automatically by pip: `nvidia-*-cu12`, `triton==3.5.1`, and `uvloop==0.23.0` (from `uvicorn[standard]`).

Re-running `bash /mnt/d/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/scripts/wsl_setup.sh` completed with exit code `0` (idempotent) and produced:

```text
=== Leafbot Vision Environment Check ===
Python:         3.11.0rc1 (/home/nhatnam/leafbot-run/.venv/bin/python)
Platform:       Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.35
Environment:    Local / Laptop
PyTorch:        2.9.1+cu128
CUDA available: True (CUDA: 12.8)
GPU [0]:        NVIDIA GeForce RTX 3050 Ti Laptop GPU (VRAM: 4.00 GB / 4095.5 MB)
OpenCV:         4.10.0
ONNX Runtime:   1.26.0 (providers: TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider)
TensorRT:       not installed
ARTIFACT_ROOT:  /home/nhatnam/leafbot-run/artifacts (source: cli, reachable: True, status: ok)
```

### 2. Data in WSL (`locate` -> `convert` -> `eda` -> `EDA_SUMMARY` -> `prepare_training_data`)

Command: `python ~/leafbot-run/_run_data_wsl.py` (calling `leafbot.data.colab` functions with `UPLOAD_DIR=/mnt/d/GW_UNIVERSITY/ARL/UGV/colab_datasets`, `ARTIFACT_ROOT=~/leafbot-run/artifacts`, `LOCAL_DATA=~/leafbot-run/data_local`, `dataset_version="wsl_v1"`, `seed=42`).

```text
=== 1. LOCATE DATASETS ===
[blackgram] extracted: /home/nhatnam/leafbot-run/artifacts/data/raw/blackgram
[bracot] extracted: /home/nhatnam/leafbot-run/artifacts/data/raw/bracot
[plantdoc] extracted: /home/nhatnam/leafbot-run/artifacts/data/raw/plantdoc
[rocole] extracted: /home/nhatnam/leafbot-run/artifacts/data/raw/rocole
[soycotton] missing: /mnt/d/GW_UNIVERSITY/ARL/UGV/colab_datasets/soycotton.zip (skipped; this dataset is not used).
Extracted datasets: ['blackgram', 'bracot', 'plantdoc', 'rocole']

=== 1b. PLANTDOC LINUX FILENAME CHECK ===
_name_map.json exists: False
Total files in raw/plantdoc: 5201
Files with '?': 183 (samples: ['PlantDoc-Object-Detection-Dataset-master/TEST/1421_0.jpeg?itok=FMtmgePj.jpg', 'PlantDoc-Object-Detection-Dataset-master/TEST/1421_0.jpeg?itok=FMtmgePj.xml', 'PlantDoc-Object-Detection-Dataset-master/TEST/IMG_1629.JPG?1507122477.jpg', 'PlantDoc-Object-Detection-Dataset-master/TEST/IMG_1629.JPG?1507122477.xml', 'PlantDoc-Object-Detection-Dataset-master/TEST/grape-leaf-picture-id119212425?k=6&m=119212425&s=612x612&w=0&h=8RZBWGcvXe4tAwhhvYZVFzWyRyiN5iTxKfWBpPT1FcU=.jpg'])
Files with '&': 44 (samples: ['PlantDoc-Object-Detection-Dataset-master/TEST/grape-leaf-picture-id119212425?k=6&m=119212425&s=612x612&w=0&h=8RZBWGcvXe4tAwhhvYZVFzWyRyiN5iTxKfWBpPT1FcU=.jpg', 'PlantDoc-Object-Detection-Dataset-master/TEST/grape-leaf-picture-id119212425?k=6&m=119212425&s=612x612&w=0&h=8RZBWGcvXe4tAwhhvYZVFzWyRyiN5iTxKfWBpPT1FcU=.xml', 'PlantDoc-Object-Detection-Dataset-master/TEST/show_picture.asp?id=aaaaaaaaaaogcqq&w2=420&h2=378&clip=center,420,378&meta=0.jpg', 'PlantDoc-Object-Detection-Dataset-master/TEST/show_picture.asp?id=aaaaaaaaaaogcqq&w2=420&h2=378&clip=center,420,378&meta=0.xml', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/01Apple-scab-2-Venturia-inaequalis.ashx?w=600&h=408&bc=ffffff.jpg'])
Case-differing pairs on ext4: 20 (samples: [['PlantDoc-Object-Detection-Dataset-master/TRAIN/Blueberry-Leaf.jpg', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/blueberry-leaf.jpg'], ['PlantDoc-Object-Detection-Dataset-master/TRAIN/Blueberry-Leaf.xml', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/blueberry-leaf.xml'], ['PlantDoc-Object-Detection-Dataset-master/TRAIN/Blueberry-leaves.jpg', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/blueberry-leaves.jpg'], ['PlantDoc-Object-Detection-Dataset-master/TRAIN/Blueberry-leaves.xml', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/blueberry-leaves.xml'], ['PlantDoc-Object-Detection-Dataset-master/TRAIN/CAR1.jpg', 'PlantDoc-Object-Detection-Dataset-master/TRAIN/car1.jpg']])

=== 2. CONVERT TO CANONICAL ===
[blackgram] status=converted images=587 boxes=4770 raw_objects=4771 dropped=1 label_frames={'stored': 0, 'displayed': 0, 'none': 587, 'ambiguous': 0, 'missing': 0} ambiguous=0 stale_xml=7
[bracot] status=converted images=300 boxes=1662 raw_objects=1662 dropped=0 label_frames={'stored': 0, 'displayed': 0, 'none': 300, 'ambiguous': 0, 'missing': 0} ambiguous=0 stale_xml=0
[plantdoc] status=converted images=2593 boxes=8921 raw_objects=8921 dropped=0 label_frames={'stored': 21, 'displayed': 5, 'none': 2557, 'ambiguous': 8, 'missing': 2} ambiguous=8 stale_xml=0
[rocole] status=converted images=1560 boxes=1560 raw_objects=1560 dropped=0 label_frames={'stored': 1558, 'displayed': 0, 'none': 0, 'ambiguous': 2, 'missing': 0} ambiguous=2 stale_xml=0

=== 3. EDA PER DATASET ===
[blackgram] status=done counts={'images': 587, 'annotated_images': 587, 'empty_images': 0, 'boxes': 4770, 'valid_boxes': 4770, 'ignore_boxes': 0, 'truncated_boxes': 2706, 'mask_boxes': 0, 'orphan_annotations': 0, 'missing_image_files': 0, 'corrupt_image_files': 0, 'size_mismatch_images': 0} notes=[]
[bracot] status=done counts={'images': 300, 'annotated_images': 300, 'empty_images': 0, 'boxes': 1662, 'valid_boxes': 1662, 'ignore_boxes': 0, 'truncated_boxes': 152, 'mask_boxes': 1662, 'orphan_annotations': 0, 'missing_image_files': 0, 'corrupt_image_files': 0, 'size_mismatch_images': 0} notes=[]
[plantdoc] status=done counts={'images': 2593, 'annotated_images': 2582, 'empty_images': 11, 'boxes': 8921, 'valid_boxes': 8921, 'ignore_boxes': 1, 'truncated_boxes': 1872, 'mask_boxes': 0, 'orphan_annotations': 0, 'missing_image_files': 2, ...}
[rocole] status=done counts={'images': 1560, 'boxes': 1560, ...}

=== 4. EDA_SUMMARY ===
| Dataset | Images | Boxes | Boxes/image (median) | Dominant resolution | Short side median @640x480-eq (px) | Area median @640x480-eq (px^2) | Notes |
|---|---|---|---|---|---|---|---|
| blackgram | 587 | 4770 | 8.0 | 1024x1024 | 90.47 | 12730.41 | - |
| bracot | 300 | 1662 | 5.0 | 4032x3024 | 130.63 | 28962.13 | - |
| plantdoc | 2593 | 8921 | 2.0 | 1600x1200 | 111.5 | 18253.33 | - |
| rocole | 1560 | 1560 | 1.0 | 2048x1152 | 243.33 | 165809.58 | - |

- WARNING: Scale mismatch (>2.0x) between 'rocole' (median 243.3 px @ 640x480-eq) and 'blackgram' (median 90.5 px @ 640x480-eq): ratio=2.69x.
- WARNING: Scale mismatch (>2.0x) between 'rocole' (median 243.3 px @ 640x480-eq) and 'plantdoc' (median 111.5 px @ 640x480-eq): ratio=2.18x.

=== 5. PREPARE TRAINING DATA ===
{
  "dataset_version": "wsl_v1",
  "datasets": ["blackgram", "bracot", "plantdoc", "rocole"],
  "missing": ["plantdoc/NCLB.jpg", "plantdoc/powdery-mildew-on-squash-leaves.jpg"],
  "ambiguous_frame": [ ... 8 plantdoc + 2 rocole = 10 images ... ],
  "copy_kinds": {"copied": 3444, "restamped": 1579, "rotated": 5},
  "images": 5028,
  "boxes": 16888,
  "split_images": {"train": 3519, "val": 503, "test": 1006},
  "leakage": "none (assert_no_split_leakage passed)",
  "remote_export": "/home/nhatnam/leafbot-run/artifacts/data/training/wsl_v1",
  "local_data_yaml": "/home/nhatnam/leafbot-run/data_local/wsl_v1/yolo/dataset.yaml",
  "local_coco_val": "/home/nhatnam/leafbot-run/data_local/wsl_v1/coco_val.json",
  "local_images": "/home/nhatnam/leafbot-run/data_local/wsl_v1/images",
  "seed": 42
}
```

**Comparison with Windows counts:** Zero difference across all four datasets (`plantdoc` 2593/8921, `rocole` 1560/1560, `bracot` 300/1662, `blackgram` 587/4770). The Windows `_name_map.json` + `resolve_reference` mapping matched native Linux ext4 extraction 1-for-1; Linux native extraction now confirms all `?`, `&`, and case-differing pairs resolve cleanly without sanitisation and are consumed directly by Ultralytics during training.

### 3. GPU proof 4(a) — CUDA matmul + peak VRAM

```text
Device: NVIDIA GeForce RTX 3050 Ti Laptop GPU | Total VRAM: 4095.5 MiB | torch: 2.9.1+cu128 | cuda: 12.8
FP32 4096x4096 matmul: shape=(4096, 4096) mean=-0.023423 std=63.9759 time=441.32 ms
Peak VRAM allocated: 200.12 MiB | Peak VRAM reserved: 212.00 MiB
FP16 4096x4096 matmul: shape=(4096, 4096) time=1212.40 ms | Peak VRAM allocated: 296.12 MiB
```

### 4. GPU proof 4(b) — YOLO26n 2-epoch batch-size probe at `imgsz=640`, `workers=2`

Tried `[16, 8, 4]` in order; **`batch=16`** fit on the first attempt with comfortable VRAM headroom:

```json
{
  "largest_fitting_batch": 16,
  "attempts": [
    {
      "batch": 16,
      "returncode": 0,
      "peak_nvidia_smi_mib": 3683.0,
      "status": "done",
      "completed_epoch": 2,
      "best_val_map50": 0.76045,
      "train_time_s": 330.14,
      "sec_per_epoch": 165.07,
      "peak_vram_allocated_mib": 2390.3,
      "peak_vram_reserved_mib": 2568.0,
      "run_id": "yolo26n_c54ac621d335"
    }
  ]
}
```

### 5. GPU proof 4(c) — Separate-process hard-kill mid-run and resume

Launched `leafbot train run` in a child subprocess on `wsl_v1` (`epochs=2`, `imgsz=640`, `batch=16`, `workers=2`, `device=0`), hard-killed the entire process tree (`psutil` recursive children + parent `kill()`) after epoch 1 synced, then resumed via `train(..., resume="auto")`:

```json
{
  "killed_info": {
    "run_id": "yolo26n_cf0400ddc68a",
    "killed": true,
    "killed_at_epoch": 1,
    "status_after_kill": "running"
  },
  "resumed_outcome": {
    "run_id": "yolo26n_cf0400ddc68a",
    "resumed": true,
    "resume_source": "last.pt",
    "resumed_from_epoch": 1,
    "completed_epoch": 2,
    "interrupted_early": false,
    "best_val_map50": 0.74169,
    "train_time_s": 217.045,
    "device": "0",
    "batch": 16,
    "status": "done",
    "skipped": false,
    "run_dir": "/home/nhatnam/leafbot-run/proof_4c_artifacts/runs/train/yolo26n_cf0400ddc68a"
  },
  "results_csv_epochs": [1, 2],
  "results_csv_row_count": 2,
  "checkpoints_present": ["best.pt", "epoch_001.pt", "epoch_002.pt", "last.pt"]
}
```
Ultralytics resume log confirmed `1 epochs completed in 0.045 hours` (only epoch 2 executed on resume; zero duplicate rows in `results.csv`).

### 6. GPU proof 4(d) — Real `configs/sweeps/s0_first_run.yaml` (15 epochs, `val` ONLY)

Command:
```bash
leafbot train local \
  --sweep /mnt/d/GW_UNIVERSITY/ARL/UGV/leafbot-vision-wslgpu/configs/sweeps/s0_first_run.yaml \
  --artifact-root ~/leafbot-run/artifacts \
  --local-data-root ~/leafbot-run/data_local \
  --dataset-version wsl_v1 \
  --batch 16 --workers 2 --device 0 --skip-data-prep \
  --checkpoint-sync-dir ~/leafbot-run/ckpt_mirror --json
```

- Start / end (UTC): `08:25:42` -> `08:57:12` (**1890 s / 31m 30s wall clock** end to end including val eval, calibration, ONNX export, registration, leaderboard, and checkpoint mirror).
- Training timing: `1746.06 s` Ultralytics (`116.40 s/epoch` from `results.csv`), `1879.843 s` trainer total (`2.0448 min/epoch` = `122.69 s/epoch` including per-epoch atomic checkpoint sync).
- `status.json`: `status="done"`, `epoch=15/15`, `best_val_map50=0.83309` (Ultralytics val epoch 15: `mAP50=0.83309`, `mAP50-95=0.61309`, `P=0.81414`, `R=0.73062`).
- P3 pycocotools evaluation (`val` ONLY — locked `test` split untouched; `/home/nhatnam/leafbot-run/artifacts/runs/eval/val_yolo26n_5b73a3739f12/metrics.json`):

```json
{
  "num_images": 503,
  "num_gt": 1337,
  "num_predictions": 2924,
  "map_50": 0.803439,
  "map_50_95": 0.589632,
  "recall_small": 0.255556,
  "recall_medium": 0.425166,
  "recall_large": 0.722089,
  "area_ranges_source": "coco_default",
  "area_ranges": {
    "all": [0.0, 10000000000.0],
    "small": [0.0, 1024.0],
    "medium": [1024.0, 9216.0],
    "large": [9216.0, 10000000000.0]
  },
  "operating_threshold": 0.55,
  "iou_threshold": 0.5,
  "tp": 877,
  "fp": 152,
  "fn": 460,
  "precision_at_op": 0.852284,
  "recall_at_op": 0.655946,
  "f1_at_op": 0.741336,
  "backend": "yolo_ultralytics",
  "split": "val",
  "dataset_version": "wsl_v1"
}
```
*(Note: `leafbot/eval/coco_eval.py` reports overall `map_50` and `map_50_95` plus per-size `recall_small` / `recall_medium` / `recall_large`; per-size AP is not computed by `coco_eval.py` -> `not measured`.)*

### 7. Task 5 — ONNX export, 20-image box parity, 200-frame benchmark, and TensorRT

**`leafbot export onnx` (opset 17, 20 synthetic images):**
```json
{
  "onnx_path": "/home/nhatnam/leafbot-run/artifacts/runs/train/yolo26n_5b73a3739f12/export/model_s0.onnx",
  "onnx_sha256": "be53d10b8dbd3f0e19b3e0e948f21ed379faf20e3db901d182282135bbca42d8",
  "opset": 17,
  "imgsz": 640,
  "raw_max_abs_diff": 0.000702,
  "raw_parity_passed": true,
  "box_check_images": 20,
  "max_box_diff_px": 0.000122,
  "box_check_passed": true
}
```

**20 real `val` images PyTorch vs ONNX (`onnxruntime-gpu==1.26.0`, verified active `CUDAExecutionProvider`):**
```json
{
  "ort_version": "1.26.0",
  "val_images_checked": 20,
  "detector_name": "onnxruntime-cuda",
  "active_session_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
  "pytorch_vs_ort_cpu_raw_max_abs_diff": 0.036041,
  "pytorch_vs_ort_cpu_top20_box_max_diff_px": 0.000122,
  "pytorch_vs_ort_cuda_raw_max_abs_diff": 4.598114,
  "pytorch_vs_ort_cuda_top20_box_max_diff_px": 0.091705,
  "box_agreement_passed_lt_1px": true,
  "onnx_cuda_det_counts_conf025_20imgs": [12, 7, 8, 4, 6, 8, 7, 7, 9, 6, 3, 9, 5, 5, 14, 6, 10, 13, 9, 5],
  "onnx_cuda_total_dets_20imgs": 153
}
```
*(Note: the 4.598 raw diff occurs on an unconstrained background anchor with score ≈ 0 due to cuDNN conv accumulation order; top-20 scored anchor boxes agree within `0.0917 px` on CUDA and `0.000122 px` on CPU, and all 20 images yield identical detection counts at `conf >= 0.25`.)*

**Latency benchmark (`leafbot eval bench --frames 200 --warmup 50`, 640×480):**
- **ONNX Runtime `CUDAExecutionProvider` (`onnxruntime-gpu==1.26.0`)**:
  ```text
  Bench done (onnxruntime-cuda): FPS=60.19, p50=15.78 ms, p95=22.99 ms, gpu_present=True, dropped=0
  ```
  (`mean_ms=16.6151`, `detector p50=11.6914 ms`, `detector p95=18.8316 ms`, `preprocess p50=3.4078 ms`, `tracker p50=0.3575 ms`, `cpu_percent=117.59`, `gpu_temp_c=62.0`).
- **TensorRT (`pip install tensorrt-cu12` without `sudo` -> `tensorrt 11.5.0.63`)**:
  - **FP16 (`leafbot export trt --fp16`)**: **not done** — failed at `leafbot/export/trt_build.py:109` with `AttributeError: 'tensorrt_bindings.tensorrt.Builder' object has no attribute 'platform_has_fast_fp16'` (removed in TensorRT 11; `leafbot/export/` is outside allowed edit paths).
  - **FP32 (`leafbot export trt --no-fp16`)**: engine built cleanly (`model_s0_fp32.engine`, sha256 `e5558700...`) and benchmarked:
    ```text
    Bench done (tensorrt): FPS=65.70, p50=14.42 ms, p95=22.72 ms, gpu_present=True, dropped=0
    ```
    (`mean_ms=15.2218`, `detector p50=10.0562 ms`, `detector p95=16.3722 ms`, `peak_vram_mb=4.85`, `gpu_temp_c=60.0`).

### 8. Tests, lint, and smoke checks

**Windows (worktree `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-wslgpu`):**
- `python -m ruff check .` -> `All checks passed!`
- `python -m ruff format --check .` -> `206 files already formatted`
- `python -m pytest -p no:cacheprovider tests -W ignore` -> `405 passed, 2 deselected in 312.35s (0:05:12)`
- `python -m leafbot.cli smoke --level cpu` -> `Smoke test (cpu) passed: 27/27 checks.`

**WSL Linux (`source ~/leafbot-run/env.sh && python -m pytest -p no:cacheprovider tests -W ignore`):**
- Result: **`29 failed, 376 passed, 2 deselected in 196.43s (0:03:16)`**
- All new local-driver tests (`tests/unit/test_local_driver.py`), all POSIX `?` filename extraction tests, all data/EDA/split/orientation tests, all training queue/state/sync/kill-resume tests, and all web API tests **passed**.
- Exact breakdown of the 29 Linux/GPU-environment failures (none caused by phase edits; all in out-of-scope files):
  1. **19 failures in `tests/unit/test_freeze_final.py`**: Windows git worktree `.git` file contains `gitdir: D:/GW_UNIVERSITY/...`, so Linux `git rev-parse HEAD` exits `128` (`FreezeRefused`).
  2. **8 failures assuming a CPU-only machine without CUDA/TensorRT**:
     - `tests/e2e/test_smoke.py::test_smoke_cpu_passes`, `tests/unit/test_cli.py::test_cli_smoke_cpu`, `tests/unit/test_train_smoke_levels.py::test_colab_smoke_...`: hit `leafbot/testing/smoke.py:837` (`assert p7_results[0].backend == "onnxruntime-cpu" # CUDA is not present on this machine`), which fails because WSL has `CUDAExecutionProvider`.
     - `tests/unit/test_p7_detectors_and_chain.py` (5 tests): assert `CPUExecutionProvider`-only selection, assert `CUDAExecutionProvider` raises `BackendUnavailable`, assert TRT falls back to `onnxruntime-cpu`, assert `tensorrt` is not installed (BLOCKED), and assert `importlib.metadata.version("onnxruntime")` is non-null (null when `onnxruntime-gpu` replaces `onnxruntime`).
  3. **1 failure in `tests/unit/test_p7_runtime.py::test_realtime_benchmark_paced_reports_consistent_numbers`**: `RuntimeError: Only 0 timed results; increase frames or the clip` (CUDA session cold-start warmup consumed the short synthetic clip).
  4. **1 failure in `tests/web/test_pages_and_static.py::test_all_javascript_files_have_valid_syntax`**: `Node.js expected on PATH` (`node` not installed in WSL).

---

## Results

All weights, datasets, and run artifacts live outside the repo on WSL ext4 under `/home/nhatnam/leafbot-run/`:
- Prepared dataset (`wsl_v1`): `/home/nhatnam/leafbot-run/artifacts/data/training/wsl_v1` (staged copy at `/home/nhatnam/leafbot-run/data_local/wsl_v1`; `SHA256SUMS` written; `train=3519`, `val=503`, `test=1006` locked).
- EDA summary: `/home/nhatnam/leafbot-run/artifacts/data/eda/EDA_SUMMARY.md`.
- S0 training run (`yolo26n_5b73a3739f12`, `run.json`, `status.json`, `results.csv`, `checkpoints/`, `calibration/calibrator.json`, `export/model.onnx`): `/home/nhatnam/leafbot-run/artifacts/runs/train/yolo26n_5b73a3739f12` (atomic mirror at `/home/nhatnam/leafbot-run/ckpt_mirror/yolo26n_5b73a3739f12`).
- S0 `val`-only COCO evaluation (`metrics.json`, `run.json`, `detections.json`, `pr_curve.png`, `failures/`): `/home/nhatnam/leafbot-run/artifacts/runs/eval/val_yolo26n_5b73a3739f12`.
- Model registry: `/home/nhatnam/leafbot-run/artifacts/registry/models.yaml` (entry `yolo26n_n_640_5b73a3739f12`: `val map_50=0.803439`, `map_50_95=0.589632`, `ece_before=0.041716 -> ece_after=0.038742`, `reject_target_met=true`).
- Leaderboard: `/home/nhatnam/leafbot-run/artifacts/reports/leaderboard.md`.
- ONNX export run record: `/home/nhatnam/leafbot-run/artifacts/runs/eval/export_s0_onnx/run.json`.
- Latency benchmarks (`bench.json` + `run.json`):
  - ONNX CUDA (`1.26.0`): `/home/nhatnam/leafbot-run/artifacts/runs/eval/bench_onnx_cuda_200` (`60.19 FPS`, `p50=15.78 ms`, `p95=22.99 ms`).
  - TensorRT FP32 (`11.5.0.63`): `/home/nhatnam/leafbot-run/artifacts/runs/eval/bench_trt_fp32_200` (`65.70 FPS`, `p50=14.42 ms`, `p95=22.72 ms`).

---

## Deviations from plan

1. **`onnxruntime-gpu==1.26.0` instead of `1.28.0` in `scripts/constraints_linux.txt`**: `onnxruntime-gpu==1.28.0` on PyPI requires CUDA 13 (`libcublasLt.so.13`, `nvidia-cudnn-cu13`), causing a silent fallback to `CPUExecutionProvider` (`20.92 FPS`, `p50=44.77 ms`) against PyTorch `cu128`'s CUDA 12.8 libraries. Pinning `1.26.0` binds directly to the bundled CUDA 12 + cuDNN 9 wheels and reaches `60.19 FPS`.
2. **TensorRT FP16 engine build not done**: `tensorrt-cu12==11.5.0.63` installed cleanly without `sudo`, but `leafbot/export/trt_build.py:109` calls `builder.platform_has_fast_fp16` (removed in TensorRT 11). Ran `--no-fp16` (FP32) to verify the rest of `trt_build.py` and `trt_det.py` (`65.70 FPS`), and left `trt_build.py` untouched per rules.
3. **Bug fix in `leafbot/train/ultralytics_train.py`**: `resolve_device("auto")` previously returned `"auto"` instead of `"0"`/`"cpu"`, which breaks `configs/train/base.yaml` (`device: auto`) when invoked with Ultralytics. Fixed in-scope and covered by unit tests.

---

## Open issues / questions for the boss

1. `soycotton.zip` was not present in `D:\GW_UNIVERSITY\ARL\UGV\colab_datasets`, so `wsl_v1` contains the 4 available public datasets (`blackgram`, `bracot`, `plantdoc`, `rocole`).
2. `EDA_SUMMARY.md` flags >2× scale mismatches between `rocole` (243.3 px @ 640×480-eq) and `blackgram` (90.5 px, 2.69×) / `plantdoc` (111.5 px, 2.18×); S0 trained at native scales without `--scale-to-median-leaf-px` (pending local robot camera captures per `docs/DATA.md` §10).
3. Ready to proceed to full S1 (`configs/sweeps/s1_models_tier1.yaml`, 50 epochs) locally in WSL2 (`~100 min` per YOLO26n run at `batch=16`) once approved.

---

## Requests to Claude

1. **`leafbot/export/trt_build.py:109`**: Guard `platform_has_fast_fp16` for TensorRT 11 compatibility (e.g., `if not getattr(builder, "platform_has_fast_fp16", True):`) so `--fp16` works on TensorRT 11+.
2. **`leafbot/detectors/onnx_det.py:185`**: Determine `self.name` from `self._session.get_providers()[0]` (the actually bound provider) rather than `self._providers[0]` (the requested list), so silent ORT fallbacks from CUDA to CPU are never mislabelled `onnxruntime-cuda`.
3. **`leafbot/runtime/backends.py:71-87`, `leafbot/export/trt_build.py:25-29`, `leafbot/eval/run_record.py:93`**: Fall back to `onnxruntime-gpu` and `tensorrt-cu12` (or module `__version__`) when `importlib.metadata.version("onnxruntime")` / `"tensorrt"` raises `PackageNotFoundError`, so `leafbot export info` and `run.json` report versions accurately in GPU venvs.
4. **`leafbot/testing/smoke.py:837` and `tests/unit/test_p7_detectors_and_chain.py`**: Relax CPU-only assertions (`backend == "onnxruntime-cpu"`, `CUDAExecutionProvider` unavailable, `tensorrt` absent) or pass explicit `providers=["CPUExecutionProvider"]` in CPU-specific tests so the test suite passes on CUDA/TRT hosts too.
5. **`pyproject.toml`**: Consider separating CPU `onnxruntime` from `[train]`/`[web]` or documenting an `[ort-gpu]` extra so installing `onnxruntime-gpu` doesn't require uninstalling CPU `onnxruntime` afterwards.
6. **`leafbot/eval/run_record.py:28-50` & `leafbot/freeze/freeze.py`**: On WSL reading a Windows git worktree (`.git` pointing to `D:/...`), Linux `git rev-parse HEAD` fails; document running `freeze` on Windows or from a native Linux clone.
7. **`CLAUDE.md`**: Update line 17 (training now runs on Colab or WSL2 GPU) and line 22 (current phase).
8. **Optional `sudo` commands (not run):**
   - For real Mosquitto MQTT verification in WSL: `sudo apt-get update && sudo apt-get install -y mosquitto mosquitto-clients`
   - For JS syntax check test in WSL: `sudo apt-get update && sudo apt-get install -y nodejs`
