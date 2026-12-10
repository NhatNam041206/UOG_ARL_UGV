# Local GPU Training and Inference in WSL2 (Ubuntu 22.04)

This guide covers running the full `leafbot-vision` data, training, evaluation, and ONNX/TensorRT
export pipeline locally on a Windows laptop GPU via **WSL2 (Ubuntu 22.04)** without Google Colab or
Google Drive.

> **Filesystem rule:** Keep the Python virtual environment, extracted datasets, and run artifacts on
> the WSL **ext4** filesystem (default `~/leafbot-run`), never under Windows cross-OS mount paths
> (9P mounts are slow for thousands of small image/label files). Read-only dataset zips may stay on
> a mounted Windows drive; the repository worktree is installed editable in place.
>
> **Test-split rule:** Never open, train on, or tune with `splits/test.txt` or `coco_test.json` before
> Phase P9 freeze. All local runs evaluate on `val` only.

---

## 1. Prerequisites (verified hardware/software)

Checked on Ubuntu 22.04.5 LTS (WSL2 kernel `6.18.58.1-microsoft-standard-WSL2`):

- NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4096 MiB` VRAM, Windows host driver `610.60`, WSL CUDA UMD `13.3`)
- `python3.11` + `python3.11-venv` (no `sudo` required by `scripts/wsl_setup.sh`)
- `libgl1` and `libglib2.0-0` (for OpenCV)
- ~9.7 GiB WSL RAM, 8 CPUs, ext4 disk with ample free space

---

## 2. Environment Setup (`scripts/wsl_setup.sh`)

Run from WSL (or from Windows PowerShell via `wsl -d Ubuntu-22.04 -- bash -lc '...'`):

```bash
bash <repo>/scripts/wsl_setup.sh
```

What the script does (idempotent and re-runnable, zero `sudo`):

1. Creates (or reuses) a Python 3.11 venv on ext4 at `~/leafbot-run/.venv` and `ARTIFACT_ROOT=~/leafbot-run/artifacts`.
2. Installs CUDA PyTorch wheels (`torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`) from
   `https://download.pytorch.org/whl/cu128`.
   - **Why `cu128`:** Current PyTorch 2.9 Linux pip install docs (`pytorch.org/get-started/locally`)
     recommend `cu128` as the CUDA 12.8 wheel index. Driver `610.60` (CUDA UMD `13.3`) supports CUDA
     12.8 on Ampere (`sm_86`, RTX 3050 Ti), and `2.9.1+cu128` / `0.24.1+cu128` match the exact versions
     pinned in `constraints.txt`.
3. Installs `leafbot` editable with `[train,web,dev]` constrained by `scripts/constraints_linux.txt`.
4. Replaces CPU `onnxruntime` with `onnxruntime-gpu==1.26.0` (the latest PyPI CUDA 12 + cuDNN 9 wheel;
   `1.27.0+` PyPI wheels require CUDA 13 shared libraries and `nvidia-cudnn-cu13`, which conflict with
   PyTorch `cu128`'s `nvidia-cudnn-cu12`).
5. Writes `~/leafbot-run/env.sh` which activates the venv, sets `ARTIFACT_ROOT`, and appends the venv's
   `nvidia/*/lib` directories to `LD_LIBRARY_PATH` so `CUDAExecutionProvider` loads CUDA 12 / cuDNN 9
   without a system CUDA toolkit.
6. Runs `scripts/check_env.py --artifact-root "$ARTIFACT_ROOT"`.

### Deviations from `constraints.txt` (`scripts/constraints_linux.txt`)

- Dropped Windows-only pin: `colorama==0.4.6`.
- Replaced CPU PyPI `torch==2.9.1` / `torchvision==0.24.1` with `torch==2.9.1+cu128` / `torchvision==0.24.1+cu128`.
- Added `onnxruntime-gpu==1.26.0` (CUDA 12 + cuDNN 9) instead of CPU `onnxruntime==1.28.0`.
- Linux-only transitive runtime packages installed automatically: `nvidia-*-cu12`, `triton==3.5.1`, and `uvloop==0.23.0` (from `uvicorn[standard]`).

### Activating the WSL environment

```bash
source ~/leafbot-run/env.sh
python scripts/check_env.py --artifact-root "$ARTIFACT_ROOT"
```

---

## 3. Running Data Prep and Training Locally (`leafbot train local`)

`leafbot train local` (also invocable as `python scripts/run_local.py`) is the Drive-free local
equivalent of `notebooks/leafbot_colab_train_eda.ipynb`. It calls the same package functions:

1. `locate_dataset` -> `convert_to_canonical` -> `eda_for_dataset` -> `summarize_eda` (when `--zips-dir` is passed).
   On Linux ext4, PlantDoc filenames with `?`, `&`, and case-differing pairs extract natively without
   `_name_map.json`.
2. `prepare_training_data` (pHash near-duplicate grouping, group splits, `assert_no_split_leakage`;
   writes `coco_test.json` for the record and never opens it).
3. Resumable training queue (`run_queue`) with background heartbeat, per-epoch atomic checkpoint sync,
   val-only P3 COCO evaluation, val-only temperature calibration, ONNX export, and model registry update.
4. Optional atomic mirror of checkpoints and run metadata (`--checkpoint-sync-dir`).

### Example: full S0 run on WSL GPU

```bash
source ~/leafbot-run/env.sh

leafbot train local \
  --sweep configs/sweeps/s0_first_run.yaml \
  --artifact-root ~/leafbot-run/artifacts \
  --local-data-root ~/leafbot-run/data_local \
  --zips-dir <datasets-dir> \
  --dataset-version wsl_v1 \
  --batch 16 \
  --workers 2 \
  --device 0 \
  --checkpoint-sync-dir ~/leafbot-run/ckpt_mirror
```

Re-running the exact same command (or adding `--skip-data-prep` once `wsl_v1` is prepared) resumes
interrupted runs from `checkpoints/last.pt` and skips completed (`done`) runs with zero duplicate work.

### Memory and VRAM settings on a 4 GB GPU / 9 GB WSL host

- **Batch size at `imgsz=640` (YOLO26n):** `batch=16` fits comfortably in 4 GB VRAM
  (`peak_vram_allocated=2390.3 MiB`, `peak_vram_reserved=2568.0 MiB`, `nvidia-smi` peak `3683 MiB`).
  For larger backbones (`yolo26s`, `yolo26m`), lower to `--batch 8` or `--batch 4`.
- **Dataloader workers:** Keep `--workers 2` (max `4`) inside WSL to stay well within the 9 GB RAM
  budget; lower to `--workers 0` if host RAM pressure occurs.

---

## 4. ONNX Export and GPU Latency Benchmark

Export the trained checkpoint and verify raw + 20-image box parity:

```bash
source ~/leafbot-run/env.sh
RUN=~/leafbot-run/artifacts/runs/train/<run_id>

leafbot export onnx \
  --weights "$RUN/checkpoints/best.pt" \
  --out "$RUN/export/model_s0.onnx" \
  --imgsz 640 \
  --opset 17 \
  --box-check 20 \
  --run-dir ~/leafbot-run/artifacts/runs/eval/export_s0_onnx
```

Benchmark 200 timed 640×480 frames (+ 50 warm-up) with `CUDAExecutionProvider`:

```bash
leafbot eval bench \
  --config ~/leafbot-run/onnx_cuda_640.yaml \
  --frames 200 \
  --warmup 50 \
  --dataset-version wsl_v1 \
  --out ~/leafbot-run/artifacts/runs/eval/bench_onnx_cuda_200
```

See [TRAINING.md](TRAINING.md) for the shared queue/registry specification and [COLAB.md](COLAB.md)
for the Google Colab notebook flow.

---

## 5. Fast CPU OpenVINO INT8 Staging (`configs/pipeline/v2_l1_cpu_fast.yaml`)

`configs/pipeline/v2_l1_cpu_fast.yaml` points at the git-ignored local directory
`models/yolo26n_512_ov_int8/` (`model.xml`, `model.bin`, and `calibrator.json`). Export and stage
the OpenVINO NNCF INT8 artifacts into the repository worktree before running `leafbot run`:

### WSL2 (Ubuntu 22.04)

```bash
source ~/leafbot-run/env.sh
cd <repo-path>

# 1. Stage the exported OpenVINO INT8 IR + val-fitted calibrator (git-ignored)
mkdir -p models/yolo26n_512_ov_int8
cp ~/leafbot-run/artifacts/runs/bench_i1/exports/yolo26n_512/ov_int8/model.xml \
   ~/leafbot-run/artifacts/runs/bench_i1/exports/yolo26n_512/ov_int8/model.bin \
   ~/leafbot-run/artifacts/runs/bench_i1/eval/yolo26n_512_ov_int8/calibrator.json \
   models/yolo26n_512_ov_int8/

# 2. Smoke-run the fast CPU config on the 6 bundled sample images
leafbot run -c configs/pipeline/v2_l1_cpu_fast.yaml -s folder:samples -o runs/l1_samples --mode sync
```

### Windows-native (PowerShell)

When running from Windows (e.g. inside an isolated `.venv-win` with `openvino`), copy the exact same
three files from the WSL ext4 UNC path into `models\yolo26n_512_ov_int8\`:

```powershell
Set-Location <repo-path>
New-Item -ItemType Directory -Force models\yolo26n_512_ov_int8 | Out-Null
Copy-Item \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\leafbot-run\artifacts\runs\bench_i1\exports\yolo26n_512\ov_int8\model.xml models\yolo26n_512_ov_int8\
Copy-Item \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\leafbot-run\artifacts\runs\bench_i1\exports\yolo26n_512\ov_int8\model.bin models\yolo26n_512_ov_int8\
Copy-Item \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\leafbot-run\artifacts\runs\bench_i1\eval\yolo26n_512_ov_int8\calibrator.json models\yolo26n_512_ov_int8\

.\.venv-win\Scripts\python.exe -m leafbot.cli run -c configs\pipeline\v2_l1_cpu_fast.yaml -s folder:samples -o runs\l1_samples --mode sync
```
