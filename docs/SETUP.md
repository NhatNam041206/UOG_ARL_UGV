# Leafbot Vision Setup Guide

This guide covers setting up the environments for `leafbot-vision`:

1. **WSL2 Linux GPU (local training & inference):** runs dataset preparation, GPU training (`leafbot train local`), evaluation, ONNX export, and the web app on a local NVIDIA GPU without Google Drive — see [LOCAL_WSL.md](LOCAL_WSL.md) (`scripts/wsl_setup.sh`, `scripts/constraints_linux.txt`).
2. **Google Colab (cloud training):** runs dataset preparation, model training, sweeps, and validation evaluation via the upload bundle (`[train,web]`) — see [COLAB.md](COLAB.md). *(Note: real Google Colab hardware execution has not yet been verified; offline headless tests pass.)*
3. **Laptop / Windows (inference, tests & web app):** runs CPU/CUDA inference, latency benchmarks, and the offline FastAPI web application (`[web]` or `[train,web,dev]`; see [WEB_APP.md](WEB_APP.md) and [DEMO.md](DEMO.md)).

All datasets, weights, runs, and recordings live under `ARTIFACT_ROOT` (for example `~/leafbot-run/artifacts` on WSL2 ext4, `/content/drive/MyDrive/leafbot` on Colab, or a local synced folder on the laptop). Never store images, videos, or model weights inside this repository.

---

## 1. Prerequisites

| Requirement | Colab (Training) | Laptop (Inference & Web) |
|---|---|---|
| Python | 3.11 | 3.11 |
| GPU | Colab Pro L4 or A100 (T4 fallback) | NVIDIA RTX 3050 Ti Laptop GPU (4 GB VRAM) |
| CUDA / Driver | Managed by Colab runtime | NVIDIA driver supporting CUDA 12.x (e.g. cu121 / cu124) |
| Storage (`ARTIFACT_ROOT`) | Mounted Google Drive: `/content/drive/MyDrive/leafbot` | Google Drive for desktop synced folder (e.g. `G:\My Drive\leafbot`) |

---

## 2. Environment A: Google Colab (Training)

Run the following steps inside a Colab notebook (with GPU runtime selected):

1. **Mount Google Drive and set `ARTIFACT_ROOT`:**
   ```python
   from google.colab import drive
   import os

   drive.mount("/content/drive")
   os.environ["ARTIFACT_ROOT"] = "/content/drive/MyDrive/leafbot"
   ```
   Ensure the folder `MyDrive/leafbot/` exists on Google Drive before starting.

2. **Clone the repository and install `[train]`:**
   ```bash
   git clone <repo-url> /content/leafbot-vision
   cd /content/leafbot-vision
   pip install -e ".[train]"
   ```
   Optional extras (install only if running those detector families):
   - OpenMMLab (`RTMDet`): `pip install -e ".[mmdet]"`

3. **Store secrets safely:**
   Put any dataset or Hub tokens in **Colab Secrets** (never hard-code tokens in notebooks or committed files).

4. **Verify the environment:**
   ```bash
   python scripts/check_env.py
   ```
   Confirm that `CUDA available: True`, the expected GPU and VRAM are printed, and `ARTIFACT_ROOT` reports `reachable: True`.

---

## 3. Environment B: Laptop / Windows (Inference, Tests & Web App)

The Windows laptop environment runs inference, tests, latency benchmarking, and the offline web app. For local GPU training on the same laptop, use WSL2 Linux ext4 ([LOCAL_WSL.md](LOCAL_WSL.md)).

### 3.1 Create a Python 3.11 virtual environment

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3.2 Install PyTorch (CUDA for RTX 3050 Ti, or CPU fallback)

If you have an NVIDIA GPU with CUDA 12.x drivers, install CUDA-enabled PyTorch before installing `leafbot` (the WSL2 GPU setup in [LOCAL_WSL.md](LOCAL_WSL.md) uses `cu128` for `torch==2.9.1+cu128`):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
For CPU-only development and unit testing:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3.3 Install `leafbot` with extras

- **Web app + local inference (CPU or CUDA PyTorch / ONNX Runtime / OpenVINO):**
  ```bash
  pip install -e ".[web,dev]"
  ```
  *(Includes `openvino>=2024.0` for the bundled OpenVINO INT8 detector; use `pip install -e ".[openvino]"` for OpenVINO without the web UI.)*
- **Web app + TensorRT FP16 acceleration (NVIDIA CUDA laptop):**
  ```bash
  pip install -e ".[web,trt,dev]"
  ```
- **Full local development (includes training tools + web app + tests):**
  ```bash
  pip install -e ".[train,web,dev]"
  ```

### 3.4 Point `ARTIFACT_ROOT` to Google Drive for desktop

Install Google Drive for desktop so `MyDrive/leafbot/` is synced locally, then set `ARTIFACT_ROOT`:

**Windows (PowerShell):**
```powershell
$env:ARTIFACT_ROOT = "G:\My Drive\leafbot"
```

**Linux / macOS:**
```bash
export ARTIFACT_ROOT="$HOME/Google Drive/MyDrive/leafbot"
```

### 3.5 Verify the laptop environment

```bash
python scripts/check_env.py
leafbot --help
ruff check .
pytest
```

---

## 4. Common Installation Errors

| Symptom | Likely Cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` on RTX 3050 Ti | CPU-only `torch` wheel installed (e.g. `2.x+cpu`) | Reinstall PyTorch from the CUDA wheel index (`--index-url https://download.pytorch.org/whl/cu128` for PyTorch 2.9.1) or use WSL2 ([LOCAL_WSL.md](LOCAL_WSL.md)), and verify `nvidia-smi`. |
| `onnxruntime` only lists `CPUExecutionProvider` | CPU `onnxruntime` installed alongside or instead of `onnxruntime-gpu` | Uninstall `onnxruntime`, then install `onnxruntime-gpu` (included in `[trt]`) matching your CUDA/cuDNN version. |
| `tensorrt` fails to install or import on Windows | CUDA / TensorRT runtime libraries not on `PATH` or incompatible wheel | Install NVIDIA CUDA Toolkit + cuDNN matching your driver, or use `[web]` without `[trt]` and fall back to ONNX Runtime CUDA / CPU. |
| `pycocotools` fails to build from source on Windows | Missing C++ build tools for older `pycocotools` versions | Upgrade `pip` (`python -m pip install --upgrade pip`) so prebuilt `pycocotools>=2.0.7` wheels for Python 3.11 are selected. |
| `ARTIFACT_ROOT` reports `reachable: False` | Env var unset, Drive not mounted (Colab), or Drive for desktop not running (laptop) | Mount Drive in Colab (`drive.mount('/content/drive')`) or set `ARTIFACT_ROOT` to an existing, writable local directory. |
| `leafbot` command not found after install | Virtual environment not activated or Python `Scripts/` not on `PATH` | Activate `.venv` or run `python -m leafbot.cli --help`. |
