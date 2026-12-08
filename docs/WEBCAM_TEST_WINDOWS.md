# Webcam test on a fresh Windows PC (CPU only)

Goal: see on your own webcam whether the detector finds leaves. Branch `wip/i1-fast-webcam` contains the reviewed I1 detector (OpenVINO INT8) plus unreviewed research and design documents. You need Windows 10/11, a webcam and an internet connection. No GPU, no coding tools.

## 1. Install two programs (once)

1. **Python 3.11** from https://www.python.org/downloads/ (pick a 3.11.x installer). On the first screen tick **"Add python.exe to PATH"**, then Install Now. Python 3.12 or newer may not work.
2. **Git for Windows** from https://git-scm.com/download/win (default options). If you prefer not to install Git, download the branch as a ZIP from GitHub (green Code button, then Download ZIP, after choosing the branch `wip/i1-fast-webcam`) and unzip it; then skip step 2.

Open a **new** PowerShell window afterwards and check: `py -3.11 --version` prints `Python 3.11.x`.

## 2. Get the code

```powershell
git clone --branch wip/i1-fast-webcam https://github.com/NhatNam041206/UOG_ARL_UGV.git
cd UOG_ARL_UGV
```

## 3. Create the environment and install (about 2-3 minutes, about 1 GB)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e . -c constraints.txt
.\.venv\Scripts\python.exe -m pip install openvino==2026.5.0 onnxruntime matplotlib pycocotools -c constraints.txt
```

Use `.\.venv\Scripts\python.exe` for every command below, so you never need to activate the environment (this avoids the PowerShell "running scripts is disabled" error). No PyTorch is needed.

## 4. Quick check on the 6 sample images (no webcam)

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/sample_openvino_cpu.yaml -s folder:samples -o out_samples
```

It should end with `Processed 6 frame(s) ... detector=openvino`. Open `out_samples\overlay.mp4` to see boxes on leaves, and `out_samples\results.jsonl` for the numbers.

## 5. Webcam

Standard (no leaf-ness guard):

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_openvino.yaml
```

With the training-free **LeafnessGuard** enabled (reduces non-leaf false positives on indoor scenes; shows guard-rejected boxes in **grey** `[NON_LEAF_GUARD]` and uncertain/flicker boxes in **orange** `[LOW_LEAFNESS]` / `[UNSTABLE_TRACK]`):

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_openvino_guard.yaml
```

A window opens with a live picture. Green boxes are accepted leaves, orange ones are low confidence / uncertain, and grey ones are rejected by the leaf-ness guard. The top-left text shows FPS and the number of leaves. The first frames can be slow while the camera starts (up to about 30 seconds). Stop with **Ctrl+C** in the PowerShell window.

Tips: hold a real leaf or a photo of leaves in front of the camera; boxes around faces or walls mean the detector is not sure (this model only knows "leaf", not which plant).

## 6. If something goes wrong

| Problem | What to do |
|---|---|
| `ModuleNotFoundError: No module named 'xyz'` | `.\.venv\Scripts\python.exe -m pip install xyz -c constraints.txt`, then run again, and send me the name |
| Black or no window, or "cannot open camera" | In `configs/pipeline/webcam_openvino.yaml` (or `webcam_openvino_guard.yaml`) change `device: 0` to `1` or `2`. Check Windows Settings, Privacy and security, Camera, and allow desktop apps. Close Teams/Zoom/browser tabs that use the camera |
| Very low FPS | Close other programs. In the config set `num_threads: 4`. Or try the FP32 model: set `weights: models/yolo26n_512_ov_fp32/model.xml` and `precision: fp32` |
| OpenVINO fails on your CPU | Use the older detector: `.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_onnx.yaml` (slower, about 20 FPS) |

## 7. What to send back

A screenshot of the window (it shows FPS and leaf count), your CPU name (Settings, System, About), and any error text exactly as printed.

## Notes

- Licence: the model weights are AGPL-3.0 (derived from Ultralytics YOLO). Data are CC BY 4.0 public datasets.
- Speed figures in `models/README.md` were measured on a different laptop and for the detector alone; your numbers will differ.
- The I1 detector passed review (2026-12-08). Nothing here is a final result: validation split only, single seed, test split locked.
