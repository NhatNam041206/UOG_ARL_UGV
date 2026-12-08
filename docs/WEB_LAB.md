# Leafbot Vision — Web Lab Guide (Windows, CPU-only)

Goal: open the local **Web Lab** (`http://127.0.0.1:8765/lab`) in your browser to toggle modules, tune parameters live, manage tuning profiles, compare Profile A vs Profile B side by side, and record or replay local video clips. Everything runs offline on `127.0.0.1` — no cloud services, no training, and no webcam is opened until you click **Start** or **Record**.

---

## 1. Prerequisites (Windows, Python 3.11)

Use the same Python 3.11 64-bit virtual environment from `docs/WEBCAM_TEST_WINDOWS.md` (do **not** install into global Python):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]" -c constraints.txt
.\.venv\Scripts\python.exe -m pip install openvino==2026.5.0 onnxruntime matplotlib pycocotools -c constraints.txt
```

---

## 2. Start the Web Lab Server

Open PowerShell in the repository folder and run:

```powershell
# Optional: point to a folder containing local OpenVINO/ONNX models (default: .\models)
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:LEAFBOT_MODELS_DIR = "models"
# REQUIRED: local folder for Lab data (clips, profiles); created if missing. Do not point it at Drive.
$env:ARTIFACT_ROOT = "artifacts"

.\.venv\Scripts\python.exe -m leafbot.cli web --host 127.0.0.1 --port 8765
```

Then open **http://127.0.0.1:8765/lab** in Chrome or Edge. Press **Ctrl+C** in PowerShell to stop the server (which also releases any open camera).

---

## 3. What Each Panel Does

| Panel | Purpose & Controls |
| --- | --- |
| **Live Bar** | Choose a source (`camera:0` or `clip:<id>`), detector model, replay pacing (`real time` or true unpaced `as fast as possible`), `Loop clip`, **Show** box display filter (`passed`, `passed+uncertain` [default], `all`, `rejected`, `raw`), and **Labels** toggle (score, status, reject reason). Use **Start**, **Apply changes** (swaps safe parameters at a frame boundary without dropping the stream; restarts only when source/preprocess/ROI changes), **Pause / Resume**, **Step +1** (exact single-frame replay step), and **Stop**. Changing **Show** or **Labels** re-renders immediately without restarting (including the stored JPEG while paused) and filters the detections table below. |
| **Decision Thresholds (Live)** | Real-time sliders + numeric inputs for `detector.conf`, `postprocess.nms_iou`, `confidence.accept_threshold`, and guard thresholds (`tau_accept`, `tau_reject`, `min_hits`, `ema_alpha`), each displaying its current value alongside schema default and loaded profile value. Adjusting any control re-labels the cached frame in memory immediately with zero model reload and zero stream restart, updating the live status counts, **`N would pass at threshold T`** readout, and mini calibrated-score histogram with threshold line. Includes **Reset to profile values** and **Save into profile** (optimistic SHA-256 version check). Invalid values return HTTP 422 without interrupting the stream. |
| **Overlay Feed & Metrics Strip** | Live MJPEG video stream plus FPS, Accepted / Uncertain / Rejected / Dropped counts, per-stage latency (`ms`), and rejection reasons. Distinct box colours: green (accepted), orange (uncertain), grey (guard-rejected), red (other rejected). Choosing `raw` (or ticking **Show raw detector boxes beside guarded overlay**) switches to the side-by-side raw-vs-guarded view. |
| **A/B Compare (Profile A vs B)** | Run Profile A then Profile B **sequentially** (1 model resident at a time) on the same uploaded image or stored clip, with optional per-side model overrides and explicit box display filter / labels options. Shows side-by-side overlays/videos and matching metrics strips. |
| **Modules** | Dynamically generated from the server Pydantic schemas (`/api/lab/capabilities`). Toggle `LeafnessGuard` and `Tracker`, choose the **Preprocess Preset** (`none`, `light`, `full`, `auto`, or `custom` steps), tune detector/postprocess/confidence/guard weights and thresholds. Unbuilt v2 stages (classifier, segmenter, disease, pipeline level) appear greyed with the reason. Invalid values are rejected with HTTP 422 without stopping the live stream. |
| **Models** | Lists eligible synced models from `/api/models` plus local model folders under `models/` (`LEAFBOT_MODELS_DIR`), showing format, input size, disk size, measured FPS/mAP (when present), and licence. Click **Use** to switch models (reloads only the detector and falls back on error). |
| **Profiles** | Create, search, load, update (optimistic SHA-256 version check), duplicate, rename, set startup default, diff two profiles, import/export YAML, and delete to `profiles/.trash/` with **Undo**. Built-in `configs/pipeline/*.yaml` profiles are read-only and show a clear `model file missing` badge when referenced weights are not on disk. |
| **Clips & Storage** | Record from webcam (optional max seconds) or upload video into local git-ignored `clips/`, view thumbnails/FPS/duration/size, trim by frame range, replay as live source, run a profile on a clip (`results.jsonl` + `overlay.mp4`), mark false-positive frames as `"no leaf here"` (`negatives/webcam/` + `manifest.csv`), delete to trash with **Undo**, and monitor/set the disk quota bar (`LEAFBOT_LAB_QUOTA_GB`, default 10 GB). |

---

## 4. Privacy & Safety Notes

- **Localhost only:** binds to `127.0.0.1` by default; state-changing `/api/lab/*` requests enforce same-origin checks.
- **Local data never committed:** `profiles/`, `clips/`, and `negatives/` are git-ignored and stay strictly on your machine.
- **Camera privacy:** the webcam is opened only when you click **Start** (with `camera:*`) or **Record**, and released immediately on **Stop** or server exit.
