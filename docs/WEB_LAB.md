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
| **Live Bar** | Choose a source (`camera:0` or `clip:<id>`), detector model (`(from profile)`, synced registry model, or local `models/` folder — selecting a model overrides the config's detector/weights/calibrator on Start and Apply; leaving `(from profile)` keeps the profile's own detector such as `classical_exg`), replay pacing (`real time` or true unpaced `as fast as possible`), `Loop clip`, **Box display** filter (`passed`, `passed+uncertain` [default], `all`, `rejected`, `raw`), **Auto-hold on event** (`off` [default], `first rejected box`, `any uncertain box`, or `0 dets after N frames`), and **Labels** toggle. Below the bar, the **Actual detector** line shows the real running detector type and weights file (also stamped into the overlay HUD and snapshot JSON sidecar) plus a warning badge if the running detector differs from the dropdown. When OpenVINO/local models exist under `models/`, the Lab defaults to fast `preprocess: none` with that model (guard disabled) instead of `default.yaml` (`classical_exg` + `auto_gamma`), while keeping `classical_exg` selectable. |
| **Decision Thresholds (Live)** | Real-time sliders + numeric inputs for `detector.conf`, `postprocess.nms_iou`, `confidence.accept_threshold`, and guard thresholds (`tau_accept`, `tau_reject`, `min_hits`, `ema_alpha`), each displaying its current value alongside schema default and loaded profile value. Adjusting any control re-labels the held or cached frame in memory immediately with zero model reload and zero stream restart, updating the live status counts, **`N would pass at threshold T`** readout, and mini calibrated-score histogram with threshold line. Includes **Reset to profile values** and **Save into profile** (optimistic SHA-256 version check). Invalid values return HTTP 422 without interrupting the stream. |
| **Overlay Feed, Hold Actions & Metrics Strip** | Live MJPEG video stream plus clear **`HELD`** badge when frozen, FPS, Accepted / Uncertain / Rejected / Dropped counts, per-stage latency (`ms`), and rejection reasons. While held, use **Save frame** (PNG/JPG + optional annotated render + JSON sidecar), **Mark as no-leaf (negative)** (exports into `negatives/webcam/snapshots/` + `manifest.csv`), or **Mark as leaf-missed** (tags false negatives in the sidecar only, never mixed into `negatives/`). Distinct box colours: green (accepted), orange (uncertain), grey (guard-rejected), red (other rejected). Choosing `raw` (or ticking **Quick raw detector side-by-side view**) switches to the side-by-side raw-vs-guarded view. |
| **A/B Compare (Profile A vs B)** | Run Profile A then Profile B **sequentially** (1 model resident at a time) on the same uploaded image or stored clip, with optional per-side model overrides and explicit box display filter / labels options. Shows side-by-side overlays/videos and matching metrics strips. |
| **Modules** | Dynamically generated from the server Pydantic schemas (`/api/lab/capabilities`). Toggle `LeafnessGuard` and `Tracker`, choose the **Preprocess Preset** (`none`, `light`, `full`, `auto`, or `custom` steps), tune detector/postprocess/confidence/guard weights and thresholds. Unbuilt v2 stages (classifier, segmenter, disease, pipeline level) appear greyed with the reason. Invalid values are rejected with HTTP 422 without stopping the live stream. |
| **Models** | Lists eligible synced models from `/api/models` plus local model folders under `models/` (`LEAFBOT_MODELS_DIR`), showing format, input size, disk size, measured FPS/mAP (when present), and licence. Click **Use** to switch models (reloads only the detector and falls back on error). Local models under `models/` are also listed and runnable on the classic `/live`, `/image`, `/video`, `/compare`, and `/models` pages. |
| **Profiles** | Create, search, load, update (optimistic SHA-256 version check), duplicate, rename, set startup default, diff two profiles, import/export YAML, and delete to `profiles/.trash/` with **Undo**. Built-in `configs/pipeline/*.yaml` profiles are read-only and show a clear `model file missing` badge when referenced weights are not on disk. |
| **Clips & Storage** | Record from webcam (optional max seconds) or upload video into local git-ignored `clips/`, view thumbnails/FPS/duration/size, trim by frame range, replay as live source, run a profile on a clip (`results.jsonl` + `overlay.mp4`), mark false-positive frames as `"no leaf here"` (`negatives/webcam/` + `manifest.csv`), delete to trash with **Undo**, and monitor/set the disk quota bar (`LEAFBOT_LAB_QUOTA_GB`, default 10 GB). |
| **Snapshots (Held Frames)** | Browse, search, preview (raw vs annotated), rename, download (raw image, annotated image, JSON sidecar), toggle `leaf-missed`, export no-leaf negatives to `negatives/webcam/snapshots/` + `manifest.csv`, and delete to `snapshots/.trash/` with **Undo**. Counts toward the shared Lab storage quota. |

### Hold (`H`) vs Pause / Step

- **Hold (`H`)** works on **all sources** (live webcam, clip replay, and video files). It freezes the displayed frame and its raw detections in memory (pausing inference without restarting the camera) so you can tune display modes and every decision threshold live on that single frame, or save/tag it as a snapshot. Press **Release (`H`)** to resume live updates.
- **Pause / Step +1** applies to **clip/video replay** only and stops reading frames from the file so you can advance exact frame-by-frame steps. Hold and Pause coexist: releasing Hold while a clip is paused keeps the clip paused for single-stepping.

---

## 4. Privacy & Safety Notes

- **Localhost only:** binds to `127.0.0.1` by default; state-changing `/api/lab/*` requests enforce same-origin checks.
- **Local data never committed:** `profiles/`, `clips/`, `snapshots/`, and `negatives/` are git-ignored and stay strictly on your machine.
- **Camera privacy:** the webcam is opened only when you click **Start** (with `camera:*`) or **Record**, and released immediately on **Stop** or server exit.
