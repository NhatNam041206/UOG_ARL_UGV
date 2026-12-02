# Leafbot Vision Web Application Guide

The Leafbot Vision web app is an offline **FastAPI** backend serving plain HTML, CSS, and JavaScript (no Node build step, no external CDNs). It uses the exact same `Pipeline` class as the CLI and loads models strictly from the synced model registry (`$ARTIFACT_ROOT/registry/models.yaml`). The web app never runs training.

---

## 1. Prerequisites & Start Command

Sync trained models from Drive (or your artifact store) to the laptop first:

```bash
leafbot models sync --from /path/to/drive/leafbot --to ./laptop_artifacts
leafbot models list --artifact-root ./laptop_artifacts
```

Start the web app locally:

```bash
leafbot web --host 127.0.0.1 --port 8000 --artifact-root ./laptop_artifacts
```

To access from another device on the same LAN (e.g. tablet or field laptop):

```bash
leafbot web --host 0.0.0.0 --port 8000 --artifact-root ./laptop_artifacts
```

Open `http://localhost:8000` in a browser (redirects to `/live`).

---

## 2. Pages

| Page | URL | Description |
|---|---|---|
| **Live** | `/live` | Live MJPEG overlay stream (`camera:0`, `video:<path>`, or `replay:<session>`), model selector, pipeline toggles (preprocess, ROI, TTA, tracker), live FPS and per-stage latency table via WebSocket `/ws/live`, current leaves table (ID, confidence, status, reject reason, side when T2 exists), and Start/Stop recording to `$ARTIFACT_ROOT/recordings/`. File sources (`video:` / `replay:`) are paced at native FPS inside `leafbot/web/services/pacing.py`. |
| **Image** | `/image` | Upload one or more images (≤ 20 MB each), select model & pipeline toggles, inspect overlay PNG and leaf table, and download full JSON results. |
| **Video** | `/video` | Upload a video (≤ 500 MB) to the sequential background job queue, watch the progress bar, play the rendered overlay MP4, download per-frame JSONL, and review summary stats (leaves/frame, mean confidence, reject rate, FPS). |
| **Compare** | `/compare` | Upload an image and run two models or pipeline configs side by side (executed sequentially so only one model is resident on the GPU at a time) with overlays and latency/count stats. |
| **Leaderboard** | `/leaderboard` | Sortable table of validated runs under `runs/eval/` (parsed via `leafbot/eval/compare.py`), stage filter (`S1`–`S6`), and per-run inspector showing PR curve, reliability diagram, and failure gallery overlays. |
| **Models** | `/models` | Lists eligible synced models (`status == "done"` with validation metrics): family, size, imgsz, license, SHA-256, val mAP@0.5, GPU/train time, inline SVG training curves from `results.csv`, Sync button, and **Set Default** for Live. |

---

## 3. API Reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/models` | List eligible synced models (`status=done` with val metrics), default model ID, and training curves. |
| `POST` | `/api/models/sync` | Sync `registry/models.yaml` and chosen weights from `source_root` into the app's `ARTIFACT_ROOT`. |
| `POST` | `/api/models/{model_id}/default` | Set the default model preselected on the Live page. |
| `GET` | `/api/configs` | List available pipeline YAML configs, registered plugins (`sources`, `preprocessors`, `rois`, `detectors`, `trackers`), upload limits, `default_model_id`, `active_model_id`, `cpu_only`, and `ort_providers`. |
| `POST` | `/api/infer/image` | Multipart (`file` / `files`, `model_id`, optional JSON `overrides`) → contract JSON + overlay PNG URL (limit: 20 MB/image; outputs saved under `runs/web/<date>/`). |
| `POST` | `/api/compare` | Multipart (`file`, `model_a`, `model_b`, optional `overrides_a`, `overrides_b`) → side-by-side inference results. |
| `POST` | `/api/jobs/video` | Multipart (`file`, `model_id`, optional `overrides`) → `{"job_id", "status"}` (limit: 500 MB). |
| `GET` | `/api/jobs` | List recent video jobs. |
| `GET` | `/api/jobs/{job_id}` | Poll job status, progress (`0.0`–`1.0`), and final summary. |
| `GET` | `/api/jobs/{job_id}/video` | Download or stream the rendered overlay MP4. |
| `GET` | `/api/jobs/{job_id}/results.jsonl` | Download per-frame JSON Lines output matching schema v1. |
| `POST` | `/api/live/start` | Start live stream: `{"source": "camera:0" \| "video:<path>" \| "replay:<session>", "model_id": "...", "overrides": {...}}`. |
| `POST` | `/api/live/stop` | Stop the active live stream and release camera/GPU memory. |
| `GET` | `/api/live/status` | Inspect active live session state, FPS, dropped frames, and recording status. |
| `GET` | `/api/live/stream.mjpg` | Multipart MJPEG overlay stream (`?max_frames=N` optional). |
| `WS` | `/ws/live` | WebSocket pushing per-frame contract JSON (`schema=1`, `leaves`, `timings_ms`, `live_fps`, `dropped_frames`). |
| `POST` | `/api/live/record` | `{"enabled": true \| false, "session_id": "..."}` to start/stop recording raw frames to `$ARTIFACT_ROOT/recordings/`. |
| `GET` | `/api/leaderboard` | Validated evaluation leaderboard rows (`?stage=S1` optional). |
| `GET` | `/api/runs/{run_id}` | Run details (`metrics.json`, `run.json`, plots, failure gallery index, `results.csv` curves). |
| `GET` | `/api/runs/{run_id}/asset/{path}` | Serve plot PNGs and failure gallery images safely from inside the run directory. |
| `GET` | `/api/web-assets/{asset_path}` | Serve rendered image inference overlay PNGs safely from inside `runs/web/`. |

---

## 4. Runtime & Resource Rules

- **Registry-only models:** Models without `status == "done"` and validation metrics are excluded from `/api/models` and rejected by inference endpoints.
- **Weight resolution order:** Laptop-local TensorRT `.engine` (when TensorRT backend is installed and CPU-only mode is off) → ONNX (`export/model.onnx` via `onnx` detector plugin) → `best.pt`, plus any registered calibrator. Set `LEAFBOT_WEB_CPU_ONLY=1` and `LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider` (with `CUDA_VISIBLE_DEVICES=""`) to run strictly on CPU while GPU training is active (see [DEMO.md](DEMO.md)).
- **Camera hardware note:** `camera:0` has not yet been verified on physical camera hardware; `video:<path>` and `replay:<session>` are verified.
- **Single resident model (4 GB VRAM):** Only one `Pipeline` model is resident in memory at a time. Switching models, running Compare, starting a Video job, or starting Live explicitly closes the previous `Pipeline`, runs `gc.collect()`, and calls `torch.cuda.empty_cache()` when CUDA is present.
- **One model slot:** Image inference, a Video job, and a Live session each claim the single model slot. While one holds it, the other endpoints return HTTP `409` and name the holder (for example `live:1a2b3c4d`). Stop the Live session, or wait for the video job to finish, then retry.
- **Worker threads:** Image inference executes in a dedicated single-worker `ThreadPoolExecutor`; video jobs execute sequentially on a background worker thread; live capture/inference runs in its own worker thread.
- **Upload limits:** Images ≤ 20 MB, videos ≤ 500 MB (exceeding returns HTTP `413`).

---

## 5. Troubleshooting

- **Camera busy / cannot open `camera:0`:**
  - Verify no other app (browser tab, OBS, another `leafbot` process) holds `/dev/video0` or Windows webcam device `0`.
  - Click **Stop** on the Live page (or `POST /api/live/stop`) before switching cameras or restarting.
  - Test with a recorded clip first (`video:/path/to/clip.mp4`) to confirm the pipeline and model work independently of hardware.
- **VRAM full / CUDA out of memory (4 GB laptop GPU):**
  - Stop any active Live stream before submitting a Video job or running Compare.
  - Prefer smaller models (`n` / `s` sizes, TensorRT FP16 engine, or `imgsz=416/512`) and disable TTA (`tta: false`) and tiling (`roi: full`).
- **Slow FPS on Live page:**
  - Check the per-stage latency table on `/live` to identify the bottleneck (e.g., expensive preprocessing like Retinex/NL-means, tiling ROI, or CPU fallback).
  - Switch `preprocess` to `none` or `clahe_lab`, set `roi` to `full`, and turn off `TTA`.
  - On Windows/laptop, confirm the laptop is plugged in and set to High Performance power mode.
- **No models shown in dropdown:**
  - Confirm `registry/models.yaml` exists under `--artifact-root` (or `$ARTIFACT_ROOT`) and contains at least one entry with `status: done` and non-empty `val_metrics`. Use **Models → Sync** or `leafbot models sync`.
