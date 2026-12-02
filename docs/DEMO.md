# Leafbot Vision Web Demo Guide

This guide covers running the offline **Leafbot Vision** web application (`leafbot web`) against
the WSL2 artifact store (`/home/nhatnam/leafbot-run/artifacts`), including **CPU-only mode** while
GPU training is active and how to switch back to GPU acceleration once training finishes.

---

## 1. CPU-Only Mode (While GPU Training Is Running)

A GPU training chain in WSL uses ~3 GB of the 4 GB VRAM on the RTX 3050 Ti. To keep the web demo
completely off the GPU and light on RAM:

- Set `CUDA_VISIBLE_DEVICES=""` so PyTorch / CUDA never initializes a context on the GPU.
- Set `LEAFBOT_WEB_CPU_ONLY=1` and `LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider` so
  `PipelineService` (`leafbot/web/services/pipeline_service.py`) prefers the exported ONNX model
  (`export/model.onnx`) via ONNX Runtime `CPUExecutionProvider`, skips TensorRT engines, blocks
  request-level provider/device escalation, and skips importing PyTorch during model unload.
- Run a **single** uvicorn worker process (default `--workers 1`).

### Start Detached in WSL from Windows PowerShell

```powershell
$bashCmd = 'export CUDA_VISIBLE_DEVICES="" LEAFBOT_WEB_CPU_ONLY=1 LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider OMP_NUM_THREADS=4; source ~/leafbot-run/env.sh; cd /mnt/d/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo; echo WEB_WSL_PID=$$ >> /mnt/d/GW_UNIVERSITY/ARL/UGV/web_demo.log; exec python -m leafbot.cli web --host 127.0.0.1 --port 8000 --artifact-root ~/leafbot-run/artifacts >> /mnt/d/GW_UNIVERSITY/ARL/UGV/web_demo.log 2>&1'
$escaped = $bashCmd.Replace('"', '\"')
$p = Start-Process -FilePath wsl.exe -WindowStyle Hidden -PassThru -ArgumentList "-d Ubuntu-22.04 -- bash -lc `"$escaped`""
Write-Host "Started web demo wsl.exe PID=$($p.Id)"
```

Then open in your Windows browser: **http://localhost:8000** (WSL2 automatically forwards
`127.0.0.1:8000` to Windows `localhost:8000`).

### Check Logs and Stop the Server

```powershell
# Inspect server logs
Get-Content D:\GW_UNIVERSITY\ARL\UGV\web_demo.log -Tail 30

# Stop the uvicorn process cleanly inside WSL
wsl -d Ubuntu-22.04 -- bash -lc "pkill -f 'leafbot.cli web --host 127.0.0.1 --port 8000'"
```

Or stop by PID (reported when started):

```bash
# Inside WSL
kill <WSL_PID>
```

---

## 2. Switching to GPU After Training Ends

Once the WSL GPU training chain finishes and VRAM is free:

1. Stop the CPU-only server (`pkill -f 'leafbot.cli web'`).
2. Start the server **without** `CUDA_VISIBLE_DEVICES=""` or `LEAFBOT_WEB_CPU_ONLY=1` (optionally
   setting `LEAFBOT_WEB_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`):

```bash
# Inside WSL (after training ends)
source ~/leafbot-run/env.sh
cd /mnt/d/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo
python -m leafbot.cli web --host 127.0.0.1 --port 8000 --artifact-root ~/leafbot-run/artifacts
```

With `LEAFBOT_WEB_CPU_ONLY` unset, `PipelineService` uses the standard edge fallback chain:
TensorRT `.engine` (if present) -> ONNX Runtime (`CUDAExecutionProvider` -> `CPUExecutionProvider`)
-> Ultralytics `.pt`.

Verify the active runtime mode via:

```powershell
Invoke-RestMethod http://localhost:8000/api/configs
```

---

## 3. What Each Web Page Shows

| Route | Page | What it does |
| --- | --- | --- |
| `/live` (default `/`) | **Live** | Streams real-time MJPEG overlays and WebSocket detections from `camera:<id>`, `video:<path>`, or `replay:<session>` using the single resident model slot. Includes FPS pacing, live leaf count, and optional session recording. Stop the session to free the model slot for `/image` or `/video`. |
| `/image` | **Image** | Upload one or more images (or pick val samples), run inference with the selected registered model, inspect per-leaf confidence scores (calibrated when `calibrator.json` is attached), timing breakdown (`preprocess`, `detector`, `postprocess`), and download the rendered overlay PNG. |
| `/video` | **Video** | Upload an `.mp4` clip to the single-worker background job queue; poll progress via `/api/jobs/{job_id}`, view aggregate leaf count / FPS summary, and download `overlay.mp4` and `results.jsonl`. |
| `/compare` | **Compare** | Side-by-side comparison of two registered models or override configs on the same uploaded image, executed sequentially on the single model slot. |
| `/leaderboard` | **Leaderboard** | Table of all validation evaluations under `runs/eval/` sorted by `mAP@0.5`, with links to PR curves, reliability diagrams, and failure galleries (val split only — the test split stays locked). |
| `/models` | **Models** | Lists eligible (`status: done` with `val_metrics`) models from `registry/models.yaml`, shows training curves from `results.csv`, lets you set the default model (`POST /api/models/{model_id}/default`), and supports registry sync. |

---

## 4. Key REST Endpoints

- `GET /api/models` — list eligible models, `default_model_id`, and `active_model_id`
- `POST /api/models/{model_id}/default` — persist default model
- `GET /api/configs` — available plugins, limits, `cpu_only`, and `ort_providers`
- `POST /api/infer/image` — multipart image inference (`file`, optional `model_id`, `overrides`)
- `POST /api/jobs/video` / `GET /api/jobs/{job_id}` — submit and poll background video inference
- `POST /api/live/start` / `GET /api/live/status` / `POST /api/live/stop` — control live stream
