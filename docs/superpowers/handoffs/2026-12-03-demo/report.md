# Handoff: 2026-12-03-demo

## Done

### 1. Val-Only Evaluation, Calibration, ONNX Export, and Registration (CPU-Only)
- Inspected `/home/nhatnam/leafbot-run/artifacts/runs/eval/val_yolo11n_e6f040a326b7` (was empty) and `runs/train/yolo11n_e6f040a326b7` (`status: done`, `epoch: 50/50`, `best.pt` present; `export/`, `calibration/`, and registry entry were missing).
- Ran the exact existing post-training pipeline (`leafbot.train.queue._post_train_artifacts` + `leafbot.train.notebook_helpers.build_comparison_report`) inside WSL (`~/leafbot-run/.venv`) strictly on **CPU** (`CUDA_VISIBLE_DEVICES=""`, `device="cpu"`, `OMP_NUM_THREADS=4`) against the 503 val images in `data_local/wsl_v2/coco_val.json` (locked test split untouched):
  - **Model ID registered:** `yolo11n_n_640_e6f040a326b7` in `registry/models.yaml` (`status: done`, `dataset_version: wsl_v2`, `train_time_s: 7449.83`)
  - **Val metrics (503 val images, CPU):**
    - `map_50`: `0.815763` (#1 on `reports/leaderboard.md`, ahead of `val_yolo26n_1b96e018f069` at `0.809162` and `val_yolo26n_5b73a3739f12` at `0.803439`)
    - `map_50_95`: `0.597887`
    - `precision_at_op`: `0.875131`
    - `recall_at_op`: `0.647516`
    - `train_best_map50`: `0.85304` (from `status.json` / `results.csv`)
  - **Calibration (`runs/train/yolo11n_e6f040a326b7/calibration/calibrator.json`, val-only):**
    - `ece_before`: `0.049573` -> `ece_after`: `0.048456`
    - `aurc_after`: `0.250728`
    - `reject_target_met`: `true`, `reject_threshold`: `0.754358`, `reject_coverage`: `0.252834`
  - **ONNX export (`runs/train/yolo11n_e6f040a326b7/export/model.onnx`, CPU, opset 17, 10,565,201 bytes):**
    - `onnx_sha256`: `deaca9e4b6261c7fd9169e78042dd65a26675f44f14d24726cd386f1666`
    - Raw tensor + 20-image box parity checks passed on `CPUExecutionProvider`.
  - **Elapsed time (CPU):** `843.81 s` (~14 min), zero GPU VRAM used.

### 2. Web Runtime Fix for CPU-Only ONNX Demo
- **Blocker found:** `PipelineService._detector_config_for_entry` in `leafbot/web/services/pipeline_service.py` skipped the registered `"onnx"` detector plugin and always fell back to `yolo_ultralytics` (`.pt` on PyTorch/CUDA), and had no way to pin `CPUExecutionProvider` or prevent `unload_active_model()` from importing PyTorch.
- **Changes made (limited strictly to `leafbot/web/**`):**
  - [leafbot/web/services/pipeline_service.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo/leafbot/web/services/pipeline_service.py):
    - Added `_resolve_web_providers()` supporting `LEAFBOT_WEB_CPU_ONLY=1` and `LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider` (or explicit constructor kwargs).
    - Updated `_detector_config_for_entry()` for `family == "ultralytics"` to prefer `"onnx"` (`leafbot/detectors/onnx_det.py`) when `export/model.onnx` exists, pinning `providers=["CPUExecutionProvider"]` and skipping TensorRT when CPU-only mode is active (and forcing `device="cpu", half=False` if falling back to `.pt`).
    - Prevented per-request overrides from escalating `providers` or `device` off CPU while CPU-only mode is active, skipped importing `torch` in `unload_active_model()` in CPU-only mode (saves RAM), and exposed `cpu_only` + `ort_providers` in `GET /api/configs`.
  - [leafbot/web/app.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo/leafbot/web/app.py): forwarded optional `providers` and `cpu_only` kwargs to `PipelineService`.
  - Added unit tests in [tests/web/test_cpu_onnx_provider.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo/tests/web/test_cpu_onnx_provider.py).
- Wrote operator guide in [docs/DEMO.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-demo/docs/DEMO.md).

### 3. Detached Web Server (Running Now)
- Started in WSL (`~/leafbot-run/.venv`, `env.sh`, single uvicorn worker on `127.0.0.1:8000`, reachable from Windows at `http://localhost:8000`) via Windows `Start-Process -FilePath wsl.exe -WindowStyle Hidden`:
  - **Windows `wsl.exe` PID:** `65652`
  - **WSL uvicorn PID:** `3523` (`RSS = 480,148 KB` / ~469 MB RAM; verified **not** in `nvidia-smi --query-compute-apps` — 0 MiB VRAM)
  - **Log file:** `D:\GW_UNIVERSITY\ARL\UGV\web_demo.log`
  - **How to stop:**
    ```powershell
    wsl -d Ubuntu-22.04 -- bash -lc "kill 3523"
    # or: Stop-Process -Id 65652
    ```

## Checks

### Ruff & Targeted Web Unit Tests (`D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-demo`)

```text
$ python -m ruff check leafbot/web/app.py leafbot/web/services/pipeline_service.py tests/web/test_cpu_onnx_provider.py
All checks passed!

$ python -m ruff format --check leafbot/web/app.py leafbot/web/services/pipeline_service.py tests/web/test_cpu_onnx_provider.py
3 files already formatted

$ python -m pytest -p no:cacheprovider tests/web/test_cpu_onnx_provider.py tests/web/test_pages_and_static.py -W ignore
.....                                                                    [100%]
5 passed in 17.77s

$ python -m pytest -p no:cacheprovider tests/web/test_api_endpoints.py -W ignore
.......                                                                  [100%]
7 passed in 39.59s
```

### Live Server & API Verification (Windows -> `http://localhost:8000`)

- **All 6 HTML pages:** `{"/live": 200, "/image": 200, "/video": 200, "/compare": 200, "/leaderboard": 200, "/models": 200}`
- **`GET /api/configs`:** `"default_model_id": "yolo11n_n_640_e6f040a326b7"`, `"cpu_only": true`, `"ort_providers": ["CPUExecutionProvider"]`
- **`POST /api/models/yolo11n_n_640_e6f040a326b7/default`:** `{"default_model_id": "yolo11n_n_640_e6f040a326b7"}`
- **`GET /api/models`:**
  ```text
  default_model_id=yolo11n_n_640_e6f040a326b7 count=3
    id=yolo11n_n_640_e6f040a326b7 status=done is_default=True  map50=0.815763 map50_95=0.597887 onnx=runs/train/yolo11n_e6f040a326b7/export/model.onnx cal=runs/train/yolo11n_e6f040a326b7/calibration/calibrator.json
    id=yolo26n_n_640_1b96e018f069 status=done is_default=False map50=0.809162 map50_95=0.593887 onnx=runs/train/yolo26n_1b96e018f069/export/model.onnx cal=runs/train/yolo26n_1b96e018f069/calibration/calibrator.json
    id=yolo26n_n_640_5b73a3739f12 status=done is_default=False map50=0.803439 map50_95=0.589632 onnx=runs/train/yolo26n_5b73a3739f12/export/model.onnx cal=runs/train/yolo26n_5b73a3739f12/calibration/calibrator.json
  ```
- **GPU isolation check:**
  ```text
  $ ps -p 3523 -o pid,rss,vsz,%cpu,cmd
     3523 480148 2681000 40.6 python -m leafbot.cli web --host 127.0.0.1 --port 8000 --artifact-root /home/nhatnam/leafbot-run/artifacts
  $ nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  2707, [Not Found], [N/A]
  ```
  (Only training PID `2707` uses the GPU; web server PID `3523` is strictly CPU.)

## Results — Demo Evidence (Val Split Only, `onnxruntime-cpu`)

### 1. `POST /api/infer/image` on 5 Real Val Images (`data_local/wsl_v2/coco_val.json`)

| # | Val Image Filename | Resolution | Backend | Accepted Leaves | Rejected | Total | Top Conf | Detector ms (CPU) | Pipeline Total ms | HTTP Wall ms |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `bracot__test_c075bcac__20190831_163503.jpg` | `4032x3024` | `onnxruntime-cpu` | 7 | 3 | 10 | 0.9122 | 247.60 | 1341.00 | 4578.41 |
| 2 | `plantdoc__TEST_b631a320__02.-Rust-2017-207u24s.jpg` | `5312x2988` | `onnxruntime-cpu` | 1 | 1 | 2 | 0.8949 | 95.61 | 1705.02 | 3057.68 |
| 3 | `rocole__Photos_920aa181__C1P4E2.jpg` | `2048x1152` | `onnxruntime-cpu` | 1 | 0 | 1 | 0.9575 | 88.64 | 144.06 | 363.13 |
| 4 | `bracot__test_4f861450__20191208_141836.jpg` | `4032x3024` | `onnxruntime-cpu` | 6 | 9 | 15 | 0.9267 | 127.66 | 606.81 | 1712.80 |
| 5 | `bracot__test_460b13ed__20191208_142031.jpg` | `4032x3024` | `onnxruntime-cpu` | 3 | 4 | 7 | 0.9598 | 109.36 | 472.86 | 1459.35 |

*(Note: `test`/`TEST` tokens in filenames are upstream dataset source names; all 5 images come strictly from `data_local/wsl_v2/coco_val.json`. High-res 12–16 MP images dominate PNG overlay encoding in `pipeline_total_ms`; ONNX CPU detector inference itself is `88.6–127.7 ms` warm.)*

### 2. Saved Overlay PNGs (`D:\GW_UNIVERSITY\ARL\UGV\demo_out\`)

- `D:\GW_UNIVERSITY\ARL\UGV\demo_out\val_1_bracot__test_c075bcac__20190831_163503_overlay.png` (`14,812,061` bytes)
- `D:\GW_UNIVERSITY\ARL\UGV\demo_out\val_2_plantdoc__TEST_b631a320__02.-Rust-2017-207u24s_overlay.png` (`24,510,113` bytes)
- `D:\GW_UNIVERSITY\ARL\UGV\demo_out\val_3_rocole__Photos_920aa181__C1P4E2_overlay.png` (`3,979,711` bytes)
- Also generated val test clip: `D:\GW_UNIVERSITY\ARL\UGV\demo_out\val_clip_20f.mp4` (20 frames from val split, `640x480`, 10 fps)

### 3. `/video` Job Flow (`POST /api/jobs/video`)

```json
{
  "job_id": "fa0305c0ed61",
  "status": "done",
  "frames_processed": 20,
  "total_frames": 20,
  "summary": {
    "frames_processed": 20,
    "total_leaves": 198,
    "leaves_per_frame": 9.9,
    "mean_confidence": 0.5125,
    "reject_rate": 0.4697,
    "fps": 7.94,
    "avg_latency_ms": 110.92,
    "elapsed_s": 2.52
  },
  "overlay_mp4_bytes": 1904665,
  "jsonl_lines": 20
}
```

### 4. `/live` Flow (`POST /api/live/start` -> `GET /api/live/status` & `stream.mjpg` -> `POST /api/live/stop`)

- Started with `source: "video:/tmp/val_clip_20f.mp4"`, `model_id: "yolo11n_n_640_e6f040a326b7"`, `loop_video: true`.
- During live run (after 4 s): `active: true`, `backend: "onnxruntime-cpu"`, `processed_frames: 36`, `dropped_frames: 8`, `live_fps: 9.48`, detector `98.31 ms`, 1-frame MJPEG response `80,599` bytes.
- After `POST /api/live/stop`: `active: false` (model slot cleanly freed).

## Deviations from plan

- None. Note on process lifetime: as with the tracker daemon, `Start-Process -WindowStyle Hidden wsl.exe` was started inside an Antigravity daemon task (`IsDaemon=true`) so the non-daemon shell cleanup does not terminate it; if the Antigravity CLI itself shuts down and reaps daemon tasks, re-launch using the exact PowerShell command in `docs/DEMO.md`.

## Open issues / questions for the boss

- None. The demo is live now at `http://localhost:8000` with `yolo11n_n_640_e6f040a326b7` as default on CPU-only ONNX Runtime.
