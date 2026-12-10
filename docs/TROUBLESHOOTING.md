# Troubleshooting

Each entry says where its behaviour comes from. "**Not yet observed**" means the code path exists and has been tested, but has not been run on the real hardware or with real data. "**BLOCKED here**" means the step was run on this machine and stopped on a missing requirement, with the actual message given.

Edge deployment details (ONNX export, TensorRT, the real-time runner, MQTT) are in [DEPLOY_EDGE.md](DEPLOY_EDGE.md). This file only lists symptoms and fixes.

## Camera not found

- **Message:** `Failed to open camera device: <device>` (raised by `leafbot/sources/camera.py`).
- **Checks:**
  1. The device index in the source (`camera:0`) or `configs/cameras/*.yaml` (`device: 0`) matches the camera the OS reports.
  2. No other program holds the camera (browser tab, OBS, another `leafbot` process). The web app's Live page holds it while a session runs; press **Stop** first (`POST /api/live/stop`).
  3. Test the pipeline with a recorded clip (`video:<path>`) to separate pipeline problems from hardware problems.
- **Status:** **Not yet observed.** No camera has been used with this repository.

## CUDA out of memory (4 GB laptop GPU)

- **Design:** one model is resident at a time. Image inference, a video job, and a live session share one model slot. A second request gets HTTP 409 and names the holder (`docs/WEB_APP.md`, section 4).
- **Checks:** stop the live session before starting a video job or Compare. Prefer smaller models or input sizes, and turn off TTA (`tta: false`).
- **Status:** **Not yet observed** on the web app's 4 GB GPU inference path. The slot and cache-release code is tested with a synthetic model. On Windows, torch is the CPU build (`torch.cuda.is_available()` is False); inside WSL2 Ubuntu 22.04 ([LOCAL_WSL.md](LOCAL_WSL.md)), CUDA PyTorch and ONNX Runtime CUDA are verified, and the web demo runs CPU-only while GPU training is active ([DEMO.md](DEMO.md)).

## Low FPS

- **Measure first.** The Live page shows per-stage latency (`timings_ms`) and `dropped_frames`. Two benchmarks exist:
  - `leafbot eval bench`: the plan's sync protocol (50 warm-up and 500 timed frames). It refuses Colab unless `--allow-cloud` is given.
  - `leafbot runtime bench --config <yaml> --source-fps <fps>`: paces a clip at a camera-like rate and reports end-to-end latency and dropped frames (`DEPLOY_EDGE.md`, section 4).
- **Dropped frames on file playback:** realtime mode reads a file as fast as possible unless `source.pace: true` is set. The smoke test shows this (`pipeline_video_realtime: processed=2, dropped=13`, unpaced). Use `pace: true` (and `pace_speed`) to play files at their own frame rate.
- **Reduce cost:** preprocessing (for example Retinex or NL-means), tiling ROI, and TTA each add per-frame time. Remove them one at a time and re-measure.
- **Power:** keep the laptop plugged in with the best-performance power mode, and record it by hand in the run folder (`DEPLOY_EDGE.md`, section 4d).
- **Status:** the counters and both benchmarks are implemented and tested. On the Windows CPU stack, a 640px ONNX run reached 3.3 to 3.6 FPS (`DEPLOY_EDGE.md`, section 4c). Inside WSL2 Ubuntu 22.04 with `onnxruntime-gpu` CUDA, GPU latency is verified ([LOCAL_WSL.md](LOCAL_WSL.md)); **TensorRT FP16 on a real field device** is **not yet measured**.

## TensorRT engine build

- **Implemented:** `leafbot export trt` builds an FP16 engine, and the `trt` detector runs it. The detector falls back to ONNX Runtime CUDA, then ONNX Runtime CPU, and records why each stage was skipped in `info()["engine"]["attempts"]` (`DEPLOY_EDGE.md`, sections 2 and 3).
- **BLOCKED here:** the build stops on this machine with
  ```
  BLOCKED: TensorRT engine build is BLOCKED: the 'tensorrt' package is not installed on this machine. Build on the RTX laptop with the [trt] extra.
  ```
  (exit code 2, executed). The GPU is present (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`). A CUDA Toolkit 12.1 directory is on PATH, but torch is the CPU build and `tensorrt` is not installed.
- **Fix on the RTX laptop:** install the `[trt]` extra (`onnxruntime-gpu`, `tensorrt>=10`, and a CUDA build of torch), then run `leafbot export trt --onnx <onnx> --engine <engine>` there. Engines depend on the GPU and driver, so build them on the laptop only, never on Colab. The build writes `<engine>.build.json` with the sha256 of the engine and of the ONNX file.
- **Status:** the TensorRT inference path has **not been executed**, because it needs TensorRT and CUDA. Its fallback chain has been executed on this machine (CPU is the selected stage).

## MQTT not connecting

- **Implemented:** the `mqtt` sink publishes the schema-1 record to `leafbot/vision/leaves` (configurable). Config fields and defaults (`leafbot/sinks/mqtt.py`): `host` (`localhost`), `port` (`1883`), `topic`, `qos` (`0` or `1`), `queue_size` (`256`), `keepalive_s` (`30`), `reconnect_min_s` (`0.5`), `reconnect_max_s` (`5.0`), `client_id`, `username`, `password_env` (name of an environment variable that holds the password).
- **Behaviour when the broker is down:** publishing never blocks the pipeline. Records wait in a bounded queue; when it is full the oldest record is dropped and counted. The sink reconnects with delays between `reconnect_min_s` and `reconnect_max_s`, and sends the queued records after reconnecting.
- **Checks:**
  1. Is the broker running and reachable from the laptop (`host`, `port`)? Check the firewall for the port.
  2. QoS 0 has no replay: a subscriber must be subscribed before records are published, or it will not receive them.
  3. The in-process broker tests (`tests/unit/test_p7_mqtt.py`) cover publish, reconnect with queued delivery, and the dead-broker case. They run without a network broker.
- **BLOCKED here:** the real Mosquitto check. `mosquitto_sub` is not installed (`which mosquitto_sub`: not found). To run it, install Mosquitto, start it, then run `mosquitto_sub -h localhost -t leafbot/vision/leaves -v` while `leafbot run` publishes to the same broker.

## Final test and freeze refusals

- The messages and fixes are listed in [FREEZE.md](FREEZE.md), section 6. Do not work around them by editing `freeze.yaml`, `final.lock`, or `freeze.approved`.

## Artifact root and registry

- **`ARTIFACT_ROOT is not set`:** set the environment variable to the synced `MyDrive/leafbot` folder, or pass `--artifact-root` (`leafbot/storage.py`).
- **`No eligible trained models in registry/models.yaml`:** the registry has no entry with `status: done` and non-empty validation metrics. Run `leafbot models list --only-done`, and sync again with `leafbot models sync`.
- **`No registered models found in ...`** from `leafbot models list`: the registry file does not exist yet under the artifact root. This is expected on a fresh clone.
- **Bench refuses on Colab:** `leafbot eval bench` refuses on Google Colab unless `--allow-cloud` is given. Latency is measured on the laptop only.

## `leafbot` is not recognized (Windows / PowerShell)

- **Message:** `leafbot : The term 'leafbot' is not recognized as the name of a cmdlet, function, script file, or operable program.`
- **Cause:** the Python virtual environment (`.venv`) was not activated in the current PowerShell window (or PowerShell execution policy blocked `Activate.ps1`).
- **Fix:** activate the venv (`.\.venv\Scripts\Activate.ps1`) or invoke the CLI directly through the venv interpreter without activating:
  ```powershell
  .\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_openvino_l4.yaml --source video:clip.mp4 --mode sync --out runs/out_l4
  ```
- **Status:** **Observed** on Windows device testing (2026-12-10).

## `ONNX weights file not found at 'i2\model.onnx'`

- **Message:** `FileNotFoundError: ONNX weights file not found at 'i2\model.onnx'. Set LEAFBOT_V2_MODELS_DIR or run python scripts/install_v2_models.py.`
- **Cause:** the trained v2 ONNX models (`i2`, `i3`, `i4`) are not stored in git and have not been installed into `../weights_ext/v2_models` (or `$LEAFBOT_V2_MODELS_DIR`).
- **Fix:** unzip `leafbot_v2_models.zip` and install with `--src` pointing to the unzipped `v2_models` folder:
  ```powershell
  Expand-Archive .\leafbot_v2_models.zip -DestinationPath .\v2_unzipped
  .\.venv\Scripts\python.exe scripts/install_v2_models.py --src .\v2_unzipped\v2_models
  ```
  If you install to a custom folder instead of `..\weights_ext\v2_models`, set `$env:LEAFBOT_V2_MODELS_DIR = "<folder>"`.
- **Status:** **Observed** on Windows device testing (2026-12-10).

## Missing `openvino` (`ModuleNotFoundError: No module named 'openvino'`)

- **Message:** `BackendUnavailable` / `No module named 'openvino'` when loading `webcam_openvino*.yaml`.
- **Cause:** `leafbot` was installed without the `[web]` or `[openvino]` extra.
- **Fix:** install the extra (declared in `pyproject.toml`):
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -e ".[web]" -c constraints.txt
  # or minimal OpenVINO only:
  .\.venv\Scripts\python.exe -m pip install -e ".[openvino]"
  ```
- **Status:** **Observed** on Windows device testing (2026-12-10; resolved by declaring `openvino>=2024.0` in `pyproject.toml`).

## PowerShell splitting a pasted multi-line command

- **Symptom:** pasting a bash `\`-continued command into PowerShell executes line 1 immediately and fails on `--source` / `--out` on the next line (`Unexpected token '--source'`).
- **Cause:** PowerShell uses backtick (`` ` ``) — not backslash (`\`) — for line continuation.
- **Fix:** paste the command on **one single line**, or replace trailing `\` with `` ` `` (with no trailing spaces after the backtick).
- **Status:** **Observed** on Windows device testing (2026-12-10).

## Unzipping archives in PowerShell (`Expand-Archive`)

- **Symptom:** `unzip` is not found in Windows PowerShell.
- **Fix:** use PowerShell's built-in `Expand-Archive`:
  ```powershell
  Expand-Archive -Path .\leafbot_v2_models.zip -DestinationPath .\v2_unzipped -Force
  ```
- **Status:** **Observed** on Windows device testing (2026-12-10).

## How to inspect a failed or unexpected `leafbot run`

Every run writes `<out>/run.log` (`DEBUG` level) and `<out>/run_summary.json` (even when the run fails or is stopped with `Ctrl+C`).

1. Print the structured verdict and recent error lines:
   ```powershell
   leafbot runs check runs/device_video
   ```
   *(Exits `0` when `status == ok`, non-zero when `failed` or `interrupted`.)*
2. List recent runs to compare status, frames, FPS, and problem counts:
   ```powershell
   leafbot runs list runs
   ```
3. Read the `problems` list in `<out>/run_summary.json`:
   - `MODEL_LOAD_FAILED` -> check the weight path (`LEAFBOT_V2_MODELS_DIR` or `models/`), see `ONNX weights file not found` above.
   - `SOURCE_OPEN_FAILED` -> check the `--source video:<path>` file path or camera device index.
   - `FRAME_READ_FAILED` / `FRAME_COUNT_MISMATCH` -> input clip may be truncated or use an unsupported codec; re-encode to H.264/MP4 if needed.
   - `NO_DETECTIONS_IN_RUN` -> check lighting, `--set detector.conf=...`, or camera focus.
   - `LOW_FPS` (< 5.0 FPS) / `DROPPED_FRAMES` -> close heavy apps, use `--mode sync` for offline videos, or lower pipeline level (`webcam_openvino_l2.yaml`).
   - `EXCEPTION` -> check `<out>/run.log` or the `traceback` field in `run_summary.json`.
