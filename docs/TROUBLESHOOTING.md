# Troubleshooting

Each entry says where the behaviour comes from. **"Not yet observed"** means the path is in the repository but has not been run on the real hardware or data yet. Do not treat those entries as verified fixes.

## Camera not found

- **Message:** `Failed to open camera device: <device>` (raised by `leafbot/sources/camera.py`).
- **Checks:**
  1. The device index in the source (`camera:0`) or `configs/cameras/*.yaml` (`device: 0`) matches the camera the OS reports.
  2. No other program holds the camera (browser tab, OBS, another `leafbot` process). The web app's Live page holds it while a session runs; press **Stop** first (`POST /api/live/stop`).
  3. Test the pipeline with a recorded clip (`video:<path>`) to separate pipeline problems from hardware problems.
- **Status:** The message is in code. Camera capture itself is **not yet observed** on the laptop; the camera has not been tested in this repository.

## CUDA out of memory (4 GB laptop GPU)

- **Design:** one model is resident at a time. Image inference, a video job, and a live session share one model slot. A second request gets HTTP 409 and names the holder (`docs/WEB_APP.md`, section 4).
- **Checks:** stop the live session before starting a video job or Compare. Prefer smaller models or input sizes, and turn off TTA (`tta: false`).
- **Status:** the slot and cache-release code is in place and tested with a synthetic model. **Not yet observed** on the 4 GB GPU, because no GPU run has been made in this repository.

## Low FPS

- **Measure first.** The Live page shows per-stage latency (`timings_ms`) and `dropped_frames`. `leafbot eval bench` reports `fps`, `p50_ms`, `p95_ms`, and `dropped_frames` (laptop protocol only; it refuses Colab unless `--allow-cloud` is given).
- **Dropped frames on file playback:** realtime mode reads a file as fast as possible unless `source.pace: true` is set. The smoke test shows this (`pipeline_video_realtime: processed=2, dropped=13`, unpaced). Use `pace: true` (and `pace_speed`) to play files at their own frame rate.
- **Reduce cost:** preprocessing (for example Retinex or NL-means), tiling ROI, and TTA each add per-frame time. Remove them one at a time and re-measure.
- **Power:** keep the laptop plugged in with the high-performance power plan (`docs/WEB_APP.md`).
- **Status:** the counters and bench are in code and tested. The 10 FPS target has **not been measured** on the laptop.

## TensorRT build errors

- **Status:** **Not implemented in this repository yet.** `leafbot/export/trt_build.py` and `leafbot/detectors/trt_det.py` are placeholders with no build or inference code. The web app's weight order (TensorRT engine if present, then ONNX, then `best.pt`) falls back when no engine exists.
- **Plan:** engines are built on the laptop from the synced ONNX, never on Colab, because they depend on the GPU and driver (`docs/plans/leaf-detection-pipeline-plan.md`, section 7). When the backend lands, record the TensorRT and driver versions in `run.json`.

## MQTT not connecting

- **Status:** **Not implemented yet.** `MqttSink.write` raises `NotImplementedError("MqttSink is implemented in phase P7.4.")` (`leafbot/sinks/mqtt.py`). Do not configure an `mqtt` sink until P7.4 lands.
- **Config fields that exist:** `host` (default `localhost`), `port` (default `1883`), `topic` (default `leafbot/vision/leaves`).

## Final test and freeze refusals

- The messages and fixes are listed in [FREEZE.md](FREEZE.md), section 6. Do not work around them by editing `freeze.yaml`, `final.lock`, or `freeze.approved`.

## Artifact root and registry

- **`ARTIFACT_ROOT is not set`:** set the environment variable to the synced `MyDrive/leafbot` folder, or pass `--artifact-root` (`leafbot/storage.py`).
- **`No eligible trained models in registry/models.yaml`:** the registry has no entry with `status: done` and non-empty validation metrics. Run `leafbot models list --only-done`, and sync again with `leafbot models sync`.
- **Bench refuses on Colab:** `leafbot eval bench` refuses on Google Colab unless `--allow-cloud` is given. Latency is measured on the laptop only.
