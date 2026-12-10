# Running the Leafbot Vision Pipeline

This guide explains how to run the unified `leafbot` perception pipeline on an image, image folder, video file, live camera, or recorded session replay, and how to record sessions and run the synthetic smoke test.

All datasets, videos, recordings, and outputs live under `ARTIFACT_ROOT` (or a temporary folder when testing). Never commit images or videos into the repository.

---

## 1. Quick End-to-End Synthetic Check

Run the built-in CPU smoke test (generates synthetic data in a temp directory and cleans up automatically):

```bash
leafbot smoke --level cpu
```

To generate a temporary synthetic clip and image folder manually for testing the commands below:

```bash
python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_dataset; ds = generate_synthetic_dataset(Path('runs/demo_synth'), seed=42); print(ds.sample_image, ds.val_folder, ds.video_path)"
```

*(Note: `runs/` is listed in `.gitignore` so test artifacts are never tracked by git.)*

---

## 2. Running on Different Sources (`leafbot run`)

The CLI accepts either a YAML pipeline config (`--config`) or a shorthand `--source <type>:<target>` option, plus repeatable `--set key=value` overrides.

### 2.1 Single Image (`image:<path>`)

```bash
leafbot run --source image:runs/demo_synth/images/val/val_0000.jpg --detector dummy --out runs/out_image
```

Writes `runs/out_image/results.jsonl` (contract `schema: 1`) and `runs/out_image/overlay.mp4`.

### 2.2 Image Folder (`folder:<dir>`)

Iterates sorted images in a directory matching `glob` (default `*`, filtered to `.jpg`, `.jpeg`, `.png`, `.bmp`):

```bash
leafbot run --source folder:runs/demo_synth/images/val --detector dummy --out runs/out_folder --set source.glob=*.jpg --set source.fps=5.0
```

### 2.3 Video File (`video:<path>`)

Preserves the input video's original FPS and per-frame timestamps:

```bash
leafbot run --source video:runs/demo_synth/sample.mp4 --detector dummy --out runs/out_video
```

To cap the number of frames or run in threaded `realtime` mode (capture thread + size-1 queue that drops stale frames):

```bash
leafbot run --source video:runs/demo_synth/sample.mp4 --detector dummy --mode realtime --max-frames 20 --out runs/out_realtime
```

### 2.4 Live Camera (`camera:<device>`)

Captures from an OpenCV camera index (e.g. `0`) or device path (e.g. `/dev/video0`), setting resolution to `640x480` by default and applying optional mounting orientation flags (`flip_h`, `flip_v`, `rotate`):

```bash
leafbot run --source camera:0 --detector dummy --set source.camera_config=configs/cameras/default.yaml --set source.flip_h=false --set source.flip_v=false --set source.rotate=0 --show
```

Camera mount settings can be stored in `configs/cameras/*.yaml` (see `configs/cameras/default.yaml`):

```yaml
device: 0
width: 640
height: 480
fps: 30.0
flip_h: false
flip_v: false
rotate: 0
camera_id: cam0
```

*(Note: live camera capture requires a physical camera attached to the host machine and cannot be executed in headless CI.)*

### 2.5 Recorded Session Replay (`replay:<session_dir>`)

Replays a recorded session (`JPEG` frames + `index.csv`) with exact original `frame_id` and `timestamp` values:

```bash
# Record 10 frames from a video source into runs/recordings/s01
python -c "from leafbot.sources.video import VideoSource, VideoSourceConfig; from leafbot.sources.recorder import record_source; record_source(VideoSource(VideoSourceConfig(path='runs/demo_synth/sample.mp4', max_frames=10)), 'runs/recordings/s01')"

# Replay the recorded session through the pipeline
leafbot run --source replay:runs/recordings/s01 --detector dummy --out runs/out_replay
```

### 2.6 Pipeline v2 (L2–L4) on Camera or Video

Install the external v2 ONNX models once (`python scripts/install_v2_models.py --src <unzipped>/v2_models`, see [PIPELINE_V2.md](PIPELINE_V2.md)), then run any v2 config (`webcam_openvino_l2.yaml`, `webcam_openvino_l3.yaml`, or `webcam_openvino_l4.yaml`):

```bash
# Video file in synchronous mode (writes schema-2 results.jsonl and overlay.mp4)
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --source video:<path/to/clip.mp4> --mode sync --out runs/out_l4

# Live webcam with display window (Ctrl+C to stop)
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --show --out runs/out_cam_l4
```

*(If `leafbot` is not on `PATH` because the venv is not activated, use `python -m leafbot.cli run ...`.)*

---

## 3. Source Configuration Options Reference

Every source plugin validates its keys strictly (`extra="forbid"`). Mistyped keys (such as `--set source.devce=0` or `--set detector.cnf=0.3`) fail immediately with exit code 2.

| Source `type` | Keys | Description |
|---|---|---|
| `image` | `path`, `width`, `height`, `session_id`, `camera_id`, `timestamp` | Yields 1 frame from a single image file |
| `folder` | `path`, `glob`, `extensions`, `fps`, `width`, `height`, `session_id`, `camera_id`, `max_frames` | Yields sorted images from a directory |
| `video` | `path`, `width`, `height`, `session_id`, `camera_id`, `max_frames`, `pace`, `pace_speed` | Reads video via OpenCV, preserving FPS and timestamps |
| `camera` | `device`, `width`, `height`, `fps`, `flip_h`, `flip_v`, `rotate` (`0\|90\|180\|270`), `camera_config`, `session_id`, `camera_id`, `max_frames` | Live OpenCV camera capture with orientation correction (not yet verified on physical camera) |
| `replay` | `path`, `session_id`, `camera_id`, `max_frames`, `pace`, `pace_speed` | Replays JPEG frames and exact timestamps from `index.csv` |

---

## 4. Validating Configs Without Running (`--dry-run`)

Use `--dry-run` to verify a YAML config and `--set` overrides and print the deterministic SHA-256 config hash:

```bash
leafbot run --config configs/pipeline/default.yaml --set detector.conf=0.25 --dry-run
```

---

## 5. Output Contract (`results.jsonl`)

The `jsonl` sink writes one JSON object per frame (`schema: 1` at `level: L1`, unchanged from v1; `schema: 2` at `level: L2 | L3 | L4`, adding `level`, `timings_ms`, species, RLE mask, disease labels, and BRACOL `0–4` severity fields — see [PIPELINE_V2.md](PIPELINE_V2.md)):

```json
{
  "schema": 1,
  "frame_id": 0,
  "ts": 0.0,
  "session": "video",
  "status": "ok",
  "leaves": [
    {"id": 1, "box": [120.0, 100.0, 260.0, 220.0], "conf": 0.92, "status": "accepted"},
    {"id": 2, "box": [340.0, 160.0, 480.0, 300.0], "conf": 0.35, "status": "rejected", "reason": "LOW_SCORE"}
  ],
  "latency_ms": 1.23,
  "backend": "dummy"
}
```

---

## 6. Progress Bar, Stage Logs, and Per-Run Problem Summary

`leafbot run` streams frames incrementally (constant RAM even on long videos) and writes live progress and structured stage logs to `stderr` without altering `results.jsonl` or `overlay.mp4`.

### 6.1 CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--progress / --no-progress` | `--progress` | Show a single-line ASCII progress bar on a TTY (`\r`, <= 4 redraws/sec) or plain newline lines every ~5 s when `stderr` is piped/redirected. Uses `CAP_PROP_FRAME_COUNT` (capped by `--max-frames`) for videos, file/row counts for `folder`/`replay`, and a live frame counter when total is unknown (`camera`, `image`, or stream). At L2+, displays live `coffee`/`unc`/`other` counts. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | `INFO` | Console stage log level (`leafbot` logger). Logs config load, each model load (`stage`, `plugin`, weight path, load ms), source metadata, run start, periodic ~10 s stage timing summaries, run finish, and output paths. |
| `-q`, `--quiet` | off | Suppress console stage logs below `ERROR`. |

### 6.2 Per-Run Files (`run.log` and `run_summary.json`)

Every `leafbot run` (outside `--dry-run`) writes two diagnostic files into `--out` (or the sink/default output directory `runs/latest`):

- **`<out>/run.log`**: full `DEBUG`-level log of the entire run (including tracebacks on failure).
- **`<out>/run_summary.json`**: structured JSON summary containing `status` (`ok`, `failed`, or `interrupted`), timestamps, wall seconds, command line, config path/hash, git commit (if available), package versions (`python`, `leafbot`, `opencv`, `onnxruntime`, `openvino`), source metadata, frames processed/dropped, per-stage `mean`/`p95` ms, leaf/species/disease/severity-unavailable counts, output paths, and a `problems` list (`{level, code, message, count}`).

Problem codes recorded automatically:

| Code | Level | Trigger |
|---|---|---|
| `SOURCE_OPEN_FAILED` | `ERROR` | Missing or unreadable video/folder/image/replay/camera source |
| `MODEL_LOAD_FAILED` | `ERROR` | Missing or invalid detector, calibrator, classifier, segmenter, or health weights |
| `FRAME_READ_FAILED` | `WARNING`/`ERROR` | Source failed to decode/read frame(s) before expected EOF |
| `FRAME_COUNT_MISMATCH` | `WARNING` | Sync-mode run completed with `frames_processed != expected_frames` |
| `NO_DETECTIONS_IN_RUN` | `WARNING` | Run completed with 0 detections across all processed frames |
| `DROPPED_FRAMES` | `WARNING` | Stale frames dropped (`dropped_frames > 0`, e.g. in `realtime` mode) |
| `LOW_FPS` | `WARNING` | Unpaced run (>= 5 frames) averaged below `5.0 FPS` (`LOW_FPS_THRESHOLD`) |
| `EXCEPTION` | `ERROR` | Unhandled exception (includes `exception_type` and full `traceback`) |

### 6.3 Inspecting Runs (`leafbot runs check` / `leafbot runs list`)

```bash
# Print a readable verdict, timings, problems, and tail of run.log (exits non-zero if status != ok)
leafbot runs check runs/out_l4

# List recent runs under runs/ (or any directory) with status, frames, FPS, and problem count
leafbot runs list runs
```
