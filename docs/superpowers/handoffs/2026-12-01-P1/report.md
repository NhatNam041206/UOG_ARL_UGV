# Handoff: P1

> Date: 2026-12-01
> Repository: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision`
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; awaiting boss approval). `CLAUDE.md` updated to `Current phase: P1.`

## Done

- **P1.1 Types, stage registries, and per-plugin strict config validation (including review-02 carry-forward):**
  - `leafbot/core/types.py`: Implemented `Frame`, `Detection`, `RoiCrop`, `FrameResult` (matching design plan section 2.2) and stage protocols (`FrameSource`, `Preprocessor`, `RoiProcessor`, `Detector`, `Tracker`, `Sink`).
  - `leafbot/core/registry.py`: Implemented generic `Registry` with `register`, `get`, `get_config_model`, `validate_config`, `create`, `names`, and the six stage registries (`SOURCES`, `PREPROCESSORS`, `ROIS`, `DETECTORS`, `TRACKERS`, `SINKS`), plus `register_builtin_plugins()`.
  - `leafbot/core/config.py`: Added `PipelineConfig._validate_registered_plugin_configs()` (`@model_validator(mode="after")`) with `SerializeAsAny` so every plugin-parameterized stage (`source`, `preprocess`, `roi`, `detector`, `tracker`, `sinks`) is validated against its registered plugin's own `StrictConfig` (`extra="forbid"`) model and serialized with full resolved parameters into `config_hash()`. Also updated `parse_override` to fall back to raw strings when YAML scanning fails on glob tokens such as `*.jpg`.
  - Registered built-in plugins and strict config schemas across `leafbot/preprocess/basic.py` (`none` + `leafbot/preprocess/quality.py`), `leafbot/roi/full.py` (`full`), `leafbot/detectors/dummy.py` (`dummy`), `leafbot/detectors/classical_exg.py` (stub for P3.1), `leafbot/detectors/ultralytics_det.py` (stub for P4.7), `leafbot/tracking/iou_tracker.py` (`none`), `leafbot/tracking/bytetrack.py` (P1 sequential-ID stub for P6.2), and `leafbot/sinks/mqtt.py` (stub for P7.4).
  - Tests: `tests/unit/test_registry.py`, updated `tests/unit/test_config.py`, and updated `tests/unit/test_cli.py` (verifying typo rejection in `detector`, `source`, `roi`, `tracker`, `sinks`, `preprocess`, and fixed-schema stages).
- **P1.2 Sources:**
  - `leafbot/sources/image.py` (`image`), `leafbot/sources/folder.py` (`folder`, sorted glob), `leafbot/sources/video.py` (`video`, preserves original FPS and timestamps), `leafbot/sources/camera.py` (`camera`, 640x480 default, `flip_h`, `flip_v`, `rotate`, `configs/cameras/default.yaml` loading), `leafbot/sources/replay.py` (`replay`, recorded session).
  - `configs/cameras/default.yaml`: default camera configuration file.
  - Tests: `tests/unit/test_sources_and_recorder.py` (10-frame generated video, 3-image sorted folder with glob, single image, camera orientation & YAML config resolution, mocked `VideoCapture`).
- **P1.3 Recorder:**
  - `leafbot/sources/recorder.py`: Implemented `FrameRecorder`, `record_source()`, and `resolve_recording_dir()` writing JPEG frames + `index.csv` (`frame_id,timestamp,filename,session_id,camera_id`) with full float64 timestamp precision.
  - Tests: `test_recorder_and_replay_round_trip` in `tests/unit/test_sources_and_recorder.py`.
- **P1.4 Pipeline runner:**
  - `leafbot/core/timing.py`: Implemented `time_stage()` context manager using `time.perf_counter()`.
  - `leafbot/core/pipeline.py`: Implemented unified `Pipeline` class (`source -> preprocess -> roi -> detector -> postprocess -> tracker -> confidence -> crops -> sinks`) instantiating all plugins strictly through registries (zero `if/else` on method names), recording `timings_ms` for every stage (`source`, `preprocess`, `roi`, `detector`, `postprocess`, `tracker`, `confidence`, `crops`, `sinks`, `total`), supporting `sync` and `realtime` (capture thread + size-1 queue dropping stale frames and counting `dropped_frames`).
  - Supporting stage helpers wired into `Pipeline`: `leafbot/postprocess/filters.py`, `leafbot/confidence/reject.py`, `leafbot/crops/selector.py`.
  - Tests: `tests/unit/test_pipeline_and_sinks.py`.
- **P1.5 Sinks & CLI wiring:**
  - `leafbot/sinks/jsonl.py`: JSONL sink implementing design plan section 2.3 output contract with `"schema": 1`.
  - `leafbot/sinks/overlay.py`: `render_overlay()` + `OverlaySink` drawing boxes, track IDs, confidence, reject reasons, and FPS HUD.
  - `leafbot/sinks/video_writer.py`: MP4 video writer sink encoding overlays with OpenCV.
  - `leafbot/cli.py`: Wired `leafbot run` (`--config`, `--source <type>:<target>`, `--detector`, `--out`, `--mode`, `--max-frames`, `--show`, `--dry-run`, `--set`) and added `leafbot smoke --level cpu|colab`.
  - Tests: `test_cli_run_video_dummy_writes_jsonl_and_mp4` in `tests/unit/test_cli.py`, `tests/unit/test_pipeline_and_sinks.py`.
- **P1.6 Synthetic data and smoke command:**
  - `leafbot/testing/synth.py`: Deterministic seeded synthetic dataset generator (rotated green leaf ellipses with veins/shade on textured brown soil, leaf-free negatives with empty YOLO labels, COCO JSON + YOLO exports, and 5 s synthetic MP4 video).
  - `leafbot/testing/smoke.py`: `run_smoke(level="cpu")` running synthetic generation, `image`/`folder`/`video` (`sync` + `realtime`) pipeline runs with `dummy` detector, JSONL + MP4 verification, and `recorder -> replay` round-trip in a temporary folder.
  - Tests: `tests/e2e/test_smoke.py` and `test_cli_smoke_cpu` in `tests/unit/test_cli.py`.
- **P1.7 Docs:**
  - `docs/RUNNING.md`: Operator guide covering `image`, `folder`, `video`, `camera`, `replay`, all source options, recording/replaying, `--dry-run`, JSONL output contract, and `leafbot smoke --level cpu`.

## Checks

- `ruff check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
```text
96 files already formatted
```

- `pytest D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\tests -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 42 items

..\leafbot-vision\tests\e2e\test_smoke.py ..                             [  4%]
..\leafbot-vision\tests\unit\test_check_env.py ..                        [  9%]
..\leafbot-vision\tests\unit\test_cli.py ...........                     [ 35%]
..\leafbot-vision\tests\unit\test_config.py .................            [ 76%]
..\leafbot-vision\tests\unit\test_pipeline_and_sinks.py ..               [ 80%]
..\leafbot-vision\tests\unit\test_registry.py ..                         [ 85%]
..\leafbot-vision\tests\unit\test_sources_and_recorder.py ......         [100%]

============================= 42 passed in 8.64s ==============================
```

- `leafbot smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=658980
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
Smoke test (cpu) passed: 6/6 checks.
```

- `leafbot run --config D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\configs\pipeline\default.yaml --set detector.cnf=0.3` (review-02 carry-forward check) → exit 1 (Typer exit code 2):
```text
Config error: 1 validation error for PipelineConfig
cnf
  Extra inputs are not permitted [type=extra_forbidden, input_value=0.3, input_type=float]
    For further information visit https://errors.pydantic.dev/2.11/v/extra_forbidden
```

- `docs/RUNNING.md` commands executed end to end (inside `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision`, temporary `runs/` removed afterwards) → all exit 0:
```text
>>> python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_dataset; ds = generate_synthetic_dataset(Path('runs/demo_synth'), seed=42); print(ds.sample_image, ds.val_folder, ds.video_path)"
runs\demo_synth\images\val\val_0000.jpg runs\demo_synth\images\val runs\demo_synth\sample.mp4
>>> leafbot run --source image:runs/demo_synth/images/val/val_0000.jpg --detector dummy --out runs/out_image
Resolved config hash: 10b6c62ff7c606ee09b6e6f9276da96b5771b2a60e9efb88aa2ae67323d59843
Processed 1 frame(s) (mode=sync, dropped=0, detector=dummy).
>>> leafbot run --source folder:runs/demo_synth/images/val --detector dummy --out runs/out_folder --set source.glob=*.jpg --set source.fps=5.0
Resolved config hash: d09a87b3f75bc3374f5be4f61e91d3964be313bc5c1e4cb5c8c4b2261ff15240
Processed 4 frame(s) (mode=sync, dropped=0, detector=dummy).
>>> leafbot run --source video:runs/demo_synth/sample.mp4 --detector dummy --out runs/out_video
Resolved config hash: f0cfada274742dd890179b92960dbf98393488e67705a332c37a636197ead400
Processed 50 frame(s) (mode=sync, dropped=0, detector=dummy).
>>> leafbot run --source video:runs/demo_synth/sample.mp4 --detector dummy --mode realtime --max-frames 20 --out runs/out_realtime
Resolved config hash: 27be99748489a0c4b98c73c9aae0a894d17784b823c35e75c8b685535269995c
Processed 2 frame(s) (mode=realtime, dropped=48, detector=dummy).
>>> python -c "from leafbot.sources.video import VideoSource, VideoSourceConfig; from leafbot.sources.recorder import record_source; record_source(VideoSource(VideoSourceConfig(path='runs/demo_synth/sample.mp4', max_frames=10)), 'runs/recordings/s01')"
>>> leafbot run --source replay:runs/recordings/s01 --detector dummy --out runs/out_replay
Resolved config hash: 410134c77143cd6b32c381f17e17ab4452f8bbc545f6eb46e060f3906d463d2f
Processed 10 frame(s) (mode=sync, dropped=0, detector=dummy).
>>> leafbot run --config configs/pipeline/default.yaml --set detector.conf=0.25 --dry-run
Resolved config hash: 025eddb30eddd91a48177fbdc7d7b14c0631f054cf502e94394d39ce6bda91b1
```

- Zero image/video files check (`git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision ls-files '*.jpg' '*.png' '*.mp4'` and recursive disk scan for `*.jpg,*.jpeg,*.png,*.mp4,*.avi`) → exit 0, empty output (no media files in the repository).

- `git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision status --short` → exit 0:
```text
?? .gitignore
?? CLAUDE.md
?? README.md
?? configs/
?? datasets/
?? docs/
?? leafbot/
?? notebooks/
?? pyproject.toml
?? scripts/
?? tests/
```

## Results

- No model training, COCO evaluation, or latency benchmark runs in phase P1 (synthetic dummy detector only).

## Deviations from plan

- **Live camera manual test (P1.2):** Physical camera hardware cannot be exercised automatically from this headless agent environment. `CameraSource` was verified via unit tests covering `apply_orientation()` (`flip_h`, `flip_v`, `rotate`), `configs/cameras/default.yaml` loading, and a mocked `cv2.VideoCapture` asserting `640x480` property configuration and frame emission. Manual testing with the real robot/laptop camera should be logged when hardware is connected.
- **Recorder/replay JPEG fidelity (P1.3):** Because P1.3 specifies storing recorded frames as JPEG (`recordings/<session>/*.jpg`), replayed frames have exact identical `frame_id`, bit-for-bit identical `timestamp`, identical `shape`/`dtype`/`session_id`/`camera_id`, and near-identical pixels within JPEG compression tolerance (tested at quality 100 with mean absolute error `< 2.0` intensity levels).
- **Added `leafbot/detectors/dummy.py`:** Placed the P1.4/P1.5 `dummy` detector plugin in `leafbot/detectors/dummy.py` (cleanly registered in `DETECTORS`) rather than mixing test detector code into `classical_exg.py` or `pipeline.py`.
- **Stub registrations for future-phase defaults:** Registered strict config stubs for `classical_exg` (P3.1), `yolo_ultralytics` (P4.7), `bytetrack` (P6.2), and `mqtt` (P7.4) so `configs/pipeline/default.yaml` passes strict per-plugin validation in P1 while raising `NotImplementedError` if an unimplemented backend is executed.
- **Smoke test scope in P1 (`leafbot smoke --level cpu`):** Covers all implemented P1 components (`synth`, `image`/`folder`/`video` sync+realtime pipelines, `dummy` detector, JSONL + MP4 sinks, `recorder` + `replay`). Classical baseline, training/resume, ONNX export, registry, and web API steps will be appended in phases P3, P4, P7, and P8 as the smoke test grows with each phase.

## Open issues / questions for the boss

1. Manual live camera verification on the target laptop/robot camera (`leafbot run --source camera:0 --detector dummy --show`) when hardware is available.
2. Approve P1 (and any git commit when ready) before starting phase P2.
