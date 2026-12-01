# Handoff: P7 (export and edge runtime)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P7`, branch `phase/P7`, base `main` c9cdf0f.
Nothing committed, pushed, tagged or merged.

## Done

- **P7.1 ONNX export** (`leafbot/export/onnx_export.py`): opset 17, two parity checks against PyTorch:
  the raw tensor check (P4, kept) and a new box check: the top-20 anchors of 20 synthetic images decoded
  with the deployment decoder, compared in model-input pixels. Added `make_random_checkpoint` (untrained
  weights made non-degenerate, see Deviations 2). `leafbot export onnx` CLI with `--run-dir` for `run.json`.
- **P7.2 backends** (`leafbot/runtime/backends.py`, `leafbot/detectors/onnx_det.py`,
  `leafbot/detectors/trt_det.py`, `leafbot/export/trt_build.py`):
  - `onnx` detector: ONNX Runtime, CUDA if present, else CPU; letterbox preprocessing; raw-output decoder
    and NMS shared with the export check.
  - `trt` detector: fallback chain TensorRT engine -> ORT CUDA -> ORT CPU, selection is a pure function
    with explicit provider and TensorRT overrides; every attempt and its reason goes into `info()`.
  - TensorRT engine build (`build_fp16_engine`) and TensorRT inference (`TensorRTEngine`) are written
    but **BLOCKED** on this machine (no `tensorrt`, no CUDA torch). They raise a clear error; no placeholder
    engine is written.
  - `engine_version_info()` (onnxruntime, tensorrt, CUDA, driver, providers) goes into every run record.
- **P7.3 real-time runner** (`leafbot/runtime/realtime_bench.py`, `leafbot/runtime/cli.py`):
  `PacedVideoSource` releases a clip at a fixed rate and records each release time; `benchmark_realtime`
  runs the core realtime pipeline and reports FPS, end-to-end p50/p95 (release to result arrival), processing
  p50/p95 (core total minus source wait), dropped frames, and writes `run.json` + `runtime_bench.json`.
  Why a new package: `leafbot/core/**` is not edited; the core provides the queue and drop counting, the
  runtime module adds pacing and end-to-end timing. The existing `eval bench` is kept for the plan's
  standard sync protocol.
- **P7.4 MQTT sink** (`leafbot/sinks/mqtt.py`): paho-mqtt (already a core dependency), topic
  `leafbot/vision/leaves`, schema 1 (same record as the JSONL sink). Non-blocking writes into a bounded
  queue (drop-oldest, counted), one held record so a drop mid-publish is not lost, automatic reconnect.
  In-process MQTT 3.1.1 test broker over sockets: `leafbot/testing/mqtt_broker.py`.
- **P7.5 docs**: `docs/DEPLOY_EDGE.md`. Every command in it was executed, or is marked BLOCKED with the
  actual output.
- **CLI**: `export` (onnx, trt, info) and `runtime bench` sub-apps; the old `export` stub is removed.
- **Smoke**: four steps appended at the end of `run_smoke` (P7 steps 16 and 17): ONNX export with the
  20-image box check, ONNX CPU detector through the `Pipeline`, MQTT publish to the in-process broker.

## Checks

Commands run from the worktree root, `PYTHONPATH` set to the worktree root.

### `python -m ruff check .`
```
All checks passed!
```

### `python -m ruff format --check .`
```
174 files already formatted
```

### `python -m pytest -p no:cacheprovider tests -W ignore -q`
```
(progress dots: 265 passed, no F/E; final lines of the run)
.................................................                        [100%]
PYTEST_EXIT=0
```
265 tests passed, 0 failed, 0 skipped. Of these, 39 are the new P7 tests
(`test_p7_onnx_export.py` 5, `test_p7_detectors_and_chain.py` 20, `test_p7_mqtt.py` 8, `test_p7_runtime.py` 6; collected per module). The P7 files also flushed out four real bugs
during testing (see Deviations 3).

### `python -m leafbot.cli smoke --level cpu`
```
[PASS] p7_onnx_export_box_check: opset=17, box_images=20, max_box_diff_px=8e-06, raw_max_diff=1.5e-05
[PASS] p7_onnx_cpu_pipeline: backend=onnxruntime-cpu, detections=234, latency_ms=78.1342
[PASS] p7_mqtt_publish: topic=leafbot/vision/leaves, bytes=27016, sent=1
Smoke test (cpu) passed: 20/20 checks.
SMOKE_EXIT=0
```

### Measured numbers (all from commands run here; sources in `docs/DEPLOY_EDGE.md`)

`leafbot export onnx --imgsz 640 --box-check 20`:
- `max_box_diff_px: 4e-06`, 20 images, `box_check_passed: true`; `raw_max_abs_diff: 6.1e-05`, opset 17.

`leafbot eval bench` (sync, plan protocol: 50 warm-up + 500 timed, 640 input, ONNX CPU, random weights):
- `FPS=3.61, p50=273.44 ms, p95=334.27 ms, dropped=0`, `gpu_present=False`.

`leafbot runtime bench` (realtime, clip paced at 30 fps, 20 warm-up + 300 timed):
- `fps 3.258`, `e2e_p50 309.0 ms`, `e2e_p95 398.7 ms`, `process_p50 300.6 ms`, `process_p95 363.4 ms`,
  `captured 320`, `results 35`, `timed 15`, `dropped 285`, `cpu_percent 387.6`.
- Only 15 timed results: rough. The benchmark uses an untrained checkpoint.

Plan target (>= 10 FPS end-to-end at 640 x 480, p95 reported): **not met on this CPU (3.3–3.6 FPS).
The GPU judgement is NOT made here**, because the CUDA and TensorRT paths are blocked (see below).

### Blocked, with the actual output

- `leafbot export trt --onnx ... --engine ...` ->
  `BLOCKED: TensorRT engine build is BLOCKED: the 'tensorrt' package is not installed on this machine.`
  exit code 2.
- Real-data box check (20 real val images of a trained model): needs the trained checkpoint and the val split
  on Colab/Drive. Not run here.
- `mosquitto_sub` on the laptop: `mosquitto_sub: not found on PATH`. Not run.
- `leafbot smoke --level colab`: not run.

### Hardware note (correction to the request)

The request says "no GPU here". `nvidia-smi -L` reports
`GPU 0: NVIDIA GeForce RTX 3050 Ti Laptop GPU`, and the NVIDIA driver is present. What is missing is the
software: torch is `2.9.1+cpu` (`torch.cuda.is_available() == False`), onnxruntime has only
`AzureExecutionProvider` and `CPUExecutionProvider`, and `tensorrt` is not installed. So the GPU is
present but unused, because the installed stack cannot use it. I did not install packages.

## Results

- ONNX export parity: box difference 4e-06 px (640, 20 images); the required threshold is < 1 px.
- Negative control: an ONNX file from different weights fails the box check (test
  `test_box_parity_is_not_vacuous_for_a_different_model`, diff >= 1 px).
- Chain on this machine: `tensorrt` unavailable (package not installed), `onnxruntime-cuda` unavailable
  (provider absent), `onnxruntime-cpu` selected.
- MQTT: publish round trip, broker restart and reconnect (queued records reach the restarted broker in order),
  dead broker (1000 writes in < 2 s, queue bounded at 50, 950 dropped).

## Deviations from plan

1. **Box check is on 20 synthetic images here**, the real-validation version is BLOCKED (Colab). The check
   is also run by the queue after each run (default `box_check_images=20`), on Colab.
2. **Random checkpoints are non-degenerate.** Ultralytics' default init gives a box branch that decodes to the
   same boxes for any weights, so the first version of the box check was vacuous (a different model scored
   0.0 px). `make_random_checkpoint` scales the weights so boxes vary per anchor and per model. Used for
   parity tests and benchmarks only, never as a detector.
3. **Bugs found and fixed during testing** (all in P7 files, found by the new tests):
   - box parity unpacked the decoder return values in the wrong order;
   - the MQTT worker could drop a record popped just before a disconnect (now held as pending and retried);
   - the realtime "processing" time included the paced source wait (now total minus source);
   - the realtime paced-source test assumed a fixed anchor (now checked against the schedule).
4. **Detector registration**: `leafbot/detectors/__init__.py` imports `onnx_det` and `trt_det`, so the plugins
   register. `core/registry.py` builtin list was not edited (see Requests to Claude).
5. **Colab smoke test**: `tests/unit/test_train_smoke_levels.py` monkeypatches `export_ultralytics_to_onnx`
   on the smoke module, which made my smoke step fail there. My step calls the export through the module
   object, so the test patch does not reach it. The test file is unchanged.
6. **Step-count pins**: no change needed in this worktree (the e2e and unit smoke tests pass with 20 steps).
7. **`mqtt` QoS 0**: records in flight when a connection drops can be lost (QoS 0 semantics). Documented in the
   sink and in `DEPLOY_EDGE.md`; QoS 1 is available per config.

## Requests to Claude

1. **`leafbot/core/registry.py`** (not mine): add `"leafbot.detectors.onnx_det"` and `"leafbot.detectors.trt_det"`
   to `_BUILTIN_PLUGIN_MODULES`. Right now they register through `leafbot/detectors/__init__.py` (a 4-line change
   in my worktree), which works but is indirect.
2. **Dependencies (pyproject, not mine)**: the RTX laptop needs `onnxruntime-gpu` (CUDA provider) and
   `tensorrt>=10` (the `[trt]` extra already lists both, plus CUDA torch). Note `onnxruntime` (CPU) is currently
   pulled in only by the `[train]` and `[web]` extras; the edge runtime needs it too. The CUDA torch build is not
   in any extra.
3. **`leafbot/cli.py`**: already edited in this worktree (export and runtime sub-apps, stub removed). Please
   review.
4. **CLAUDE.md "Current phase"**: update to P7 pending review. Not edited.
5. **Hardware for the P7.3 target**: an RTX 3050 Ti laptop GPU is present; the >= 10 FPS judgement needs the
   CUDA/TensorRT install above, then `leafbot runtime bench` on the laptop with the trained model.

## Open issues / questions for the boss

- Install the GPU stack on the laptop (item 2 above) so the CUDA and TensorRT paths can run and the plan's
  >= 10 FPS target can be judged.
- Real Mosquitto check: install Mosquitto and run `mosquitto_sub -h localhost -t leafbot/vision/leaves -v` while a
  pipeline with an `mqtt` sink runs.
- Whether MQTT should default to QoS 1 for the motion module (currently QoS 0).
- Commit and push: waiting for approval.
