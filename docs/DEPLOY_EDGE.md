# Deploying to the edge laptop (P7)

Audience: operator. Scope: export to ONNX, TensorRT engine build, the real-time runner, power settings,
the fallback chain, and the MQTT output. Edge inference loads models strictly from the synced registry
(`registry/models.yaml`); training runs separately on Colab ([COLAB.md](COLAB.md)) or in WSL2 Linux
GPU ([LOCAL_WSL.md](LOCAL_WSL.md)).

Every command below was executed on the Windows development environment (Windows 11, Python 3.11, ONNX
Runtime 1.28.0 CPU provider) unless marked **BLOCKED**, which means it could not run there and the reason
is the actual output. For verified CUDA PyTorch (`torch==2.9.1+cu128`) and ONNX Runtime CUDA
(`onnxruntime-gpu==1.26.0`) runs on the same laptop inside WSL2 Ubuntu 22.04, see [LOCAL_WSL.md](LOCAL_WSL.md).
TensorRT FP16 on a real field device and a real Mosquitto broker remain **not verified**.

## 0. What this machine has

```
$ leafbot export info      (excerpt)
  "onnxruntime": "1.28.0",
  "onnxruntime_providers": ["AzureExecutionProvider", "CPUExecutionProvider"],
  "tensorrt": null,
  "cuda_runtime": null,
  "nvidia_driver": "610.60",
  "gpu_name": null
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 3050 Ti Laptop GPU
$ python -c "import torch;print('torch cuda', torch.cuda.is_available())"
torch cuda False
```

The GPU is present. The software to use it is not installed: torch is the CPU build, ONNX Runtime has
no CUDA provider, and `tensorrt` is not installed. So the CUDA and TensorRT steps are BLOCKED by the
installed stack, not by the hardware. The install is listed under Requests to Claude in the report.

## 1. Export (P7.1)

Export runs on the training side (Colab, through the queue) or on the laptop for a synced `.pt`.
The export checks the ONNX file against PyTorch on two levels: raw tensors (P4) and decoded box
coordinates (P7.1, the top-20 anchors on 20 images; required max difference below 1 px).

```
$ leafbot export onnx --weights rand640.pt --out rand640.onnx --imgsz 640 --box-check 20 --run-dir runs/export_640
{
  "onnx_path": "...\\rand640.onnx",
  "onnx_sha256": "ea5518ca3c1569b7c60197b1824cce0eaa5d8d21f9b5a1d5c0f2eab9450809c3",
  "opset": 17,
  "imgsz": 640,
  "raw_max_abs_diff": 6.1e-05,
  "raw_parity_passed": true,
  "box_check_images": 20,
  "max_box_diff_px": 4e-06,
  "box_check_passed": true
}
```

`rand640.pt` is an untrained checkpoint with non-degenerate weights (`make_random_checkpoint`). The
check uses 20 synthetic images. **The real-validation version (20 real val images from the registry
model) is BLOCKED here: it needs the trained checkpoint and the val split, which live on Colab and in
the Drive.** The queue runs the same check after each run (see `leafbot/train/queue.py`).

The run folder gets `run.json` with the export result and the engine versions.

## 2. TensorRT FP16 engine (P7.2)

Engines are GPU- and driver-specific, so they are built on this laptop, never on Colab.

```
$ leafbot export trt --onnx rand640.onnx --engine rand640.engine
BLOCKED: TensorRT engine build is BLOCKED: the 'tensorrt' package is not installed on this machine.
Build on the RTX laptop with the [trt] extra.
exit code 2
```

To run it on the RTX laptop: install the `[trt]` extra (`onnxruntime-gpu`, `tensorrt>=10`, CUDA torch),
then run the same command. The build writes `rand640.engine` and `rand640.build.json` (engine sha256,
ONNX sha256, FP16 flag, and the versions from `leafbot export info`).

The TensorRT inference path (`leafbot/detectors/trt_det.py`, `TensorRTEngine`) is written against the
TensorRT 10 Python API. It has not been executed, because it needs TensorRT and CUDA.

## 3. Fallback chain (P7.2)

Detector `type: trt` tries, in order:

1. TensorRT engine (`weights: <engine>`), if the `tensorrt` package is importable and the file exists.
2. ONNX Runtime with the CUDA provider (`onnx: <onnx>`), if CUDA is in ONNX Runtime's providers.
3. ONNX Runtime with the CPU provider.

Each stage that is not used is recorded with its reason in `info()["engine"]["attempts"]`, and the
run record keeps it. The chain on this machine, from the real run:

```
name: onnxruntime-cpu
attempts: tensorrt -> unavailable ("tensorrt Python package is not installed")
          onnxruntime-cuda -> unavailable ("CUDAExecutionProvider not in ONNX Runtime providers")
          onnxruntime-cpu -> selected
```

The plain ONNX detector (`type: onnx`) uses CUDA when it is available and CPU otherwise.

## 4. Real-time runner and benchmarks (P7.3)

The core already has the threaded capture and the size-1 queue that drops stale frames. The runner in
`leafbot/runtime/realtime_bench.py` paces a clip at a camera-like rate and measures end-to-end latency
per frame: from the moment the frame is released to the moment its result arrives, including queue
wait.

### 4a. Standard sync bench (the existing `eval bench`, plan protocol: 50 warm-up + 500 timed frames)

```
$ leafbot eval bench --config onnx_cpu_640.yaml --frames 500 --warmup 50 --out runs/sync_bench_onnx_cpu
Bench done (onnxruntime-cpu): FPS=3.61, p50=273.44 ms, p95=334.27 ms, gpu_present=False, dropped=0
```

`onnx_cpu_640.yaml`:

```yaml
detector: {type: onnx, weights: rand640.onnx, imgsz: 640, conf: 0.05}
tracker: {type: bytetrack, enabled: true}
sinks: []
```

### 4b. Real-time runner, paced at 30 fps

```
$ leafbot runtime bench --config onnx_cpu_640.yaml --frames 300 --warmup 20 --source-fps 30 --out runs/realtime_640_30fps
{
  "backend": "onnxruntime-cpu",
  "source_fps": 30.0,
  "captured_frames": 320,
  "results_total": 35,
  "timed_results": 15,
  "warmup_results": 20,
  "dropped_frames": 285,
  "fps": 3.258,
  "e2e_p50_ms": 309.012,
  "e2e_p95_ms": 398.66,
  "process_p50_ms": 300.573,
  "process_p95_ms": 363.414,
  "cpu_percent": 387.6
}
```

How to read it: `fps` counts processed results per second over the timed window. `e2e_*` is capture to
result arrival. `process_*` is pipeline processing time only (the core's `total` minus the source
wait). With this CPU, a 640 detector cannot keep up with 30 fps, so most frames are dropped by design.
The timed window here is only 15 frames, so these numbers are rough.

Note on the model: the benchmark uses an untrained checkpoint, so the number of candidate boxes
differs from a trained model. These numbers measure the runtime path, not detection quality.

### 4c. Requirement and what this machine can say

The plan's target is at least 10 FPS end to end at 640 x 480 on the RTX laptop, with p95 reported.
This CPU reaches 3.3 to 3.6 FPS, so the target is **not met on this machine, and it cannot be judged
on the GPU here**: the CUDA and TensorRT paths are BLOCKED (see sections 0 and 2). The GPU run is the
next step on the laptop.

### 4d. Power settings for the laptop run

Plug the laptop in, set the Windows power mode to "Best performance", and keep the GPU clocks steady
during the run. The runner does not change power settings or read them: `power_note` in the output
records that it was not recorded automatically. Record the power mode by hand in the run folder.

## 5. MQTT output (P7.4)

Topic `leafbot/vision/leaves`, schema 1 (the same record as the JSONL sink, design plan 2.3). Config:

```yaml
sinks:
  - {type: mqtt, host: <broker-host>, port: 1883, topic: leafbot/vision/leaves, qos: 0, queue_size: 256}
```

Behavior:
- Publishing never blocks the pipeline. Records go into a bounded queue; when the queue is full the
  oldest record is dropped and counted (`dropped_count`).
- paho-mqtt reconnects after a broker drop, with delays between `reconnect_min_s` and `reconnect_max_s`.
  Records queued while the broker was down are sent after the reconnect.
- QoS 0 has no replay: a record published before a subscriber has re-subscribed is not forwarded to it.

Checks run here, against the in-process socket broker (`leafbot/testing/mqtt_broker.py`, MQTT 3.1.1 CONNECT,
SUBSCRIBE, PUBLISH, PINGREQ):
- publish round trip, schema 1, topic `leafbot/vision/leaves`: passing (test and smoke step
  `p7_mqtt_publish`);
- broker stopped and restarted on the same port, sink reconnects and the queued records reach the broker
  in order: passing (test `test_sink_reconnects_after_broker_restart_and_delivers_queued_records`);
- dead broker: 1000 writes return in under 2 s, queue bounded at 50, 950 dropped: passing.

**BLOCKED: the real Mosquitto check (`mosquitto_sub` on the laptop).** Mosquitto is not installed here
(`mosquitto_sub: not found on PATH`). To run it, install Mosquitto, start it, then run
`mosquitto_sub -h localhost -t leafbot/vision/leaves -v` while `leafbot run` publishes.

## 6. Commands in this document, status

| Command | Status |
|---|---|
| `leafbot export info` | executed (output in section 0) |
| `nvidia-smi -L`, torch CUDA check | executed (section 0) |
| `leafbot export onnx ...` | executed (section 1) |
| `leafbot export trt ...` | BLOCKED: no tensorrt (section 2) |
| `leafbot eval bench --config ...` | executed (section 4a) |
| `leafbot runtime bench --config ...` | executed (section 4b) |
| `mosquitto_sub ...` | BLOCKED: no Mosquitto installed (section 5) |
