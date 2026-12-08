# Phase I1 (`2026-12-05-i1-fast-detect`) — Progress Note

## Boss Instruction Acknowledged (2026-12-05 17:43)
- **Acknowledged strictly:** NO training, fine-tuning, QAT, or optimizer step on any model, and NO starting the training queue.
- **Scope restricted to:** code + tests, exporting existing trained weights (`~/leafbot-run/artifacts/runs/train/*/export/model.onnx`) to OpenVINO FP32/INT8 and ORT Static INT8 via forward-pass-only PTQ calibration (`wsl_v2` train split only, `<= 300` images), CPU benchmarks, and val evaluation (`wsl_v2` val, 503 images).
- If any INT8 model fails the `AC-L1-02` accuracy gate, it will be reported honestly with QAT proposed as a future step (never executed).

## Current Status
- Installed `openvino==2026.5.0` and `nncf==3.5.0` into WSL venv `~/leafbot-run/.venv` and pinned versions in `scripts/constraints_linux.txt`.
- Implemented and tested (12/12 passing, `ruff` clean): `leafbot/detectors/openvino_det.py`, `leafbot/detectors/onnx_det.py` (optional `SessionOptions` + NMS-free YOLO26 decoder), `leafbot/preprocess/presets.py`, `scripts/export_int8.py`, `scripts/bench_cpu.py`, and L1 v1-regression tests.
- Completed forward-pass-only exports (`ov_fp32`, `ov_int8` NNCF accuracy-aware mixed PTQ, `ort_int8` QOperator MinMax PTQ) for all 6 existing `wsl_v2` 50-epoch models (`yolo26n` 416/512/640 and `yolo11n` 416/512/640).
- Completed all exports, 72-point CPU speed screen, 12 sustained 60 s WSL benchmarks, 24 `wsl_v2` val evaluations (`metrics.json` + calibration ECE), Stage 0 preset latency benchmark, and Windows-native top-2 sustained 60 s benchmarks.
- Wrote `configs/pipeline/v2_l1_cpu_fast.yaml` (`yolo26n` 512 px OpenVINO INT8, 6T, `LATENCY`, `preset: none`), verified `ruff` + `pytest` (89/89 targeted passed; 399/421 full `tests/unit tests/web` with 0 new failures), and wrote `implementation-report.md`.
