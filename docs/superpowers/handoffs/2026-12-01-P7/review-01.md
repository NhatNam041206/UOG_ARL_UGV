# Review 01: P7 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P7 worktree (base `c9cdf0f`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (174 files); 265 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 20 of 20 passed; `p7_onnx_export_box_check` max box diff 8e-06 px over 20 images; `p7_onnx_cpu_pipeline` through the Pipeline; `p7_mqtt_publish` against the in-process broker |
| V3 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty |
| V4 | my own MQTT check: sink pointed at a port nobody listens on, 2000 writes | 0.033 s in total, queue held at its 50-record bound, `connected=False`, `close()` returns in about 2 s: a dead broker never blocks the pipeline |
| V5 | read of the report's negative control and bug list | the box check is not vacuous (a different model fails it); four real bugs were found and fixed by the new tests |

## 3. Notes (not issues)

- **Important correction from the implementer:** `nvidia-smi` shows an NVIDIA GeForce RTX 3050 Ti Laptop GPU and a driver on this machine. Earlier reports from all agents said "no GPU". The GPU is present but unused: torch is `2.9.1+cpu`, ONNX Runtime has only the CPU provider, and TensorRT is not installed. Installing the CUDA stack is a boss decision (OPEN-17 style) and changes the shared Python environment; nothing was installed.
- The CPU benchmark (ONNX, untrained random weights, 640x480) gives 3.3 to 3.6 FPS: below the plan's 10 FPS target, but that target is judged on the GPU path, which is blocked until the stack is installed.
- BLOCKED: TensorRT engine build, the real-validation box check, `mosquitto_sub` on the laptop (Mosquitto not installed), the Colab smoke level.
- MQTT uses QoS 0 by default (QoS 1 is a config option); a boss decision whether the motion module needs QoS 1.
- Merge: `onnx_det` and `trt_det` are registered through `leafbot/detectors/__init__.py`; Claude adds them to the builtin plugin list in `core/registry.py` at merge, as requested.

## 4. Decision

P7 APPROVED. Commit on `phase/P7` and merge into `main`.
