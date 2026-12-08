# Review 01: I1 fast CPU detection

Status: CHANGES_REQUIRED (fix round 1 of 3). The engineering and the speed result are accepted.

Verified by Claude myself:
- Re-ran the selected model (yolo26n 512 OpenVINO INT8, 6 threads, same val frames, 60 s, WSL): 92.98 FPS, mean 10.75 ms, p50 10.15, p95 15.39, background CPU 0 % (file bench_i1/claude_verify.json). Matches the report (90.95 FPS).
- metrics.json of the selected, FP32 and ORT FP32 runs: val, 503 images, mAP@0.5 0.8274 (INT8) vs 0.8235 (FP32), as reported.
- Calibration used wsl_v2 images/train (guard rejects val/test paths). New tests 13/13 pass, ruff clean; the extra failures (freeze, colab smoke, JS syntax) are the known worktree/main ones (freeze tests pass on main).

Issues:
- RV01-001 MAJOR (what is timed): the 25 FPS gate is about the L1 system, but bench_cpu.py times only detector.detect(). Measure the real L1 pipeline: leafbot run with a config equal to configs/pipeline/v2_l1_cpu_fast.yaml (folder or video source at 640x480, preprocess none, openvino detector, postprocess, tracker, calibrated confidence, jsonl sink, overlay sink with show false), 60 s sustained, CPU only. Report FPS and p95 per frame and the per-stage split. Gate AC-L1-01 on this number. If it is below 25, say so and give the cost of each stage.
- RV01-002 MAJOR (AC-S0-02 is a release gate and the report shows it failing for the selected model: auto 0.8217 vs none 0.8274, -0.0057 against -0.005). Do not leave a failing gate. The auto routing thresholds (mean_brightness 65/195, overexposed 0.15, blur 25) were design defaults; re-derive them on wsl_v2 TRAIN frames only (never val), so that auto leaves clean frames untouched, then evaluate on val once and record the result. If auto still fails on any shipped config, mark AC-S0-02 FAIL in the report and keep preset none as default; do not hide it.
- RV01-003 MINOR (honest summary): the executive summary says INT8 is better than FP32. mAP@0.5 is +0.0039 but mAP@0.5:0.95 fell 0.6042 -> 0.5799 (-0.0243) and small-leaf recall 0.4545 -> 0.4273 (-0.027). State both in the executive summary; single seed; and say the 'highest of 24' mAP@0.5 gap is within noise.
- RV01-004 MINOR (config must run): configs/pipeline/v2_l1_cpu_fast.yaml points at models/yolo26n_512_ov_int8/model.xml and calibrator.json, which are not in the repo. Add a short documented command (script or docs/LOCAL_WSL.md section) that copies the exported IR and calibrator to models/yolo26n_512_ov_int8/ (git-ignored), and show the config loading and running through leafbot run on the samples folder (6 frames) in the report. Windows-native path must also be stated.

Constraint reminder: no training. Threshold derivation in RV01-002 is not training. Write fix-01.md here, then send the callback with round=fix-01.
