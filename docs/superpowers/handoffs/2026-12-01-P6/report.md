# Handoff: P6 (postprocess, tracking, confidence, crops)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P6`, branch `phase/P6`, base `main` ae3e3ed.
Nothing committed, pushed, tagged or merged. Working tree only.
Implementer: continued from the AGY partial work (see Deviations, item 1).

## Done

- **P6.1 Filters** (`leafbot/postprocess/filters.py`): score floor, size bounds, ROI mask, border truncation flag, NMS, reason codes `LOW_SCORE`, `TOO_SMALL`, `TOO_LARGE`, `OUTSIDE_ROI`. Tests: `tests/unit/test_postprocess_filters.py`.
- **P6.2 Trackers** (`leafbot/tracking/iou_tracker.py`, `bytetrack.py`): `iou` (greedy IoU, `max_age`) and `bytetrack` (two-stage, `track_buffer`), both registered plugins. Per-track EMA of the calibrated score and k-of-n stability. Fixed a long line in ByteTrack stage 2.
- **Stability metrics** (`leafbot/eval/video_eval.py`): ID switches per 100 frames (GT mode and spatial mode), flicker rate, confidence jitter, `evaluate_video_stability` (run folder with `run.json` and `video_metrics.json`). Fixed a bug: the source config was built from the current source's class, so a `video` or `replay` override would fail. It now goes through `SOURCES`.
- **P6.3 Calibration** (`leafbot/confidence/calibrate.py`, `leafbot/eval/calibration.py`): temperature and isotonic calibrators, save and load, ECE with 15 bins and a reliability plot. Matplotlib is now imported lazily, so metrics do not need it.
- **P6.3 run hook** (`leafbot/confidence/run_fit.py`, new; `leafbot/train/queue.py`): after each run's val evaluation, `fit_run_calibration` fits on that run's val detections, saves `runs/train/<run_id>/calibration/calibrator.json`, writes `calibration.json` in the eval folder, and adds `ece_before`, `ece_after`, `aurc_after`, `reject_threshold`, `reject_coverage`, `reject_target_met` to `val_metrics`. The registry entry's `calibrator` field is set. Guarded: it runs only when a val COCO file is given and `detections.json` exists.
- **P6.4 Reject** (`leafbot/confidence/reject.py`, `leafbot/eval/risk_coverage.py`): frame gates `CAMERA_BLOCKED`, `BLURRY_FRAME`, `OVEREXPOSED`, `UNDEREXPOSED`; leaf rules `LOW_SCORE`, `TRUNCATED` (policy), `UNSTABLE_TRACK`; `select_reject_threshold` (lowest threshold with accepted error <= 5%, val only); risk-coverage curve, AURC and E-AURC.
- **P6.5 Crops** (`leafbot/crops/selector.py`): at most `max_per_frame` (default 5) accepted leaves, truncated excluded unless allowed, padding clipped to the frame, optional mask blanking, `batch_crops_for_t2`.
- **Pipeline wiring** (`leafbot/core/pipeline.py`, additive, no if/else on plugin names): calibrator loaded from `confidence.calibrator`; reject policy from explicit config threshold, else calibrator metadata `selected_threshold`, else 0.55; tracker EMA and k-of-n feed the confidence stage; crops use the selector.
- **Docs**: `docs/CONFIDENCE.md` (new). Describes every rule, reason code, threshold precedence and limitation.
- **Smoke**: three P6 steps appended at the end of `run_smoke` (`p6_video_tracking`, `p6_calibration_reject`, `p6_crops`). Step count pins in `tests/e2e/test_smoke.py` and `tests/unit/test_train_smoke_levels.py` changed from 11 to 14.

### Tests added (all synthetic, no real data, no test split)

| File | What it checks |
|---|---|
| `test_postprocess_filters.py` | size boundary (min side 24 kept), TOO_LARGE, border margin 2 px, LOW_SCORE boundary, ROI polygon, NMS at IoU 0.5 vs 0.9, IoU hand value 25/175 |
| `test_tracking_oracles.py` | scripted IoU track: IDs `[1,1,None,None,None,2]` with max_age 2; GT ID switch = 1, 16.6667 per 100 frames; EMA alpha 0.5 on 0.8, 0.4, 0.6 gives 0.8, 0.6, 0.6; k-of-n (3 of 5) stable flags `[F,F,T,T,T,F]`; ByteTrack low-score association `[1,1,None,1,1,None,2]`; flicker 2/3 and jitter 0.2 on a hand-scripted sequence; spatial-mode switch 1 per 2 frames (50/100) and no-switch case |
| `test_calibration_oracles.py` | ECE hand-binned 0.25 (two bins); ECE 0 for perfect calibration; 15-bin count invariant; temperature fit recovers T = 2 within 0.15 on a seeded population (N = 20000) and lowers ECE; `TemperatureCalibrator(2).predict(0.8) = 2/3`; isotonic monotone; save/load round trip; `split='test'` refused for every fit entry point; `match_detections_to_gt_labels` with ignore region |
| `test_risk_coverage_and_reject.py` | AURC 1/3, optimal 0.208333, E-AURC 0.125 on y = [1,0,1,0]; tie case AURC 0.5, E-AURC 0.25; perfect ranking E-AURC 0; threshold 0.7 chosen on a 5-sample set (coverage 0.6); unmet target reported; frame gate reason codes; LOW_SCORE boundary at 0.55; calibrator applied before threshold (0.8 to 2/3); TRUNCATED policy; UNSTABLE_TRACK; frame override |
| `test_crop_selector.py` | cap 5 with 8 leaves; `max_per_frame` 2 and 0; ranking by score then area; truncated excluded and allowed; rejected never cropped; padding 120 px for a 100 px box; clipping to 75 px; mask blanking; T2 batch shapes and dtypes |
| `test_p6_pipeline_wiring.py` | through the real `Pipeline`: metadata threshold 0.5 drives LOW_SCORE; explicit config 0.95 overrides metadata; no calibrator uses 0.55; crop cap through pipeline; EMA stays 0.92 across two matched frames; `evaluate_video_stability` on a 12-frame synthetic clip with run folder |
| `test_queue_calibration_hook.py` | `fit_run_calibration` writes calibrator and metrics (80 samples); no detections returns None; `split='test'` refused before any file is touched; `_post_train_artifacts` with a stubbed evaluator fits the calibrator on val; without a val set the hook does nothing |

## Checks

Commands run from the worktree root with `PYTHONPATH` set to the worktree root.

### `python -m ruff check leafbot tests`
```
All checks passed!
```

### `python -m ruff format --check leafbot tests`
```
150 files already formatted
```

### `python -m pytest -p no:cacheprovider tests -W ignore -q` (final run)
```
........................................................................ [ 33%]
........................................................................ [ 66%]
........................................................................ [100%]
PYTEST_EXIT=0
```
216 tests, all passing. The baseline before my changes (AGY state) was 150 passing, so 66 tests were added. The e2e and unit smoke step-count pins were updated in the same run.

### `python -m leafbot.cli smoke --level cpu`
```
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=643807
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
[PASS] train_and_resume_cpu: run_id=yolo26n_5d0a307f1979, imgsz=160, resumed_from=1, final_epoch=2, csv_epochs=2
[PASS] eval_trained_yolo: backend=yolo_ultralytics, mAP@0.5=0.0000
[PASS] export_onnx_and_register: opset=17, max_diff=1.5e-05, synced_id=yolo26n_n_160_5d0a307f1979
[PASS] p6_video_tracking: frames=20, tracks=3, id_switches_per_100=0.0, flicker_rate=0.0
[PASS] p6_calibration_reject: n=30, ece_before=0.242021, ece_after=0.115837, target_met=True, threshold=0.816211
[PASS] p6_crops: crops=1 (cap 5), frame_status=ok
Smoke test (cpu) passed: 14/14 checks.
SMOKE_EXIT=0
```

Note on the smoke numbers: they come from the synthetic run folder and are printed by the smoke runner, not typed by hand. They are a wiring check on synthetic data (30 synthetic detections; the 20-frame clip has 0 ID switches). They are not evidence of model quality. `mAP@0.5=0.0000` on `eval_trained_yolo` is the existing P4 step on a 160 px, 2-epoch CPU training run, not a P6 result.

## Results

- No real-data or model numbers. All P6 numbers above come from the synthetic smoke run or from the oracle tests.
- Oracle values (hand-computed, asserted in tests): ECE 0.25; AURC 1/3, optimal 0.208333, E-AURC 0.125; EMA 0.8 / 0.6 / 0.6; k-of-n `[F,F,T,T,T,F]`; ID switches 1 (16.6667 per 100 frames); flicker 2/3; jitter 0.2; temperature T = 2 recovered; `T=2` at score 0.8 gives 2/3.
- Run folders for the smoke: `…/leafbot_smoke_*/p6_calibration_eval/` (calibrator.json, calibration.json), `…/p6_video_eval/` (run.json, video_metrics.json). Both live in the smoke temp dir and are removed on exit.
- Not run (no Colab or GPU here): `leafbot smoke --level colab`, any training, the ONNX path for the hook, latency benchmarks on the laptop.

## Deviations from plan

1. **Continuation of AGY work.** The AGY agent left complete modules for P6.1 to P6.5 but no tests, no docs, no queue hook, no smoke steps, and 3 lint errors. I kept its code and reviewed it line by line. I fixed the three lint errors and the `video_eval` source-config bug. Nothing was discarded.
2. **Queue hook goes through a new module.** The hook calls `leafbot/confidence/run_fit.py` (new, owned by P6). `queue.py` only gets one import and one guarded call plus the `calibrator` field. This keeps the queue edit small.
3. **Matplotlib is lazy.** `eval/calibration.py` and `eval/risk_coverage.py` import matplotlib only inside the plot functions. This keeps ECE and AURC importable where matplotlib is not installed.
4. **Calibrator metadata is the carrier for the reject threshold.** The threshold goes into `selected_threshold` only when the 5% target is met. Otherwise the pipeline keeps the configured threshold. This is my choice; the plan does not specify how the threshold reaches the pipeline.
5. **Tracker sees raw scores.** ByteTrack and the IoU tracker associate on the raw detector score, because the tracker runs before calibration. Calibration affects only the threshold and EMA. Documented in `docs/CONFIDENCE.md`.
6. **Smoke step count.** The two pinned counts (11 to 14) are outside my file list (`tests/e2e/test_smoke.py`, `tests/unit/test_train_smoke_levels.py`). They were updated only because the three new smoke steps necessarily change them. See Requests to Claude.
7. **ECE is in-sample.** The val ECE before and after is measured on the same val detections the calibrator was fitted on. It is reported as such; no out-of-fold split was added.

## Results of checks, not run

- `leafbot smoke --level colab` (requires Colab and GPU): not run.
- Any training run: not run.
- Latency of the P6 stages: not benchmarked (laptop only, per CLAUDE.md).
- ID-switch and flicker on a recorded real clip: not run. The metrics are tested on scripted sequences and a synthetic clip only.

## Requests to Claude

1. **CLAUDE.md, current phase line**: update to P6 done, pending review. I did not edit CLAUDE.md.
2. **`leafbot/cli.py`**: add a `video` action to `leafbot eval` that calls `evaluate_video_stability(cfg, clip, out_dir=..., source_type="replay"|"video")`. The plan's section 4.2 lists `leafbot-eval video`, and the CLI has `detect`, `bench` and `compare` only. I did not edit `cli.py`.
3. **Tests in other owned areas**: the two smoke step-count pins changed from 11 to 14 (see Deviations 6). Please confirm this is acceptable.
4. **Calibrator path in the registry**: `train/queue.py` stores `calibrator` relative to `ARTIFACT_ROOT` (`runs/train/<run_id>/calibration/calibrator.json`). The registry sync in `train/registry.py` already resolves it. Please confirm the web app's loader expects the same form.

## Open issues / questions for the boss

- Commit and push: not done, waiting for approval.
- Whether ECE and AURC on val should be reported out-of-fold (split val in halves) before any model is chosen. Currently they are in-sample.
- Whether the 5% accepted-error target should be checked at the frame level as well as the leaf level. Currently leaf-level only.
