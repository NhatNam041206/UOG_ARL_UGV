# Handoff: P8 (web app)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P8`, branch `phase/P8`, base `main` ae3e3ed. Nothing committed, pushed, tagged, or merged.

Note on hand-over: AGY ran out of quota mid-phase. This round continued the files already on disk (no rewrite). Changes made in this round are listed under "Done" as "this round".

## Done

- **P8.1 Backend services** (`leafbot/web/`)
  - `app.py`: FastAPI factory `create_app(artifact_root, configs_root)`, six page routes, `/static` mount, `/` redirects to `/live`.
  - `api/routes.py`: every endpoint in the plan API list, plus `/api/compare`, `/api/jobs`, `/api/models/{id}/default`, `/api/live/status`, `/api/web-assets/*`, `/api/runs/{id}/asset/*`. The `/ws/live` WebSocket sends `heartbeat` messages while idle.
  - `services/pipeline_service.py`: loads only registry models (`status == done` and non-empty `val_metrics`) through `leafbot.train.registry`. Weight order: TensorRT `.engine` (if the `trt` plugin exists) → ONNX → `best.pt`. Inference runs on one worker thread. Upload limits: 20 MB image, 500 MB video, checked both by the route and by the service.
  - `services/job_queue.py`: in-process video job queue, one job at a time, with progress, `overlay.mp4`, `results.jsonl`, `summary.json`.
  - `services/live_manager.py`: live session (MJPEG, WebSocket telemetry, recorder). Starts the `Pipeline` in `realtime` mode.
  - `services/pacing.py`: `PacedSourceWrapper`. Wraps a `video:` or `replay:` source inside `web/services`, so core is untouched. It paces frames by their timestamps (FPS from `frame.meta["fps"]`), with a `speed_multiplier` and an optional loop.
  - `services/runs_service.py`: reads `runs/eval/*/metrics.json` through `compare._load_leaderboard_row`, `run.json`, `results.csv`, and gallery files. Asset paths are checked to stay inside the run folder.
- **P8.2 Pages** (`leafbot/web/templates/*.html`, `static/*.js`, `static/app.css`): Live, Image, Video, Compare, Leaderboard, Models. Plain HTML/CSS/JS, no build step.
- **P8.3 Smoke and e2e**
  - `leafbot/testing/smoke.py`: three web steps appended at the end (12 `web_infer_image`, 13 `web_video_job`, 14 `web_live_stream`), run through FastAPI `TestClient`. The live step opens `video:` from the synthetic 5 s clip with `speed_multiplier=5`, so the test is fast.
  - `tests/e2e/test_web_smoke.py`: end-to-end web test.
- **P8.4 Docs**: `docs/WEB_APP.md` (start command, pages, API table, runtime rules, troubleshooting).
- **Web subcommand**: `leafbot/cli.py` `web` with `--host`, `--port`, `--artifact-root`, `--reload`.
- **Tests**: `tests/web/test_api_endpoints.py` (every endpoint, switching, limits, video job, live MJPEG/WS/record/stop, leaderboard, pacing), `tests/web/test_pages_and_static.py` (every page 200, every `/static/*` reference resolves, `node --check` on every JS file).

### This round (fixes and additions)

1. **One model slot for all three paths.** Before this round, only image inference counted as "the" resident model. A video job or a live session built its own `Pipeline` outside the service, so two models could be on the GPU at once. Now `PipelineService` has a claim/release slot (`acquire_slot`, `release_slot`, `slot_owner`). Image inference, video jobs, and live sessions each claim it. If it's held, the other request gets **HTTP 409** naming the holder. A non-owner cannot release it. Live releases its slot in the loop thread's `finally` and uses a per-session owner token, so a stale thread cannot free a newer session's slot.
2. **Live closes its pipeline.** `LiveSessionManager._run_loop` previously never called `pipeline.close()`, so the source and detector were only freed by garbage collection. It now closes the pipeline on exit.
3. **New test** `test_single_model_slot_busy_returns_409_for_every_entry_point` (image, video submit, live start → 409; non-owner release does nothing; after release, image → 200).
4. Removed an unrelated stray assertion from the pacing test and its now-unused import.
5. Docs: "One model slot" rule and the 409 behavior added to `docs/WEB_APP.md` section 4.

## Checks

Run from the worktree root with `PYTHONPATH` set to the root.

`ruff check .`
```
All checks passed!
exit=0
```

`ruff format --check .`
```
154 files already formatted
exit=0
```

`python -m pytest -p no:cacheprovider tests -W ignore -v` (final run, after all changes)
```
tests\web\test_pages_and_static.py ..                                    [100%]

======================= 160 passed in 168.01s (0:02:48) =======================
pytest exit=0
```
Web-related tests: 7 in `tests/web/test_api_endpoints.py`, 2 in `tests/web/test_pages_and_static.py`, 1 in `tests/e2e/test_web_smoke.py`. None are skipped.

`python -m leafbot.cli smoke --level cpu` (final run)
```
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=665083
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
[PASS] train_and_resume_cpu: run_id=yolo26n_5d0a307f1979, imgsz=160, resumed_from=1, final_epoch=2, csv_epochs=2
[PASS] eval_trained_yolo: backend=yolo_ultralytics, mAP@0.5=0.0000
[PASS] export_onnx_and_register: opset=17, max_diff=1.5e-05, synced_id=yolo26n_n_160_5d0a307f1979
[PASS] web_infer_image: model=yolo26n_n_160_5d0a307f1979, overlay_bytes=629503, schema=1
[PASS] web_video_job: job_id=f03a58224601, frames=50, mp4_bytes=633236
[PASS] web_live_stream: source=video:sample.mp4, mjpeg_bytes=70346
Smoke test (cpu) passed: 14/14 checks.
smoke exit=0
```
The `pipeline_video_realtime` line (processed=2, dropped=13) is the unpaced core realtime run that motivated the pacing wrapper. The `eval_trained_yolo mAP@0.5=0.0000` line comes from the existing P4 step after one CPU epoch, not from the web code.

`node --check` (Node v24.14.1) on each file in `leafbot/web/static/`:
```
OK leafbot/web/static/common.js
OK leafbot/web/static/compare.js
OK leafbot/web/static/image.js
OK leafbot/web/static/leaderboard.js
OK leafbot/web/static/live.js
OK leafbot/web/static/models.js
OK leafbot/web/static/video.js
```

Real server launch (not TestClient): `python -m leafbot.cli web --host 127.0.0.1 --port 8765 --artifact-root <scratch>` then curl:
```
/live 200, /image 200, /video 200, /compare 200, /leaderboard 200, /models 200
/static/app.css 200, /static/live.js 200
/api/models 200, /api/configs 200, /api/leaderboard 200
```
The server was stopped afterwards and port 8765 confirmed free.

## Results

- No metrics were typed by hand. The web layer reads `registry/models.yaml`, `runs/eval/*/metrics.json`, and `run.json` from the artifact root. This environment has no Colab-trained runs, so the Leaderboard and Models pages were only exercised with empty or smoke-generated data. Real numbers appear once the boss has synced runs.
- Live was exercised only with a `video:` source (synthetic clip, 10 FPS). **The camera was not tested** (no camera here).
- Latency was not benchmarked here (laptop-only protocol). The web smoke makes no latency claims.

## Manual page checklist (for Claude's browser check)

Nothing below has been run in a browser. Screenshots were not taken (no browser available here). Start with `python -m leafbot.cli web --artifact-root <ARTIFACT_ROOT>` and open `http://127.0.0.1:8000`.

- [ ] **Live** `/live`: model dropdown shows only registry-eligible models. Source `video:<synthetic clip>` → Start: MJPEG overlay appears, FPS near the clip rate (~10), stage-latency table and leaves table fill in. Stop: placeholder returns and status shows "stopped". Start again works.
- [ ] **Live** recording: Start Recording shows the recording directory; Stop Recording shows "Saved recording".
- [ ] **Live** slot: while Live runs, uploading on `/image` shows the 409 message in the alert (not a crash).
- [ ] **Live** camera: `camera:0` shows a clear error message when no camera is attached (NOT tested).
- [ ] **Image** `/image`: upload one image → overlay PNG, leaf table, latency; "Download JSON" saves a file. Upload of more than 20 MB is rejected with a message.
- [ ] **Video** `/video`: upload the synthetic clip → progress bar moves to 100%, result MP4 plays, `results.jsonl` download works, summary shows leaves per frame, mean confidence, reject rate, FPS.
- [ ] **Compare** `/compare`: one image, two different models → two result panels side by side.
- [ ] **Leaderboard** `/leaderboard`: table sorts by each column; stage filter works; the links to gallery, PR curve, and reliability plot appear only when the files exist.
- [ ] **Models** `/models`: model cards with family, size, imgsz, license, weights hash, val metrics; training curve from `results.csv`; "Set default" button persists after reload.
- [ ] **Layout**: at 375 px width there is a 16 px side gutter and no horizontal page scroll on every page. Only one responsive breakpoint exists (900 px) and there is no dark mode (not required by the plan).
- [ ] **Console**: no JavaScript errors on any page.

## Deviations from plan

- **Single model slot (new rule in code).** The plan says "only one model resident at a time; switching unloads the previous one". Image inference switches models as before. Video jobs and live sessions cannot switch models while the other is running, so they return HTTP 409 instead of unloading the other path's model. Reason: unloading a live session's model from another request would break the session. The rule is documented in `docs/WEB_APP.md`.
- **Extra endpoints** beyond the plan list: `/api/compare`, `/api/jobs`, `/api/jobs/{id}` is in the plan, `/api/live/status`, `/api/models/{id}/default`, `/api/web-assets/*`, `/api/runs/{id}/asset/*`. `POST /api/live/start` accepts `max_frames`, `loop_video`, `speed_multiplier` (the smoke uses them). Reason: Compare page, Live status polling, and the smoke test.
- **Compare** runs model A and then model B sequentially on the same image, not in parallel. Reason: one resident model.
- **Screenshots** were not taken (the plan asks for them in the checklist). The checklist above is written for Claude's browser check instead.
- **Tests and smoke outside my own file list** (written by AGY before this round, kept because they are needed): `tests/e2e/test_smoke.py` (expected step count changed from 11 to `>= 14`) and `tests/unit/test_train_smoke_levels.py` (mocks `_run_web_smoke_steps` in the colab-level test, so that test does not start a web server). Both changes follow from adding smoke steps 12–14.
- **`leafbot/testing/smoke.py`**: the web steps were appended at the end, as the task asked. Nothing before them changed.
- **Pacing lives in `web/services`** (`pacing.py`), as the task asked. It uses `Pipeline._stop_event`, a private attribute (see Requests to Claude).

## Open issues / questions for the boss

- Not tested: camera, real trained models (no Colab/GPU here), GPU VRAM behavior when switching models, browser behavior (see checklist).
- `node` must be on `PATH` for `test_all_javascript_files_have_valid_syntax`. The test fails rather than skipping when `node` is absent (per the no-skips rule).

## Requests to Claude

These are in `leafbot/core/pipeline.py`, which I did not edit:

1. **Public stop event.** `PacedSourceWrapper` and `LiveSessionManager.start` read `pipeline._stop_event`. A public `Pipeline.stop_event` property (or a `pace` option in realtime mode) would remove that private access.
2. **Realtime pacing of file sources in core (optional).** The web wrapper paces `video:` and `replay:` sources at native FPS. Core realtime mode with an unpaced file source drops almost every frame (smoke line `processed=2, dropped=13`). If the CLI `run --mode realtime` with a file source should also be paced, core needs that option. The web app does not depend on it.
3. **`Pipeline.iter_results` clears `_stop_event` on start.** `stop()` called before the thread starts is lost. The web code calls `stop()` only after the thread starts, so it is not affected today.
4. **Cheaper reconfigure.** Image inference rebuilds a `Pipeline` when the override set changes (each new preprocess/ROI/TTA combination). Not a bug, but a `Pipeline.reconfigure()` would avoid reloading weights on every change.
