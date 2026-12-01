# Leafbot Leaf Detection: End-to-End Implementation Plan for AGY

Version 3, 2026-12-01 (v2: training on Google Colab with checkpoints and auto-resume, one train + compare notebook, web app predicts from trained results; v3: Colab Pro, no data in the repo (Google Drive only), synthetic smoke test, permission mode for Claude and AGY). Companion to `leaf-detection-pipeline-plan.md` (the design). This file is the build order: what AGY implements, in which order, how each step is checked, and which guides must be written along the way.

- **Input:** a single image, an image folder, a video file, or a live camera.
- **Output:** trained and exported leaf detection models, evaluation reports comparing all methods, and a web app that shows the results (live camera, uploaded image or video, side-by-side model comparison, leaderboard).

Workflow (unchanged): Claude plans → AGY implements one phase → Claude reviews → AGY fixes (max 3 rounds) → the boss approves. Each phase ends with a handoff folder `docs/superpowers/handoffs/<YYYY-MM-DD>-<phase>/`. No commit, push, PR, or merge without the boss's approval.

---

## 0. Ground rules for AGY

Copy Appendix A into `CLAUDE.md` so AGY picks it up automatically. Summary:

1. Code, comments, docs, and commit messages in English.
2. Python 3.11, type hints everywhere, `ruff` for lint and format, `pytest` for tests.
3. Never read, train on, or tune with `data/**/splits/test.txt` before the freeze phase (P9). The test split is opened once.
4. Every number in a report must come from a run folder in `runs/` that contains `run.json` (git SHA, config hash, weights hash, dataset version, hardware). Never type a metric by hand.
5. Each task is done only when its "Done when" checks pass and the commands' output is pasted into the phase handoff report.
6. If something in this plan is wrong or impossible, stop and write it in the handoff report under "Deviations". Do not silently change the design.
7. **No data in the codebase.** Datasets, exports, weights, runs, and recordings live only under `ARTIFACT_ROOT` on Google Drive (`MyDrive/leafbot/`; on the laptop, a Google Drive for desktop folder). The repo holds code, configs, dataset cards (`datasets/<name>.yaml`: source URL, license, version, sha256), split lists, and docs. `data/`, `weights/`, `runs/`, `recordings/` stay in `.gitignore` as a safety net. Tests use synthetic data generated at runtime, never real images.
8. **Permission mode.** Claude runs with `claude --dangerously-skip-permissions`, and AGY runs in its equivalent auto-approve mode, so neither stops to ask before running commands. Because nothing blocks a harmful command in this mode: (a) run only inside the project folder or on Colab, never on a machine holding important credentials; (b) no tokens or passwords in the repo or in notebooks, use Colab Secrets / environment variables; (c) the rule "no commit, push, PR, or merge without the boss's approval" still applies and must be followed by the agent itself; (d) never delete anything under `ARTIFACT_ROOT` except temporary smoke-test folders.

---

## 1. Target repository layout

```
leafbot-vision/
  CLAUDE.md
  datasets/                 # dataset cards only (yaml), no images
  pyproject.toml            # package "leafbot", extras: [train], [web], [trt], [mmdet]
  README.md
  configs/
    pipeline/  detectors/  train/  sweeps/  perturb/  cameras/
  leafbot/
    core/        types.py  registry.py  config.py  pipeline.py  timing.py
    sources/     image.py  folder.py  video.py  camera.py  replay.py  recorder.py
    preprocess/  basic.py  clahe.py  whitebalance.py  gamma.py  retinex.py  denoise.py  exg_mask.py  quality.py
    roi/         full.py  static.py  vegetation.py  tiling.py
    detectors/   classical_exg.py  ultralytics_det.py  rfdetr_det.py  mmdet_det.py  onnx_det.py  trt_det.py  tta.py
    postprocess/ filters.py  merge.py           # NMS, WBF
    tracking/    iou_tracker.py  bytetrack.py
    confidence/  calibrate.py  reject.py
    crops/       selector.py
    sinks/       jsonl.py  overlay.py  video_writer.py  mqtt.py  websocket.py
    data/        download.py  convert/  dedup.py  manifest.py  splits.py  stats.py  export_yolo.py  export_coco.py  sample_frames.py  prelabel.py
    storage.py   # artifact root (Drive on Colab, synced folder on laptop), atomic copy
    train/       train.py  run_state.py  checkpoint_sync.py  queue.py  ultralytics_train.py  rfdetr_train.py  mmdet_train.py  registry.py
    eval/        coco_eval.py  slices.py  negatives.py  bench.py  robust.py  video_eval.py  calibration.py  compare.py  gallery.py  sweep.py
    export/      onnx_export.py  trt_build.py
    web/         app.py  api/  services/  static/  templates/
    testing/     synth.py  smoke.py      # synthetic data + `leafbot smoke`
    cli.py       # `leafbot ...` entry point (Typer)
  notebooks/     leafbot_train_compare.ipynb   # Colab: train + compare
  tests/
  docs/          (guides, section 4)
  # no data/, weights/, runs/, recordings/ in the repo: they live under ARTIFACT_ROOT (MyDrive/leafbot/)
```

---

## 2. Phases and tasks

Days refer to the 14-day schedule in the design plan. Each task lists the files, what to build, and how it is checked.

### P0. Bootstrap (day 1)

| Task | Build | Done when |
|---|---|---|
| P0.1 Repo skeleton | Layout above, `pyproject.toml` with extras, `.gitignore`, `ruff` config, `pytest` config, empty modules with docstrings | `pip install -e .[train,web]` works; `ruff check .` and `pytest` pass (0 tests is fine) |
| P0.2 Environment | Two environments: **Colab** (training, `[train]` extra) and **laptop** (inference and web, `[web,trt]` extras). `docs/SETUP.md` covers both; `scripts/check_env.py` prints Python, torch, CUDA, GPU name, VRAM, OpenCV, onnxruntime providers, TensorRT (if present), and whether `ARTIFACT_ROOT` is reachable | Script runs on Colab and on the laptop; both outputs pasted in handoff |
| P0.3 Config system | `core/config.py`: YAML files loaded into pydantic models; `--set key=value` overrides from CLI; config hash (sha256 of the resolved config) | Unit test: same config gives same hash; override changes hash |
| P0.4 CLI shell | `leafbot` Typer app with subcommands stubbed: `run`, `data`, `train`, `eval`, `export`, `web` | `leafbot --help` lists all subcommands |

### P1. Core pipeline and inputs (days 1–2)

| Task | Build | Done when |
|---|---|---|
| P1.1 Types and registry | `Frame`, `Detection`, `FrameResult` (design plan 2.2), and one registry per stage type: sources, preprocess, roi, detectors, trackers, sinks. Plugins register by name | Unit tests for registration and lookup errors |
| P1.2 Sources | `image` (single file), `folder` (sorted, glob), `video` (OpenCV, keeps original FPS and timestamps), `camera` (OpenCV device index or path, set 640×480, `flip_h`, `flip_v`, `rotate` from `configs/cameras/*.yaml`), `replay` (recorded session). All yield `Frame` with `frame_id`, `timestamp`, `session_id`, `camera_id` | Tests with a generated 10-frame video and a 3-image folder; camera source tested manually and logged |
| P1.3 Recorder | Writes frames from any source to `recordings/<session>/` as JPEG + `index.csv` (frame_id, timestamp) | Recording then replaying gives identical frames and timestamps |
| P1.4 Pipeline runner | `core/pipeline.py`: source → preprocess → roi → detector → postprocess → tracker → confidence → crops → sinks. Per-stage timing in `timings_ms`. Two modes: `sync` (evaluation, every frame) and `realtime` (capture thread + size-1 queue, drops stale frames, counts drops) | Test with a dummy detector that returns fixed boxes; timings present for every stage |
| P1.5 Sinks | `jsonl` (output contract from design 2.3, with `schema: 1`), `overlay` (boxes, track id, confidence, reject reason, FPS), `video_writer` (MP4 of overlays) | Running `leafbot run --source video:<synthetic clip from leafbot.testing.synth> --detector dummy` writes JSONL and MP4 |
| P1.6 Synthetic data and smoke command | `leafbot/testing/synth.py` and `leafbot smoke --level cpu` (section 3, Smoke test); grows with each phase | Smoke passes; repo contains no image files (`git ls-files '*.jpg' '*.png' '*.mp4'` is empty, except docs screenshots) |
| P1.7 Docs | `docs/RUNNING.md`: how to run on image, folder, video, camera; all source options | Commands in the doc were executed and work |

### P2. Data tooling (days 2–4, in parallel with field capture)

| Task | Build | Done when |
|---|---|---|
| P2.1 Downloaders | Runs on Colab. `leafbot data download <name>` for every dataset in design 5.1 A–D that has a public URL, driven by its card `datasets/<name>.yaml`. Downloads to Colab local disk, then stores the original archive under `$ARTIFACT_ROOT/data/raw/<name>/` on Drive, writes `SOURCE.md` (URL, license, date, sha256 of archives). Resumable; skips if already present | Each downloader run once; sha256 recorded |
| P2.2 Converters | `data/convert/`: Pascal VOC (FieldPlant, PlantDoc), Labelbox JSON (RoCoLe), VIA JSON (BRACOT), COCO / PNG instance masks (PhenoBench, GrowliFlower, CropAndWeedAndLeaf, LSC, KOMATSUNA) → one canonical **COCO JSON, single class `leaf`**, keeping masks where they exist. Keep the original class name in an attribute for analysis | Unit test per converter on 2 hand-made samples; visual check: 20 random images per dataset rendered to `runs/data_check/<name>/` |
| P2.3 Inventory | `leafbot data stats` recounts images, boxes, masks, size distribution, image resolutions per dataset; writes `$ARTIFACT_ROOT/data/INVENTORY.md` and a text copy to `docs/DATA_INVENTORY.md` | INVENTORY.md exists; numbers replace the "recount" cells in the design plan |
| P2.4 Frame sampler and dedup | `sample_frames.py`: video → frames at N FPS; `dedup.py`: perceptual hash, groups near-duplicates (Hamming ≤ 6) | Test: duplicated frames are grouped |
| P2.5 Manifest and splits | `manifest.csv` per local dataset (image, plant_id, session_id, lighting, occlusion, background, labeler, label_version). `splits.py`: group split by plant and session, 70/10/20, fixed seed, writes `splits/*.txt` + sha256 | **Leakage test:** no plant_id or dedup group appears in two splits. Test fails the build if violated |
| P2.6 Exporters | COCO → YOLO txt (Ultralytics), COCO → RF-DETR format, COCO → mmdet format. Negatives exported with empty label files. `leafbot data push` zips each export with `SHA256SUMS` to `MyDrive/leafbot/data/exports/<dataset_version>/` | Round-trip test: export then re-import gives the same boxes (within 1 px); export visible on Drive |
| P2.7 Pre-labeling | `prelabel.py`: runs a chosen model (or OWLv2 / Grounding DINO with prompt "leaf") + optional SAM refinement; writes COCO or CVAT/Label Studio import file | Pre-labels open correctly in the chosen labeling tool |
| P2.8 Local data flow | Laptop recorder writes field captures straight into the Drive-synced `$ARTIFACT_ROOT/recordings/`; frame sampling, dedup, and pre-labeling run on Colab; labeling in CVAT (cloud) or Label Studio started from Colab; label exports go back to Drive | One capture session goes from robot to a labeled export on Drive without touching the repo |
| P2.9 Docs | `docs/DATA.md` (download, convert, stats, split, export), `docs/LABELING_GUIDE.md` (rules from design 5.3, with example images good vs bad) | Reviewed by Claude; boss confirms the labeling rules |

### P3. Classical baseline and evaluation harness (days 2–4)

| Task | Build | Done when |
|---|---|---|
| P3.1 Classical detectors | `classical_exg.py` with 4 variants (C0 in design 3.1): ExG+Otsu, ExG−ExR, HSV threshold, + watershed split. Parameters in config | Runs on the sample video at ≥ 30 FPS on CPU |
| P3.2 COCO evaluation | `coco_eval.py` with pycocotools: mAP@0.5, mAP@0.5:0.95, P/R at operating threshold, small/medium/large recall; `ignore` regions respected | Matches pycocotools reference on a toy set to 4 decimals |
| P3.3 Slices and negatives | Metrics per manifest tag (lighting, occlusion, background, session); FP per image on negatives | Slice table appears in `metrics.json` |
| P3.4 Benchmark | Laptop only (refuses to run on Colab unless `--allow-cloud` for debugging). `bench.py`: 50 warm-up + 500 frames at 640×480, p50 / p95 per stage and end to end, FPS, peak VRAM, CPU %, GPU temp, dropped frames | Bench of C0 recorded |
| P3.5 Compare and gallery | `compare.py` merges `metrics.json` files into `reports/leaderboard.md` + CSV, highlighting targets (mAP@0.5 ≥ 0.85, ≥ 10 FPS); `gallery.py` writes top-N FP/FN overlays | First leaderboard row (C0) exists |
| P3.6 Run records | Every eval writes `runs/eval/<date>_<name>/run.json` (git SHA, config hash, weights hash, dataset version, hardware, library versions) | Test: run folder without run.json fails `compare` |
| P3.7 Docs | `docs/EVALUATION.md`: metrics meaning, commands, how to read the leaderboard and gallery | Done |

### P4. Colab training with checkpoints, train + compare notebook, S1–S2 (days 3–6)

All training runs on Google Colab. Everything training produces lives on Google Drive under `MyDrive/leafbot/` (layout in design plan 3.8). The laptop only runs inference and the web app.

| Task | Build | Done when |
|---|---|---|
| P4.1 Artifact store | `leafbot/storage.py`: one `ARTIFACT_ROOT` (Drive path on Colab, a synced local folder on the laptop), path helpers for runs / eval / registry / queue, atomic copy (temp file + rename), sha256 helper | Unit tests: atomic copy never leaves a partial file when interrupted mid-write (simulated) |
| P4.2 Run identity and status | `train/run_state.py`: `run_id` = short hash of the resolved run config; `status.json` with `pending / running / interrupted / done / failed`, current epoch, heartbeat timestamp; heartbeat thread every 2 min; runs with heartbeat older than 30 min are treated as `interrupted` | Unit tests for every status transition, including the stale-heartbeat case |
| P4.3 Checkpoint sync | Per-framework hooks that copy `last.pt`, `best.pt`, `results.csv`, `status.json` to Drive at the end of every epoch, plus `epoch_<NNN>.pt` every 10 epochs keeping the last 3. Ultralytics: `on_fit_epoch_end` / `on_model_save` callbacks; RF-DETR: its epoch callback or checkpoint directory watcher; MMDetection: `CheckpointHook` with `out_dir` | After 3 epochs, Drive holds all files and `results.csv` has 3 rows |
| P4.4 Unified train with auto-resume | `train/train.py: train(run_cfg, resume="auto")`. `auto` = resume from Drive `last.pt` if present, else start (fine-tune runs start from the public-pretrain `best.pt`). Wrappers: `ultralytics_train.py` (YOLO26 / YOLO11 / YOLOv8 / YOLO26-seg, `resume=True`), `rfdetr_train.py` (`resume=` checkpoint), `mmdet_train.py` optional (`--resume`). Same recipe for all models: epochs, imgsz, default aug, F1 flip, seed; batch picked automatically from GPU memory | YOLO26n and RF-DETR-N each trained end to end on Colab |
| P4.5 Kill-and-resume test | Start a short run (e.g. 6 epochs on a small subset), kill the runtime after epoch 3, run the notebook again | Training continues at epoch 4 (not 1); `results.csv` has no duplicated or missing epochs; final `best.pt` loads. Also: if `last.pt` is corrupted, falls back to the newest `epoch_<NNN>.pt` and logs it. Output pasted in handoff |
| P4.6 Training queue | `train/queue.py`: `leafbot train queue --sweep configs/sweeps/<name>.yaml` expands the sweep into run configs, writes `queue/<name>.json`, then processes runs in order: skip `done`, resume `interrupted`, start `pending`. After each run: evaluate on val (P3 harness), fit calibrator (P6.3 when ready), export ONNX, add to the registry. Safe to call again at any time | Running the queue twice in a row does no duplicate work |
| P4.7 Detector backends | `Detector` implementations for every family (load, warmup, batched detect, `info()` with params, FLOPs, license, weights hash) | **Contract tests** pass for every registered detector |
| P4.8 Model registry | `MyDrive/leafbot/registry/models.yaml`: id, family, size, imgsz, run_id, `best.pt` path, ONNX path, sha256, calibrator, dataset version, key val metrics, GPU type, train time. `leafbot models list` and `leafbot models sync --to <laptop folder>` (copies only registry + chosen weights) | Laptop lists the same models as Colab after sync |
| P4.9 Train + compare notebook | `notebooks/leafbot_train_compare.ipynb` (section 2.1 below). Thin: every cell calls package functions or the CLI; no training logic in the notebook | Notebook runs top to bottom on a fresh Colab runtime; running it again after a disconnect resumes instead of restarting |
| P4.10 S1–S2 sweeps | Tier 1 models first (design 3.1), then Tier 2 if GPU hours allow; S2 input-size sweep for top 3 | Leaderboard on Drive has every finished run |
| P4.11 Docs | `docs/TRAINING.md` (Colab setup, Drive layout, queue, resume, what to do after a disconnect, GPU-hour tracking), `docs/ADDING_A_METHOD.md` | A new dummy backend added and trained through the queue by following only the docs |

#### 2.1 Notebook `leafbot_train_compare.ipynb`

One notebook does both training and comparison. Sections (each a cell or small group, with Colab form fields for settings):

| # | Section | What it does |
|---|---|---|
| 0 | Settings | Form fields: `sweep` (e.g. `s1_models_tier1`), `dataset_version`, `retry_failed`, `max_hours` (stop starting new runs after this), `git_ref` |
| 1 | Setup | Mount Drive, clone or pull the repo at `git_ref`, `pip install -e .[train]`, print GPU type and free VRAM |
| 1b | Smoke test | `leafbot smoke --level colab`; stop here if it fails |
| 2 | Data | Copy the dataset export from Drive to `/content`, verify `SHA256SUMS`, print image counts per split |
| 3 | Queue status | Table of the sweep's runs: status, epoch, best val mAP@0.5, minutes per epoch, estimated hours left for the queue |
| 4 | Train | `leafbot train queue --sweep ...` with live log; stops cleanly when `max_hours` is reached so the next session continues |
| 5 | Evaluate | Val evaluation for every `done` run that has no `metrics.json` yet |
| 6 | Compare | Leaderboard table (sortable), mAP@0.5 vs FLOPs and vs laptop latency (if benchmarked) scatter with the 10 FPS line, PR curves of the top 5, per-slice table, training curves from `results.csv`, failure galleries inline |
| 7 | Register and export | ONNX export + calibrator for selected runs; update `registry/models.yaml` |
| 8 | Quick preview (optional) | Start the web app inside Colab (`google.colab.output.serve_kernel_port_as_window(8000)`) to try Image and Video pages on a chosen model. No camera on Colab |

### P5. Preprocessing, ROI and flip experiments S3–S5 (days 6–8)

| Task | Build | Done when |
|---|---|---|
| P5.1 Preprocess plugins | P0–P6 from design 3.4, each a plugin with config, applied identically in training (via a dataset transform / pre-rendered copy) and inference | Unit test per plugin (shape, dtype, deterministic); latency of each recorded |
| P5.2 ROI plugins | R0–R4 from design 3.5: full, static polygon from camera config, vegetation box, tiling with NMS/WBF merge. Detections mapped back to full-frame coordinates | Test: a box detected in a tile maps to the correct full-frame position; metrics scored on full-frame GT |
| P5.3 Flip | Training flip options F0–F3 in train configs; `tta.py` for T1 (original + horizontal flip, WBF merge) | TTA test: flipped image gives mirrored boxes before merge |
| P5.4 Run sweeps | S3, S4, S5 sweeps on val through the Colab queue and notebook; summary section in `reports/leaderboard.md` per stage with winner and why | Leaderboard has every variant as one row |

### P6. Postprocess, tracking, confidence, crops (days 6–8)

| Task | Build | Done when |
|---|---|---|
| P6.1 Filters | Score, size, ROI, truncation flag | Unit tests |
| P6.2 Tracker | IoU tracker (no deps) and ByteTrack; per-track EMA confidence; k-of-n acceptance | `video_eval.py` reports ID switches / 100 frames and flicker rate on a recorded clip |
| P6.3 Calibration | Temperature / isotonic fit on val detections (runs in the Colab queue after each training run); saved next to weights and listed in the registry; ECE + reliability diagram | ECE before and after appears in metrics |
| P6.4 Reject | Leaf-level and frame-level rules with reason codes (design 6); threshold picked on val so accepted errors ≤ 5% | Risk-coverage curve and AURC reported |
| P6.5 Crop selector | Up to 5 crops per frame, padding, optional mask background removal, batched for T2 | Test: never more than 5, never truncated leaves when disabled |

### P7. Export and edge runtime (days 9–11)

| Task | Build | Done when |
|---|---|---|
| P7.1 ONNX export | Done on Colab by the queue for every finished run → ONNX (opset 17), with a numerical check against PyTorch | Max box difference < 1 px on 20 val images |
| P7.2 TensorRT | FP16 engine built on the laptop from the synced ONNX (engines are GPU-specific, never built on Colab); `trt_det.py` backend; fallback chain TensorRT → ONNX Runtime CUDA → ONNX Runtime CPU | Bench shows each backend; engine version info in `run.json` |
| P7.3 Real-time runner | Threaded capture, size-1 queue, dropped-frame count; power-mode note in bench | End-to-end ≥ 10 FPS at 640×480 for the chosen config; p95 reported |
| P7.4 MQTT sink | Publishes the output contract to `leafbot/vision/leaves`; broker host in config; reconnects on drop | Message received by `mosquitto_sub` on the laptop |
| P7.5 Docs | `docs/DEPLOY_EDGE.md`: export, engine build, power settings, fallback, MQTT | Done |

### P8. Web app (days 8–11)

Stack: **FastAPI** backend + plain HTML / CSS / JavaScript frontend served by FastAPI (no build step, no Node). Runs on the laptop, works offline, opened at `http://localhost:8000` (or from another device on the same network).

**The web app only uses results produced by training.** It never trains. Its model list comes from `registry/models.yaml` (synced from Drive with `leafbot models sync`), and each model is loaded from its registered weights (TensorRT engine if built on the laptop, else ONNX, else `best.pt`) together with its calibrator and thresholds. Models without a `done` status and val metrics are not shown. The Leaderboard and Models pages read the synced `reports/` and `runs/eval/` folders.

**Pages**

| Page | What it shows |
|---|---|
| Live | Camera stream with overlays (MJPEG), model selector, pipeline toggles (preprocess, ROI, TTA, tracker), live FPS and per-stage latency, table of current leaves (id, confidence, status, reject reason, side when T2 exists), start/stop recording |
| Image | Upload one or more images → overlay result, leaf table, download JSON |
| Video | Upload a video → background job with progress bar → playable result video with overlays, per-frame JSONL download, summary (leaves per frame, mean confidence, reject rate, FPS) |
| Compare | Same image / video / recording run through 2 models (or 2 configs) side by side, with their metrics |
| Leaderboard | `reports/leaderboard.md` data as a sortable table, filters by stage (S1–S6), links to each run's gallery, PR curve, reliability diagram |
| Models | Registry: family, size, imgsz, params, FLOPs, license, weights hash, val metrics, training curves (from `results.csv`), GPU and training time, laptop bench results; button to set the default model for Live |

**API**

```
GET  /api/models                          # trained models from the synced registry
POST /api/models/sync                     # pull registry and chosen weights from the artifact root
GET  /api/configs                         # available pipeline configs and plugin options
POST /api/infer/image                     # multipart: file(s), model_id, overrides → results JSON + overlay PNG
POST /api/jobs/video                      # multipart: file, model_id, overrides → {job_id}
GET  /api/jobs/{job_id}                   # status, progress
GET  /api/jobs/{job_id}/video             # result MP4
GET  /api/jobs/{job_id}/results.jsonl
POST /api/live/start                      # {source: "camera:0" | "video:<path>" | "replay:<session>", model_id, overrides}
POST /api/live/stop
GET  /api/live/stream.mjpg                # overlay stream
WS   /ws/live                             # per-frame FrameResult JSON (output contract)
POST /api/live/record                     # start / stop recorder
GET  /api/leaderboard                     # parsed from runs/ via compare.py
GET  /api/runs/{run_id}                   # metrics.json, plots, gallery images
```

**Rules**

- Only one model resident on the GPU at a time (4 GB VRAM); switching models unloads the previous one. Keep an LRU cache of 2 only if VRAM allows.
- Inference runs in a worker thread, never in the request handler; video jobs go through a simple in-process job queue (one at a time).
- The web app calls the same `Pipeline` class as the CLI. No separate inference code.
- Upload limits: images ≤ 20 MB, video ≤ 500 MB; files saved under `runs/web/<date>/`.

| Task | Build | Done when |
|---|---|---|
| P8.1 Backend services | Pipeline service (load, switch model, run), job queue, live session manager | Unit tests with FastAPI TestClient for every endpoint, using the dummy detector |
| P8.2 Pages | Live, Image, Video, Compare, Leaderboard, Models | Manual test checklist in handoff with screenshots of each page |
| P8.3 End-to-end smoke test | Extends `leafbot smoke` and `tests/e2e/test_web_smoke.py`: start app, upload a synthetic image and the synthetic 5 s video, read results, open live stream from `video:` source | Passes in CI-less local run |
| P8.4 Docs | `docs/WEB_APP.md`: start command, each page, API reference, troubleshooting (camera busy, VRAM full, slow FPS) | Done |

### P9. Freeze, final test, handover (days 12–14)

| Task | Build | Done when |
|---|---|---|
| P9.1 Freeze | `freeze.yaml`: dataset version, split hashes, weights hash, calibrator, thresholds, pipeline config, library versions, hardware | Boss approves the freeze |
| P9.2 Final test | Single run on `test` split + negatives + bench; `reports/FINAL.md` with acceptance table (mAP@0.5, FP/img, p50/p95 latency, FPS, ECE, reject rate), slices, failure gallery | Report generated from run folders only |
| P9.3 Field run | Full system on the robot with recorder on; results viewed in the web app (Replay) | Recording + JSONL archived |
| P9.4 Handover | `README.md` quick start; `docs/TROUBLESHOOTING.md`; `docs/REPRODUCE.md` (re-run the final test from scratch) | Someone follows REPRODUCE.md and gets the same numbers within noise |

---

## 3. Testing summary

| Level | What | Where |
|---|---|---|
| Unit | Config hash, registry, each source, converters, splits leakage, exporters round trip, each preprocess / ROI plugin, TTA mirror, filters, tracker, calibration, reject rules | `tests/unit/` |
| Contract | Every registered detector: types, coordinate range, determinism, `info()` | `tests/contract/` |
| Metric reference | COCO eval equals pycocotools on a toy set | `tests/unit/test_coco_eval.py` |
| API | Every endpoint with dummy detector | `tests/web/` |
| Smoke | Synthetic data through the whole chain: pipeline → train → resume → eval → export → registry → web (see below) | `leafbot smoke`, `tests/e2e/` |

No image or video files are committed, not even for tests: every test asset is generated by `leafbot/testing/synth.py`.
### Smoke test (no real data needed)

The smoke test checks the whole chain end to end using only **synthetic data generated at test time**, so the repo never contains images.

- `leafbot/testing/synth.py` generates a tiny labeled dataset: green leaf-shaped ellipses (random size, angle, overlap, shade) on a brown soil texture with random lighting, plus leaf-free negatives and a 5 s synthetic video. Output is COCO + YOLO exports in a temp folder. Seeded and deterministic.
- `leafbot smoke --level cpu` (any machine, about 2–3 min): generate data → run the pipeline on image, folder, and video sources with the classical detector → train YOLO26n for 1 epoch at imgsz 160 on CPU → stop, then resume to epoch 2 → evaluate → export ONNX → register into a temporary registry → web API predicts an image and a video through FastAPI TestClient.
- `leafbot smoke --level colab` (notebook cell "Smoke test", GPU, about 5–10 min): same chain at imgsz 320 for 3 epochs on GPU, with the checkpoint going to a temporary folder on Drive and a real kill-and-resume (the cell interrupts training after epoch 1 and starts it again).
- Run `--level cpu` after every phase from P1 on, and `--level colab` before every long Colab training session. Both must pass before a handoff.

| Level | What it proves |
|---|---|
| cpu | Code paths connect: sources → pipeline → train → resume → eval → export → registry → web |
| colab | The same on the real training environment, including Drive checkpoints and resume after a real interruption |


---

## 4. Guide set (bộ hướng dẫn) to be written

| Guide | Audience | Written in phase | Contents |
|---|---|---|---|
| `README.md` | everyone | P0, final in P9 | What it is, 5-minute quick start (install, download a model, run on a video, open the web app) |
| `docs/SETUP.md` | developer | P0 | Python / CUDA / driver versions, install with extras, `check_env.py`, common install errors |
| `docs/RUNNING.md` | operator | P1 | Running on image, folder, video, camera, replay; camera config and flips; recording |
| `docs/DATA.md` | developer | P2 | Download, convert, inventory, local capture protocol, manifest fields, splits, exports |
| `docs/LABELING_GUIDE.md` | labelers | P2 | Label rules with picture examples, tags, double-check procedure, agreement target |
| `docs/TRAINING.md` | developer | P4 | Train any model locally or on Colab, VRAM settings, resume, register weights |
| `docs/EVALUATION.md` | developer, reviewer | P3 | Metrics, sweeps, leaderboard, galleries, rules about the test split |
| `docs/ADDING_A_METHOD.md` | developer | P4 | Adding a detector, preprocessing, or ROI plugin in 4 steps, plus contract tests |
| `docs/DEPLOY_EDGE.md` | operator | P7 | ONNX / TensorRT, power settings, real-time runner, MQTT |
| `docs/WEB_APP.md` | operator | P8 | Pages, API, troubleshooting |
| `docs/REPRODUCE.md` | reviewer | P9 | Re-run the final evaluation from a clean machine |
| `docs/TROUBLESHOOTING.md` | everyone | P9 | Camera not found, CUDA OOM, low FPS, TensorRT build errors, MQTT not connecting |

Each guide is executed by AGY while writing it (commands copied from a real terminal), and Claude checks it during review.

---

## 5. Phase handoff template

Each phase ends with `docs/superpowers/handoffs/<YYYY-MM-DD>-<phase>/report.md`:

```markdown
# Handoff: <phase>
## Done
- task id: what was built (files)
## Checks
- command → pasted output (tests, lint, benchmarks)
## Results
- links to run folders / leaderboard rows (no hand-typed numbers)
## Deviations from plan
- what and why
## Open issues / questions for the boss
```

---

## 6. Day-by-day mapping

| Day | Phases |
|---|---|
| 1 | P0, start P1 |
| 2 | P1, start P2 and P3 |
| 3–4 | P2, P3; first local data labeled; test split locked end of day 4 |
| 3–6 | P4 (Colab queue, notebook, kill-and-resume test, S1 and S2 sweeps) |
| 6–8 | P5, P6 |
| 8–11 | P8 web app (starts on the dummy detector earlier if AGY has slack) |
| 9–11 | P7 export and real-time |
| 12 | P9.1–P9.2 freeze and final test |
| 13 | P9.3 field run |
| 14 | P9.4 handover, demo through the web app |

Cut order if late: P4.3 RTMDet, m / l model sizes, Retinex and tiling variants, Compare page, perturbation suite. Never cut: leakage test, test-split rule, bench, reject state, Live and Video pages.

---

## 7. Who does what, and Claude's review checklist

- **AGY** implements every task, runs the checks, runs the Colab notebook, and writes the phase handoff report.
- **Claude** reviews each handoff (code, tests, outputs, run folders) and replies with: approve, or a numbered fix list. Max 3 fix rounds per phase; after that the open points go to the boss.
- **The boss** approves each phase, the freeze (P9.1), and every commit / push / merge.

Claude checks in every review:

1. Every "Done when" check has real pasted output, not a description.
2. Tests and lint pass; new code has tests; contract tests cover any new detector.
3. No method-specific if/else in the pipeline; new methods are registered plugins with configs.
4. No use of the test split before P9; leakage test still passes.
5. Every number in reports traces to a run folder with `run.json`.
6. Docs for the phase were followed literally and work.

Extra checks for the training phase (P4) and anything touching Colab:

7. Kill-and-resume test output shows training continued from the next epoch, with no duplicated epochs in `results.csv`.
8. Checkpoint copies to Drive are atomic; corrupted `last.pt` falls back to the newest snapshot.
9. Re-running the notebook or the queue never retrains a `done` run and never creates a second run for the same config.
10. The notebook has no training logic of its own; it only calls package code.
11. Registry entries have weights, sha256, calibrator, val metrics, dataset version; the laptop can sync and load them.

Extra checks for the web app (P8):

12. The web app uses the same `Pipeline` class as the CLI and only models from the registry.
13. Image, Video, and Live (with a `video:` source) work end to end in the smoke test; switching models frees GPU memory.

---

## Appendix A. Block to paste into CLAUDE.md for AGY

```markdown
## Leafbot vision: rules for the implementer

- Follow docs/plans: leaf-detection-pipeline-plan.md (design) and agy-implementation-plan.md (build order). Work one phase at a time, in order.
- English only in code, comments, docs, commit messages.
- Python 3.11, type hints, ruff, pytest. Every task must pass its "Done when" checks.
- Never open, train on, or tune with any `splits/test.txt` before phase P9. Use `val` for every decision.
- Every reported number comes from a run folder with run.json. Never type metrics by hand.
- All new methods (detector, preprocess, ROI, tracker, sink) are plugins registered by name and selected by YAML config. Do not add if/else on method names in the pipeline.
- The CLI, the evaluation harness, and the web app all use the same Pipeline class.
- No data in the repo: datasets, weights, runs, recordings live only under ARTIFACT_ROOT (MyDrive/leafbot/). Tests use synthetic data from leafbot/testing/synth.py.
- Run `leafbot smoke --level cpu` before every handoff; run `--level colab` before long training sessions.
- Permission mode: this agent runs without permission prompts (Claude: --dangerously-skip-permissions; AGY: auto-approve). Work only inside the project folder or Colab, keep secrets in Colab Secrets / env vars, never delete anything under ARTIFACT_ROOT except smoke-test temp folders.
- All training runs on Google Colab through `leafbot train queue` and notebooks/leafbot_train_compare.ipynb. Checkpoints go to MyDrive/leafbot/ every epoch; training must always resume from the latest checkpoint after a disconnect. Never train on the laptop.
- The web app and laptop pipeline load models only from the synced registry (registry/models.yaml). Latency is benchmarked on the laptop only.
- Claude reviews every phase handoff; fix its numbered list before moving on (max 3 rounds).
- Do not commit, push, open PRs, or merge without explicit approval from the boss.
- End each phase with a handoff report in docs/superpowers/handoffs/<YYYY-MM-DD>-<phase>/report.md using the template in the plan. List deviations instead of silently changing the design.
- Current phase: P0. (Update this line at each handoff.)
```
