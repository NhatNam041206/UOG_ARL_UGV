# Changelog

Summary of merged phases on `main`, derived from `git log --merges` (dates match merge commits on `main`).

## 2026-12-10
- **`phase/cleanup-docs` (in progress):** Moved derived v2 cards to `datasets/derived/` (fixing 6 dataset-card tests), scrubbed private paths across scripts/docs, declared `openvino>=2024.0` in `pyproject.toml`, improved `install_v2_models.py` missing-source errors, implemented `scripts/summarize_snapshots.py`, fixed I4 macro bootstrap CI, added `docs/PIPELINE_V2.md`, `docs/TRAINING_V2.md`, `docs/MODEL_CARDS.md`, `device_test/`, link-check test, and refreshed Lab screenshot.
- **`phase/l2-l4-models` (`b8d368d`):** Plugged trained I2 (`onnx_species`), I3 (`onnx_unet_box`), and I4 (`onnx_disease`) ONNX models into L2–L4 and Web Lab with `< 2e-6` parity against training eval, `LEAFBOT_V2_MODELS_DIR` + `scripts/install_v2_models.py`, and `webcam_openvino_l2/_l3/_l4.yaml`.
- **`phase/l3-sam` (`ae1e379`):** Verified `sam_box` with real external `mobile_sam.pt` and `sam2.1_t.pt` weights, added non-overlapping encode/decode timing hooks, benchmarked SAM vs GrabCut on CPU (`< 15 FPS` scheduled for SAM -> GrabCut kept as CPU demo fallback), and added `webcam_openvino_l3_mobilesam.yaml`.
- **`phase/train-data` (`239563b`):** Built leakage-verified, `TEST_LOCK`-protected derived sets (`i2_species`, `i3_leafmask`, `i4_disease`) and trained seed-42 I2 MobileNetV4-Conv-S, I3 U-Net ResNet18, and I4 ConvNeXt-Atto models with ONNX exports and one-shot test evals.
- **`phase/l3-seg-demo` (`7f7fbea`):** Added L2–L4 pipeline scaffolding (`level: L1..L4`, `CLASSIFIERS`/`SEGMENTERS`/`HEALTH` registries, orphan-stage guards, `schema: 2` JSONL, synchronous per-track heavy cache, RLE masks, `passthrough_coffee` DEMO, `classical_grabcut`, `sam_box`, overlay mask toggle, and Lab L3 controls).
- **`phase/drive-store` (`598f7f8`):** Added stdlib-only chunked SHA-256-verified Google Drive offload/restore tool (`scripts/drive_store.py`, `docs/DRIVE_STORE(.vi).md`).
- **`phase/lab-modelfix` (`fe8b801`):** Fixed Lab detector model override truth strip, fast local-model default, and classic-page local `models/` listing.

## 2026-12-09
- **`phase/guard2` (`0366077`):** Added optional Guard v2 stages (`person_suppressor`, `box_refiner`, `persistence_gate`, default off) and drawings/synthetic hard-negative audit.
- **`phase/lab-hold` (`036d92c`):** Added Lab `Hold (H)`, auto-hold triggers, live in-memory threshold sliders + score histogram, and held-frame snapshot storage/negative export.

## 2026-12-08
- **`phase/lab-display` (`c9e5d7d`):** Added Lab box display modes (`passed`, `passed+uncertain`, `all`, `rejected`, `raw`) and `Labels` toggle.
- **`phase/webui-lab` (`07b646c`):** Added offline Web Lab (`/lab`) with Pydantic-generated module forms, profile CRUD/diff/trash, clip recording/trim/replay, sequential A/B compare, and `LEAFBOT_MODELS_DIR` resolution (`docs/WEB_LAB(.vi).md`).
- **`phase/colab-pack` (`6cb5c58`):** Added Colab-via-Drive training pack (`docs/COLAB_DRIVE.md`).
- **`phase/guard` (`0459f73`):** Added training-free `LeafnessGuard` (`leafbot/confidence/leafness_guard.py`, default off) and `webcam_openvino_guard.yaml`.
- **`phase/r3-leaf-priors` (`e5512ec`):** Completed R3 leaf-ness prior research (`docs/research/leaf_priors_r3.md`), COCO 2017 val green-negative harvesting (`scripts/harvest_green_negatives.py`), and baseline FPPI evaluation.
- **`phase/i1-fast-detect` (`58a31f7`):** Added OpenVINO INT8 YOLO26n 512 fast CPU detector (`51.75 FPS` sustained 60 s L1 pipeline), preprocess presets (`none/light/full/auto/custom`), and `WEBCAM_TEST_WINDOWS(.vi).md`.

## 2026-12-05
- **`phase/d-design` (`da36c19`):** Authored pipeline v2 architecture & acceptance criteria (`docs/design/pipeline_v2_design.md`, `docs/design/acceptance_criteria.md`).
- **`phase/r2-datasets` (`6ea9fc8`):** Audited and catalogued coffee/OOD/negative datasets (`docs/research/datasets_v2.md`, `datasets/*.yaml`).
- **`phase/r1-research` (`bc83564`):** Completed v2 perception architecture literature & CPU feasibility research (`docs/research/pipeline_v2_research.md`).

## 2026-12-03
- **`phase/docsaudit` (`e134b5f`):** Documentation audit and truth alignment.
- **`phase/demo` (`e1e8b4d`):** Shipped `models/yolo11n_wsl_v2/`, sample images, and CPU-only web demo workflow (`docs/DEMO.md`).

## 2026-12-02
- **`phase/tracker` (`04028d4`):** Continuous training progress tracker (`scripts/track_training.py`, `docs/TRAINING_TRACKER.md`).
- **`phase/rmsoy` (`8a8da0b`):** Removed incompatible soybean source from `wsl_v2`.
- **`phase/wslgpu` (`75b3555`):** Local WSL2 Ubuntu 22.04 CUDA GPU training setup (`scripts/wsl_setup.sh`, `docs/LOCAL_WSL.md`).
- **`phase/moredata` (`0d763b4`):** Added RoCoLe, BRACOT, and BlackGram real-data converters and splits.

## 2026-12-01
- **`P0`–`P9` (`619c5b7`..`b294627`):** Core unified `Pipeline`, data tooling (`P2`/`P2b`), COCO evaluation & classical ExG baseline (`P3`), resumable training queue & Colab notebook (`P4`), preprocess/ROI/TTA plugins (`P5`), trackers/calibration/rejection/crops (`P6`/`P6b`), ONNX/TensorRT edge runtime & MQTT sink (`P7`), offline FastAPI web app (`P8`), and freeze/final-test harness (`P9`/`P9b`).
