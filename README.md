# Leafbot Vision

Leaf detection, evaluation, resumable GPU training (WSL2 and Google Colab), edge ONNX/TensorRT deployment, and an offline FastAPI web application for Leafbot (**Task T1** leaf detection, with hooks for **Task T2** leaf classification and **Task T3** calibrated confidence and rejection).

---

## What Is Implemented

- **Core & Pipeline (`P0`–`P1`):** Unified `Pipeline` (`leafbot/core/pipeline.py`) shared by the CLI, evaluation harness, and web app; strict Pydantic config validation (`extra="forbid"`); named plugin registries (`SOURCES`, `PREPROCESSORS`, `ROIS`, `DETECTORS`, `TRACKERS`, `SINKS`).
- **Data Tooling (`P2`, `P2b`, `realdata`, `moredata`, `rmsoy`):** Dataset cards (`datasets/*.yaml`), resumable downloaders with verified-URL checks, format converters (`voc`, `labelbox`, `via`, `coco`, `png_masks`) with EXIF label-frame resolution and Windows filename safety, frame sampling, pHash deduplication, leakage-checked group splits, pre-labeling (CVAT / Label Studio), and scale-aware export (YOLO / RF-DETR / MMDet).
- **Evaluation Harness (`P3`):** Single-implementation `pycocotools` COCO evaluator (`leafbot eval detect`), classical `classical_exg` baselines (`C0`), slice metrics, negative FP/image checks, laptop latency benchmarking (`leafbot eval bench`), tracking stability (`leafbot eval video`), leaderboard generation (`leafbot eval compare`), and failure galleries.
- **Training & Local WSL2 GPU (`P4`, `colab`, `wslgpu`, `tracker`):** Resumable training queues (`leafbot train queue`, `leafbot train local`, `scripts/run_local.py`) with atomic checkpoint sync, background heartbeat, upload-bundle Colab notebook (`notebooks/leafbot_colab_train_eda.ipynb`), model registry (`registry/models.yaml`), and a continuous progress tracker (`scripts/track_training.py`) with offline HTML/SVG curves and optional `herdr` alerts.
- **Perception Plugins & Confidence (`P5`, `P6`, `P6b`):** Preprocessing (`none`, `clahe_lab`, `grayworld`, `auto_gamma`, `msrcr`, `bilateral`, `exg_mask`, `compose`), ROI (`full`, `static`, `vegetation`, `tiling`), training flip configs (`F0`–`F3`), TTA (`tta`), trackers (`none`, `iou`, `bytetrack` with EMA + k-of-n stability), temperature/isotonic calibration, frame/leaf rejection, and top-K crop extraction for T2.
- **Edge Runtime & Offline Web App (`P7`, `P8`, `demo`):** ONNX export with raw + 20-image box parity checks, TensorRT 10 backend with CUDA/CPU ONNX Runtime fallback chain, paced real-time runner (`leafbot runtime bench`), non-blocking MQTT sink (`leafbot/vision/leaves`), and an offline FastAPI web UI (`leafbot web`) with CPU-only ONNX pinning (`LEAFBOT_WEB_CPU_ONLY=1`) so live demos never collide with active GPU training.
- **Freeze & Final Test (`P9`, `P9b`):** Cryptographic freeze manifest (`leafbot freeze`, `leafbot freeze verify`), boss-approval gate (`freeze.approved`), single-use `final.lock` guard (`leafbot eval final`), synthetic dry-run mode, and clean-clone reproduction guide.

---

## Real-Data Verified Datasets

Four public leaf-detection datasets have been converted, sanity-checked, and split-checked on real archives (both Windows and native Linux ext4 in WSL2; see [docs/DATA.md](docs/DATA.md) for layout details, EXIF frame handling, and pinned archive sizes):

| Dataset | Format | Converted Images | Converted Boxes | License | Archive Pinning |
| --- | --- | ---: | ---: | --- | --- |
| `plantdoc` | VOC XML | 2,593 | 8,921 | CC BY 4.0 | Size pinned (`994,774,747` B); verified URL |
| `rocole` | Labelbox JSON | 1,560 | 1,560 | CC BY 4.0 | Size pinned (`2,245,588,288` B); manual download |
| `bracot` | VIA JSON | 300 | 1,662 | CC BY 4.0 | Size pinned (`1,232,829,574` B); manual download |
| `blackgram` | VOC XML (`bind_by_stem`) | 587 | 4,770 | CC BY 4.0 | Size (`73,637,452` B) + SHA-256 pinned; manual download |

Other cards in `datasets/*.yaml` (`acer_nigrum`, `bracol`, `cvppp_lsc`, `fieldplant`, `growliflower`, `komatsuna`, `leaf_local`, `openimages_negatives`, `phenobench`, `releaf`) are manual/deferred or not yet downloaded.

---

## Installation

Requires **Python 3.11**.

### Windows (CPU inference, tests, and web UI)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]" -c constraints.txt
```

The `-c constraints.txt` flag pins the exact Windows package versions used for reviewed checks (see [docs/REPRODUCE.md](docs/REPRODUCE.md)).

### WSL2 Ubuntu 22.04 (Local NVIDIA GPU training & CUDA ONNX Runtime)

Keep the venv, extracted datasets, and run artifacts on WSL **ext4** (`~/leafbot-run`), not `/mnt/c` or `/mnt/d`:

```bash
bash scripts/wsl_setup.sh
source ~/leafbot-run/env.sh
python scripts/check_env.py --artifact-root "$ARTIFACT_ROOT"
```

`scripts/wsl_setup.sh` installs `torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`, `onnxruntime-gpu==1.26.0`, and `leafbot[train,web,dev]` constrained by `scripts/constraints_linux.txt` with zero `sudo` calls. Full details: [docs/LOCAL_WSL.md](docs/LOCAL_WSL.md).

---

## Device Test (full L1–L4 pipeline)

To run detection → coffee/other → leaf mask → disease on another machine after pulling, follow
[device_test/README.md](device_test/README.md) ([Vietnamese](device_test/README.vi.md)).

---

## Quick Start

### 1. Where results live (`ARTIFACT_ROOT`)

Datasets, weights, checkpoints, ONNX files, evaluation runs, and recordings are **never committed to git**. They live under `ARTIFACT_ROOT` (for example `~/leafbot-run/artifacts` on WSL2 ext4, `/content/drive/MyDrive/leafbot` on Colab, or a local synced folder):

```bash
export ARTIFACT_ROOT=/path/to/artifacts          # PowerShell: $env:ARTIFACT_ROOT = "..."
leafbot models list --only-done
leafbot models sync --from "$ARTIFACT_ROOT" --to ./laptop_artifacts --model <model_id>
```

### 2. Run the pipeline on a video or image

```bash
leafbot run --source video:path/to/clip.mp4 --detector classical_exg --out runs/demo
```

Writes per-frame JSON Lines (`results.jsonl`, schema v1) and `overlay.mp4` under `runs/demo/`.

### 3. Launch the offline web app

```bash
leafbot web --host 127.0.0.1 --port 8000 --artifact-root "$ARTIFACT_ROOT"
```

To run strictly on CPU ONNX Runtime (`CPUExecutionProvider`) while GPU training is active:

```bash
CUDA_VISIBLE_DEVICES="" LEAFBOT_WEB_CPU_ONLY=1 LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider \
  leafbot web --host 127.0.0.1 --port 8000 --artifact-root "$ARTIFACT_ROOT"
```

Open `http://localhost:8000` (pages: `/live`, `/image`, `/video`, `/compare`, `/leaderboard`, `/models`). See [docs/WEB_APP.md](docs/WEB_APP.md) and [docs/DEMO.md](docs/DEMO.md).

### 4. Local GPU training & progress tracking (WSL2)

```bash
source ~/leafbot-run/env.sh
leafbot train local --sweep configs/sweeps/s0_first_run.yaml --artifact-root ~/leafbot-run/artifacts \
  --local-data-root ~/leafbot-run/data_local --zips-dir <datasets-dir> --dataset-version wsl_v1
python scripts/track_training.py --artifact-root ~/leafbot-run/artifacts --once
```

### 5. Verify the install

```bash
ruff check .
ruff format --check .
pytest -p no:cacheprovider tests -W ignore
leafbot smoke --level cpu
```

---

## Try the Shipped Model

One trained model and a few sample images are included so a reviewer can run the detector without any training or dataset download:

- `models/yolo11n_wsl_v2/`: YOLO11n (Ultralytics, AGPL-3.0), 640 px, 50 epochs, trained on the combined `wsl_v2` data (PlantDoc, RoCoLe, BRACOT, black gram; single class `leaf`). Validation split only: mAP@0.5 0.816, mAP@0.5:0.95 0.598 (503 images, CPU evaluation). The locked test split has not been opened. See [models/README.md](models/README.md).
- `samples/`: six resized validation-split photos with their dataset attribution, see [samples/README.md](samples/README.md).

```bash
python -m leafbot.cli run -c configs/pipeline/sample_onnx_cpu.yaml -s folder:samples -o out_samples
```

This runs the ONNX model on the CPU and writes `results.jsonl` (leaves per image, confidences, accept/reject) and an overlay video to `out_samples/`. The offline web UI (`python -m leafbot.cli web`, see [docs/DEMO.md](docs/DEMO.md)) serves the same model once it is registered in an artifact root.

---

## Current Status and Limitations

- **Training in progress:** Local WSL2 GPU sweeps **S1** (nano models) and **S2** (input sizes) are actively running. The first completed 50-epoch model (`yolo11n_n_640_e6f040a326b7`, val-only `mAP@0.5 = 0.8158` on `wsl_v2`) is registered and demoed in the web UI on CPU-only ONNX Runtime while training continues.
- **Not yet run:** Larger S1 Tier-2 models (`yolo26m`, `rfdetr`, `rtmdet-tiny`, segmentation variants) and **S3–S5** ablations (preprocessing, ROI, flip/TTA sweeps).
- **Locked test split untouched:** `splits/test.txt` and `coco_test.json` have never been opened. Real **P9.1 freeze**, boss `freeze.approved`, and **P9.2 final test** have **not been executed** (only synthetic dry runs have been verified).
- **Not verified on target hardware / services:** Real Google Colab GPU/Drive execution (tested offline with `OFF_COLAB=True` only), physical camera capture (`camera:0`), real Mosquitto MQTT broker (`mosquitto_sub`; tested against an in-process broker only), TensorRT FP16 engine execution on a real field device, and robot field runs.

---

## Documentation Index

| Document | Topic |
| --- | --- |
| [docs/SETUP.md](docs/SETUP.md) | Environment setup (Windows/laptop, WSL2 GPU, Google Colab) |
| [docs/LOCAL_WSL.md](docs/LOCAL_WSL.md) | Local WSL2 Ubuntu 22.04 GPU setup (`scripts/wsl_setup.sh`), `leafbot train local`, ONNX CUDA |
| [docs/COLAB.md](docs/COLAB.md) | Google Colab upload bundle (`scripts/make_colab_bundle.py`) and one-notebook workflow |
| [docs/DATA.md](docs/DATA.md) | Dataset cards, archive layouts, EXIF orientation handling, converters, splits, scale-matching |
| [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md) | Human annotation rules, `manifest.csv` schema, CVAT/Label Studio QA protocol |
| [docs/RUNNING.md](docs/RUNNING.md) | Running `leafbot run` on images, folders, videos, cameras, and recorded replays |
| [docs/TRAINING.md](docs/TRAINING.md) | Training queues, atomic checkpoint sync, recovery, sweep tiers, and model registry |
| [docs/TRAINING_TRACKER.md](docs/TRAINING_TRACKER.md) | Continuous progress tracker (`scripts/track_training.py`), offline HTML/SVG curves, `herdr` alerts |
| [docs/EVALUATION.md](docs/EVALUATION.md) | COCO val evaluation, C0 classical baselines, benchmarks, tracking stability, leaderboards |
| [docs/PLUGINS_PREPROCESS_ROI.md](docs/PLUGINS_PREPROCESS_ROI.md) | Preprocessing (`P0`–`P7`), ROI (`R0`–`R4`), flip configs (`F0`–`F3`), TTA, and CPU latencies |
| [docs/CONFIDENCE.md](docs/CONFIDENCE.md) | Postprocess filters, trackers (EMA / k-of-n), calibration (ECE / AURC), rejection, T2 crops |
| [docs/ADDING_A_METHOD.md](docs/ADDING_A_METHOD.md) | 4-step guide to adding a new detector, preprocessor, ROI, or trainer plugin |
| [docs/DEPLOY_EDGE.md](docs/DEPLOY_EDGE.md) | Edge ONNX export, TensorRT fallback chain, real-time runner, and MQTT sink |
| [docs/WEB_APP.md](docs/WEB_APP.md) | Offline FastAPI web UI pages, REST/WebSocket API reference, and single-slot resource rules |
| [docs/DEMO.md](docs/DEMO.md) | Running the CPU-only web demo alongside active WSL GPU training and switching back to GPU |
| [docs/FREEZE.md](docs/FREEZE.md) | P9.1 freeze manifest, verification, boss approval, and P9.2 single-use final test |
| [docs/FIELD_RUN_CHECKLIST.md](docs/FIELD_RUN_CHECKLIST.md) | Pre-flight, recording, replay check, and archiving checklist for field runs (currently blocked) |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Clean-clone reproduction with pinned `constraints.txt` and synthetic final dry run |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Observed errors, blocked paths, and diagnostics |
| [docs/plans/leaf-detection-pipeline-plan.md](docs/plans/leaf-detection-pipeline-plan.md) | Original technical design specification (unchanged) |
| [docs/plans/agy-implementation-plan.md](docs/plans/agy-implementation-plan.md) | Original phased implementation plan (unchanged) |

---

## Repository Rules

- **No data in git:** datasets, weights, runs, and recordings live only under `ARTIFACT_ROOT`.
- **Plugin architecture:** sources, preprocessing, ROI, detectors, trackers, and sinks register by name and are selected via strict YAML config.
- **Test-set discipline:** the locked test split is opened once, in the final run (P9). Everything before uses `val`.
- **One pipeline:** the CLI, the evaluation harness, and the web app all execute the same `Pipeline` class.
