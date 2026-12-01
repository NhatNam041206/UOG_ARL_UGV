# Leafbot Vision

Leaf detection, evaluation, Colab training, and an offline edge web app for Leafbot (task T1 leaf detection, with hooks for T2 leaf classification and T3 confidence and rejection).

- **Design specification:** [docs/plans/leaf-detection-pipeline-plan.md](docs/plans/leaf-detection-pipeline-plan.md)
- **Build order:** [docs/plans/agy-implementation-plan.md](docs/plans/agy-implementation-plan.md)
- **Setup (Colab and laptop):** [docs/SETUP.md](docs/SETUP.md)
- **Freeze and final test (P9):** [docs/FREEZE.md](docs/FREEZE.md)
- **Troubleshooting:** [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- **Reproduce the checks from a clean clone:** [docs/REPRODUCE.md](docs/REPRODUCE.md)

> **Status:** The core pipeline, evaluation harness, training code, and web app are in place. P7 (TensorRT and MQTT) is still in progress: `leafbot/export/trt_build.py`, `leafbot/detectors/trt_det.py`, and the MQTT sink are stubs. P9 (freeze, final-test harness, handover) is built and tested on synthetic data. The real final test and the field run are **not done**: they need the locked local test split, an approved freeze, and the robot (see [docs/FIELD_RUN_CHECKLIST.md](docs/FIELD_RUN_CHECKLIST.md)).

---

## Quick start

### 1. Install

Requires **Python 3.11**. Use the extras that match the job (see [docs/SETUP.md](docs/SETUP.md) for CUDA and driver details):

```bash
pip install -e ".[train,web,dev]"
```

`train` pulls in PyTorch and Ultralytics (needed by the smoke test), `web` the FastAPI app, `dev` pytest and ruff.

### 2. Point at the artifact root and get a model

Weights, datasets, runs, and recordings are never in this repository. They live under `ARTIFACT_ROOT` (the synced Google Drive folder `MyDrive/leafbot/`).

```bash
export ARTIFACT_ROOT=/path/to/MyDrive/leafbot        # Windows PowerShell: $env:ARTIFACT_ROOT = "..."
leafbot models list --only-done                      # models with status=done (prints 'No registered models' until a sync)
leafbot models sync --from "$ARTIFACT_ROOT" --to ./laptop_models -m <model_id>
```

The laptop loads models only from the synced registry (`registry/models.yaml`). Nothing is trained on the laptop.

### 3. Run on a video

The `video:` source keeps the file's own frame rate. Use the classical detector if no trained model is available:

```bash
leafbot run --source video:path/to/clip.mp4 --detector classical_exg --out runs/demo
```

The run writes per-frame JSON Lines to `runs/demo/`, one record per frame (schema 1).

### 4. Open the web app

```bash
leafbot web --artifact-root "$ARTIFACT_ROOT"        # http://127.0.0.1:8000 (use --host 0.0.0.0 for LAN)
```

Pages: `/live`, `/image`, `/video`, `/compare`, `/leaderboard`, `/models`. Details: [docs/WEB_APP.md](docs/WEB_APP.md).

### 5. Check the install

```bash
ruff check .
pytest
leafbot smoke --level cpu     # synthetic end-to-end check, a few minutes on CPU
```

---

## Freeze and final test (P9, summary)

```bash
leafbot freeze --config <pipeline.yaml> --dataset-version <v> --splits-dir <dir> \
  --coco-test <coco_test.json> --images-root <images> --negatives-dir <neg> --out <dir>/freeze.yaml
leafbot freeze verify <dir>/freeze.yaml
# The boss creates <dir>/freeze.approved containing the freeze_id. Then, once:
leafbot eval final --freeze <dir>/freeze.yaml
```

The final run is refused unless the freeze verifies, the approval exists, and no `final.lock` exists yet. Full rules: [docs/FREEZE.md](docs/FREEZE.md).

---

## Repository Rules

- **No data in git:** datasets, weights, runs, and recordings live only under `ARTIFACT_ROOT`.
- **Plugin architecture:** sources, preprocessing, ROI, detectors, trackers, and sinks register by name and are selected via YAML config.
- **Test-set discipline:** the locked test split is opened once, in the final run (P9). Everything before uses `val`.
- **One pipeline:** the CLI, the evaluation harness, and the web app all use the same `Pipeline` class.
