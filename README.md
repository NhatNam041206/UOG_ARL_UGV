# Leafbot Vision

Leaf detection, evaluation, Colab training, and offline edge web application pipeline for Leafbot (task T1 leaf detection and hooks for T2 leaf classification and T3 confidence/rejection).

- **Design specification:** [docs/plans/leaf-detection-pipeline-plan.md](docs/plans/leaf-detection-pipeline-plan.md)
- **Implementation build order:** [docs/plans/agy-implementation-plan.md](docs/plans/agy-implementation-plan.md)
- **Environment setup (Colab & laptop):** [docs/SETUP.md](docs/SETUP.md)

> **Current status:** Phase `P0` (Bootstrap). The repository skeleton, Pydantic YAML configuration system with `--set` overrides and SHA-256 hashing, environment checker (`scripts/check_env.py`), and `leafbot` Typer CLI shell are in place. Pipeline execution, data tooling, evaluation, Colab training, TensorRT export, and the web app are implemented in phases P1–P9.

---

## 5-Minute Quick Start

### 1. Install

Requires **Python 3.11**. See [docs/SETUP.md](docs/SETUP.md) for Colab (`[train]`) and laptop CUDA / TensorRT (`[web,trt]`) instructions.

```bash
pip install -e ".[train,web,dev]"
```

### 2. Verify environment and CLI

```bash
python scripts/check_env.py
leafbot --help
```

Check a pipeline configuration with `--set` overrides:

```bash
leafbot run --config configs/pipeline/default.yaml --set detector.conf=0.25
```

### 3. Run linter and unit tests

```bash
ruff check .
pytest
```

### 4. Upcoming workflow commands (Phases P1–P8)

Once implemented in subsequent phases, the end-to-end operator flow will use the same `leafbot` CLI and `Pipeline` class:

- **Sync trained weights from Google Drive (`ARTIFACT_ROOT`):** `leafbot models sync` *(P4)*
- **Run on a video / image / camera:** `leafbot run --config configs/pipeline/default.yaml` *(P1)*
- **Run synthetic end-to-end smoke test:** `leafbot smoke --level cpu` *(P1+)*
- **Launch the offline web app:** `leafbot web` *(P8)*

---

## Repository Rules

- **No data in git:** datasets, weights, runs, and recordings live only under `ARTIFACT_ROOT` (`MyDrive/leafbot/` on Google Drive).
- **Plugin architecture:** sources, preprocessing, ROI, detectors, trackers, and sinks register by name and are selected via YAML config.
- **Test-set discipline:** `splits/test.txt` is never opened, trained on, or tuned against before phase P9.
