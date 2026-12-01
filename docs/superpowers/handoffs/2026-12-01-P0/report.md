# Handoff: P0

> Date: 2026-12-01
> Repository: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision`
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; awaiting boss approval).

## Done

- **P0.1 Repo skeleton:**
  - Created the full target repository layout under `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision`:
    - `pyproject.toml`: package `leafbot`, Python `>=3.11`, core dependencies, extras `[train]`, `[web]`, `[trt]`, `[mmdet]`, `[dev]`, Typer CLI entry point `leafbot = "leafbot.cli:app"`, `ruff` config (`target-version = "py311"`, `line-length = 100`), and `pytest` config.
    - `.gitignore`: ignores `data/`, `weights/`, `runs/`, `recordings/`, `reports/`, model/media binaries (`*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.trt`, `*.mp4`, `*.avi`, `*.jpg`, `*.png` except `docs/**/*.png`), build/cache directories, and `.env*`.
    - `README.md`: project overview, P0 status, and 5-minute quick start guide.
    - `configs/pipeline/default.yaml`: default pipeline configuration matching design plan section 2.2, plus directory placeholders under `configs/{detectors,train,sweeps,perturb,cameras}/`, `datasets/`, `notebooks/`, `tests/{contract,web,e2e}/`, and `leafbot/web/{static,templates}/`.
    - All 95 `leafbot/` package and submodule files with English docstrings matching section 1 of the implementation plan (`core/`, `sources/`, `preprocess/`, `roi/`, `detectors/`, `postprocess/`, `tracking/`, `confidence/`, `crops/`, `sinks/`, `data/`, `data/convert/`, `train/`, `eval/`, `export/`, `web/`, `web/api/`, `web/services/`, `testing/`, `storage.py`, `cli.py`).
- **P0.2 Environment:**
  - `docs/SETUP.md`: setup guide covering both environments — Google Colab Pro (`[train]`, Google Drive mount, `ARTIFACT_ROOT`, Colab Secrets) and Laptop (`[web]` / `[web,trt]`, Python 3.11 venv, CUDA PyTorch for RTX 3050 Ti, Google Drive for desktop `ARTIFACT_ROOT`), plus common installation errors.
  - `scripts/check_env.py`: prints Python version and executable, platform, environment (Colab vs Local / Laptop), PyTorch version, CUDA availability and version, GPU name and VRAM, OpenCV version, ONNX Runtime version and execution providers, TensorRT version (if present), and `ARTIFACT_ROOT` reachability (`--artifact-root` and `--json` options supported).
  - `tests/unit/test_check_env.py`: unit tests verifying environment report formatting and reachable/unreachable `ARTIFACT_ROOT` detection.
- **P0.3 Config system:**
  - `leafbot/core/config.py`: Pydantic v2 configuration models (`PluginConfig`, `SourceConfig`, `PreprocessConfig`, `RoiConfig`, `DetectorConfig`, `PostprocessConfig`, `TrackerConfig`, `ConfidenceConfig`, `CropsConfig`, `SinkConfig`, `PipelineConfig`), YAML loader (`load_yaml`, `load_config`), `--set key=value` dotted-path and list-index override parser/applicator (`parse_override`, `apply_overrides`), and canonical deterministic SHA-256 hashing (`config_to_canonical_json`, `config_hash`).
  - `tests/unit/test_config.py`: unit tests confirming same resolved config gives same hash (independent of key order/comments), `--set` overrides update values and change the hash, `configs/pipeline/default.yaml` validates cleanly, malformed overrides fail clearly, input dicts are not mutated, and unknown top-level keys are rejected.
- **P0.4 CLI shell:**
  - `leafbot/cli.py`: Typer CLI app (`leafbot`) with all P0.4 subcommands stubbed: `run` (wired with `--config` and repeatable `--set key=value` overrides), `data`, `train`, `eval`, `export`, and `web`.
  - `tests/unit/test_cli.py`: unit tests verifying `leafbot --help` lists all six subcommands and `leafbot run --config ... --set ...` resolves configs and changes the output hash.

## Checks

- `pip install -e "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision[train,web]"` → exit 0:
```text
Obtaining file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision
  Installing build dependencies: started
  Installing build dependencies: finished with status 'done'
  Checking if build backend supports build_editable: started
  Checking if build backend supports build_editable: finished with status 'done'
  Getting requirements to build editable: started
  Getting requirements to build editable: finished with status 'done'
  Preparing editable metadata (pyproject.toml): started
  Preparing editable metadata (pyproject.toml): finished with status 'done'
...
Building wheels for collected packages: leafbot
  Building editable for leafbot (pyproject.toml): started
  Building editable for leafbot (pyproject.toml): finished with status 'done'
  Created wheel for leafbot: filename=leafbot-0.1.0-0.editable-py3-none-any.whl size=4481 sha256=4127bbd70fe1a1389a3f99b479c59ba77c8c48a57453c10735ada7def2984d4f
Successfully built leafbot
Installing collected packages: typing-inspection, pycocotools, opentelemetry-api, starlette, fastapi, leafbot
Successfully installed fastapi-0.165.0 leafbot-0.1.0 opentelemetry-api-1.45.2 pycocotools-2.0.11 starlette-1.10.0 typing-inspection-0.4.5
```
*(Note: pip emitted a pre-existing environment warning for `opentelemetry-sdk 1.40.0` / `opentelemetry-semantic-conventions 0.61b0` in the shared system Python, unrelated to `leafbot`.)*

- `ruff check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
```text
All checks passed!
```

- `pytest -o cache_dir=C:\Users\DELL\AppData\Local\Temp\leafbot_pytest_cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\tests -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
cachedir: C:\Users\DELL\AppData\Local\Temp\leafbot_pytest_cache
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 10 items

..\leafbot-vision\tests\unit\test_check_env.py ..                        [ 20%]
..\leafbot-vision\tests\unit\test_cli.py ..                              [ 40%]
..\leafbot-vision\tests\unit\test_config.py ......                       [ 100%]

============================= 10 passed in 4.39s ==============================
```

- `python -c "import importlib, pkgutil, leafbot; mods = [m.name for m in pkgutil.walk_packages(leafbot.__path__, prefix='leafbot.')]; [importlib.import_module(m) for m in mods]; print(f'Imported {len(mods)} leafbot modules cleanly.')"` → exit 0:
```text
Imported 95 leafbot modules cleanly.
```

- `python D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\scripts\check_env.py` (laptop output) → exit 0:
```text
=== Leafbot Vision Environment Check ===
Python:         3.11.0 (C:\Users\DELL\AppData\Local\Programs\Python\Python311\python.exe)
Platform:       Windows-10-10.0.26300-SP0
Environment:    Local / Laptop
PyTorch:        2.9.1+cpu
CUDA available: False (CUDA: None)
GPU:            none detected by PyTorch CUDA
OpenCV:         4.11.0
ONNX Runtime:   1.28.0 (providers: AzureExecutionProvider, CPUExecutionProvider)
TensorRT:       not installed
ARTIFACT_ROOT:  <unset> (source: unset, reachable: False, status: ARTIFACT_ROOT environment variable is not set.)
```

- `leafbot --help` → exit 0:
```text
 Usage: leafbot [OPTIONS] COMMAND [ARGS]...

 Leafbot leaf detection pipeline CLI.

┌─ Options ───────────────────────────────────────────────────────────────────┐
│ --install-completion          Install completion for the current shell.     │
│ --show-completion             Show completion for the current shell, to     │
│                               copy it or customize the installation.        │
│ --help                        Show this message and exit.                   │
└─────────────────────────────────────────────────────────────────────────────┘
┌─ Commands ──────────────────────────────────────────────────────────────────┐
│ run      Run the perception pipeline on an image, folder, video, replay, or │
│          camera (P1).                                                       │
│ data     Download, convert, inspect, split, and export datasets (P2).       │
│ train    Run resumable Colab training queues and manage checkpoints (P4).   │
│ eval     Run COCO evaluation, slicing, benchmarking, and leaderboard        │
│          comparison (P3).                                                   │
│ export   Export trained models to ONNX and laptop-local TensorRT engines    │
│          (P7).                                                              │
│ web      Launch the offline FastAPI web application for inference and       │
│          leaderboards (P8).                                                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

- `leafbot run --config D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\configs\pipeline\default.yaml` → exit 0:
```text
Resolved config hash: 594bab985faf3f68d21cfe96ecb3339c52ea9ee71985cc1330344a1ff4efac8b
Pipeline execution is stubbed in P0 and will be implemented in phase P1.
```

- `leafbot run --config D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\configs\pipeline\default.yaml --set detector.conf=0.25` → exit 0:
```text
Resolved config hash: eab29ee68ccee6bd2b715d841affa9cdfc80611fd13fb8bde84eff84b3fba2c1
Pipeline execution is stubbed in P0 and will be implemented in phase P1.
```

- `git -C D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision status --short` → exit 0:
```text
?? .gitignore
?? CLAUDE.md
?? README.md
?? configs/
?? datasets/
?? docs/
?? leafbot/
?? notebooks/
?? pyproject.toml
?? scripts/
?? tests/
```

## Results

- No model training, evaluation, or benchmark runs in phase P0.

## Deviations from plan

- **P0.2 Colab environment check and Google Drive `ARTIFACT_ROOT`:** Google Colab and Google Drive are not accessible from this local execution environment. `scripts/check_env.py` was executed on the laptop (output pasted above) and its Colab/Drive detection and reachability logic was verified via unit tests (`tests/unit/test_check_env.py`). The Colab run of `scripts/check_env.py` and verification of a live Google Drive `ARTIFACT_ROOT` remain to be executed once a Colab Pro runtime and Drive mount are connected.
- **Laptop CUDA / TensorRT runtime not yet configured:** The laptop Python 3.11 environment currently has `torch 2.9.1+cpu` and CPU `onnxruntime 1.28.0` without TensorRT. Installing CUDA PyTorch and `[trt]` on the RTX 3050 Ti laptop is documented in `docs/SETUP.md` and deferred to environment configuration / phase P7.
- **`leafbot smoke --level cpu`:** Per the implementation plan (task P1.6), `leafbot/testing/synth.py` and the `leafbot smoke` command are built in phase P1; therefore `leafbot smoke --level cpu` does not exist yet in P0.
- **`pyproject.toml` `[dev]` extra added:** Added a `[dev]` extra (`pytest`, `ruff`, `httpx`) alongside the planned `[train]`, `[web]`, `[trt]`, `[mmdet]` extras so developers can install lint/test tools consistently.
- **`PluginConfig` `extra="allow"` in P0 (RV01-001):** Fixed-schema stages (`preprocess`, `postprocess`, `confidence`, `crops`) and top-level `PipelineConfig` forbid unknown keys (`extra="forbid"`). Plugin-parameterized stages (`source`, `roi`, `detector`, `tracker`, `sinks`) keep `extra="allow"` in P0 only because the plugin registry does not exist yet; phase P1.1 must validate those plugin-specific keys against each registered plugin's own config model.
- **`CLAUDE.md` Current phase line:** Kept `Current phase: P0.` in `CLAUDE.md` until P0 review and boss approval complete before moving to P1.

## Open issues / questions for the boss

1. Confirm whether `leafbot-vision` should use a dedicated `.venv` (with CUDA PyTorch for RTX 3050 Ti) on the laptop before P7 edge benchmarking, and provide the local Google Drive for desktop path for `ARTIFACT_ROOT`.
2. Approve P0 (and initial commit when ready) to proceed to phase P1.
3. Design plan section 11 open questions (camera mount/angle, target crop species, AGPL vs Apache license preference, image-space vs physical coordinates for motion, early negative frame capture) remain open for team/boss confirmation before P2 data lock.
