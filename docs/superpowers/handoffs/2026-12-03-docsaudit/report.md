# Handoff: 2026-12-03-docsaudit

## Done

- Audited `README.md` and all 19 `docs/*.md` files against the actual CLI (`leafbot.cli`), config models (`leafbot.core.config`, all registered plugins), dataset cards (`datasets/*.yaml`), storage (`leafbot/storage.py`), notebook generator (`leafbot/data/colab_notebook.py`), and web templates/routes (`leafbot/web/**`). Left `docs/plans/**`, `docs/superpowers/handoffs/**`, `CLAUDE.md`, `pyproject.toml`, and `leafbot/core/**` completely untouched.
- Fixed every code-vs-doc mismatch found in docs, marked unverified items honestly (real Colab GPU/Drive run, physical camera `camera:0`, real Mosquitto broker, TensorRT FP16 on a real field device, real P9 freeze/final test, S1 Tier-2 and S3–S5 sweeps), and sanitized all private paths/usernames in `README.md`, `docs/*.md`, and the docstring of `scripts/track_training.py` (docstring-only; zero logic change).
- Rewrote [README.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-docsaudit/README.md) for senior-reviewer readiness: implemented phases (`P0`–`P9b` + `colab`, `realdata`, `moredata`, `wslgpu`, `rmsoy`, `tracker`, `demo`), real-data verified dataset table (`plantdoc`, `rocole`, `bracot`, `blackgram` with exact `docs/DATA.md` counts), Windows and WSL2 GPU install steps, verified quick start commands, `ARTIFACT_ROOT` layout, **Current status and limitations**, and a complete **Documentation Index** linking all 19 `docs/*.md` + 2 `docs/plans/*.md` files (`53/53` links verified).
- Checked `notebooks/leafbot_colab_train_eda.ipynb`: `tests/unit/test_colab_notebook.py` passes (`9 passed`), so committed notebook matches the generator and needed no regeneration.

---

## Mismatch Table (Docs vs Code)

| Doc | Line(s) | Previous Claim | What Code / Repo Actually Does | Fixed |
| --- | --- | --- | --- | --- |
| `README.md` | 14, 48 | "Phases P0 to P9 are merged", "Nothing is trained on the laptop", incomplete doc links, missing verified dataset counts & WSL GPU install | Phases P0–P9b + `colab`, `realdata`, `moredata`, `wslgpu`, `rmsoy`, `tracker`, `demo` are merged; local WSL2 GPU training (`leafbot train local`) is implemented and actively running S1/S2; 4 real datasets verified; 19 docs in `docs/` | Yes |
| `docs/COLAB.md` | 53 | `SWEEP` default listed as `s1_models_tier1` | `leafbot/data/colab_notebook.py:165` sets `SWEEP = "s0_first_run"` | Yes |
| `docs/COLAB.md` | 148 | Vague reference to phase report for real Colab verification | Real Google Colab GPU/Drive execution has not been verified (offline `OFF_COLAB=True` tests only); stated explicitly | Yes |
| `docs/TRAINING.md` | 13 | `leafbot/storage.py` falls back to `./artifacts` locally | `leafbot/storage.py:22-34` raises `RuntimeError` locally when neither `--artifact-root` nor `ARTIFACT_ROOT` is set | Yes |
| `docs/TRAINING.md` | 40 | Atomic write temp filename `<dest>.tmp.<pid>` | `leafbot/storage.py:57-59` uses `<parent>/.<name>.<pid>.<uuid8>.tmp` | Yes |
| `docs/TRAINING.md` | 46–48 | Only referenced legacy `notebooks/leafbot_train_compare.ipynb` without clarifying real Colab status | Clarified `notebooks/leafbot_colab_train_eda.ipynb` (bundle) vs legacy `leafbot_train_compare.ipynb` and noted real Colab hardware not verified | Yes |
| `docs/DEMO.md` | 84 | `/image` said "Upload one or more images (or pick val samples)" | `leafbot/web/templates/image.html` only has file upload `<input type="file" multiple>`, no val-sample picker | Yes |
| `docs/DEMO.md` | 4, 24, 37, 63 | Contained private username/paths (`nhatnam`, `GW_UNIVERSITY`, `/mnt/d/GW_UNIVERSITY/...`) | Replaced with generic placeholders (`~/leafbot-run/artifacts`, `<repo-wsl-path>`, `<log-dir>`) | Yes |
| `docs/LOCAL_WSL.md` | 33, 93 | Contained private paths (`/mnt/d/GW_UNIVERSITY/ARL/UGV/...`) | Replaced with `<repo>/scripts/wsl_setup.sh` and `<datasets-dir>` | Yes |
| `docs/TRAINING_TRACKER.md` | 74–99 | Contained private username/paths (`nhatnam`, `GW_UNIVERSITY`, `w3:p4`) | Replaced with `<user>`, `<repo>`, `<pane-id>`, `<log-dir>` | Yes |
| `scripts/track_training.py` | 10–20 | Module docstring examples contained `nhatnam`, `GW_UNIVERSITY`, `w3:p4` | Replaced in docstring only (no logic change) | Yes |
| `docs/DATA.md` | 122 | `rocole` published column said `2,329 objects (card)` | `datasets/rocole.yaml` now pins `expected_annotations: 1560` (2,329 is kept as original card note only) | Yes |
| `docs/DATA.md` | 166 | Did not note native Linux PlantDoc `?`/case extraction was verified on WSL2 ext4 | Added verified WSL2 Ubuntu 22.04 ext4 note (2,593 images / 8,921 boxes without `_name_map.json`) | Yes |
| `docs/SETUP.md` | 3–6, 59, 81, 132 | Listed only 2 environments ("Never run long training jobs on the laptop") and `cu124` | Updated to include WSL2 GPU local training (`LOCAL_WSL.md`, `cu128` for `torch==2.9.1+cu128`) and CPU-only demo mode (`DEMO.md`) | Yes |
| `docs/DEPLOY_EDGE.md` | 4–9, 167 | Said "training never runs here" / implied no CUDA on laptop at all; used `192.168.1.20` | Clarified Windows CPU stack vs WSL2 GPU CUDA/ORT verification, kept TensorRT FP16 field device & Mosquitto marked not verified/blocked, replaced `192.168.1.20` with `<broker-host>` | Yes |
| `docs/TROUBLESHOOTING.md` | 20, 30 | Stated no GPU run has been made on this machine | Clarified Windows CPU stack vs verified WSL2 GPU CUDA/ORT; kept TensorRT FP16 field device, camera, and Mosquitto marked not observed/blocked | Yes |
| `docs/WEB_APP.md` | 52, 68, 75 | `GET /api/configs` omitted `default_model_id`, `active_model_id`, `cpu_only`, `ort_providers`; API table omitted `GET /api/web-assets/{asset_path}`; missing CPU-only ONNX mode & camera note | Added missing fields/endpoint, documented `LEAFBOT_WEB_CPU_ONLY=1` / `LEAFBOT_WEB_PROVIDERS` (linking `DEMO.md`), noted camera unverified on physical hardware | Yes |
| `docs/RUNNING.md` | 106–108 | Source table omitted `pace` and `pace_speed` for `video` and `replay` | Added `pace`, `pace_speed` (matching `VideoSourceConfig` & `ReplaySourceConfig`) and noted physical camera not verified | Yes |
| `docs/PLUGINS_PREPROCESS_ROI.md` | 144–154 | Listed S3–S5 sweeps without stating they are unexecuted ablation specs not wired to `leafbot train queue`; stale "after P4 lands" TODO note | Clarified S3–S5 ablation YAML schema & unexecuted status; replaced TODO with clean link to `ADDING_A_METHOD.md` | Yes |
| `docs/EVALUATION.md` | 93 | Eval folder listing omitted optional `calibration.json` | Added optional `calibration.json` entry | Yes |
| `docs/REPRODUCE.md` | 71–72 | Did not mention `scripts/constraints_linux.txt` or WSL2 pytest verification | Referenced `scripts/constraints_linux.txt` and noted WSL2 in-place pytest verified while Linux/macOS clean-clone repro is not yet verified | Yes |

### Code issues found (not changed per doc-audit rules)
- `tests/unit/test_progress_tracker.py:369` uses the private WSL username `nhatnam` in a synthetic UNC test string (`r"\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts"`). Left untouched per scope rule; listed under **Requests to Claude**.
- `configs/sweeps/s3_preprocess.yaml`, `s4_roi.yaml`, `s5_flip.yaml` use a `stage: S3/S4/S5` + string `base: configs/pipeline/default.yaml` schema that is not accepted by `leafbot.train.queue.expand_sweep()` (which expects `TrainRunConfig` mapping dicts). Documented honestly in `docs/PLUGINS_PREPROCESS_ROI.md`.

---

## Publish-Safety Audit (`git ls-files`)

### 1. Private Data & Paths Scan
- **Tracked non-handoff files after fixes:**
  - `README.md`, all 19 `docs/*.md`, `scripts/**`, `leafbot/**`: **0 private paths, 0 personal usernames, 0 emails, 0 tokens/keys/passwords, 0 private IPs**.
  - Only remaining non-handoff hit: `tests/unit/test_progress_tracker.py` line 369 (`nhatnam` in synthetic UNC string; outside doc-audit edit scope -> **Requests to Claude**).
  - Numeric strings like `4.10.0.82` (OpenCV version), `6.18.58.1` (WSL2 kernel), `11.5.0.63` (synthetic TensorRT version in test), `10.0.0.5` (synthetic MQTT test host), `127.0.0.1` / `0.0.0.0` (loopback/bind) are not private data.
- **Historical handoff files (`docs/superpowers/handoffs/**`, untouched per rules):**
  - **32 files** contain local/private paths or usernames (all 32 contain `D:\GW_UNIVERSITY\ARL\UGV\...` and `GW_UNIVERSITY`; 4 also contain `C:\Users\...` (`2026-12-01-P0/fix-01.md`, `2026-12-01-P0/report.md`, `2026-12-01-P4/report.md`, `2026-12-02-tracker/report.md`); 4 contain `/home/nhatnam/...` (`2026-12-02-tracker/report.md`, `2026-12-02-wslgpu/fix-01.md`, `2026-12-02-wslgpu/report.md`, `2026-12-03-demo/report.md`); 1 contains `\\wsl$\...\nhatnam\...` (`2026-12-02-tracker/report.md`); 1 contains `/mnt/d/GW_UNIVERSITY/...` (`2026-12-02-wslgpu/report.md`)).
  - **0 personal emails** and **0 secrets/tokens/keys** in any tracked file (including handoffs).

### 2. `.gitignore` Audit
- Covered: `/data/`, `/weights/`, `/runs/`, `/recordings/`, `/reports/`, `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.trt`, `*.mp4`, `*.avi`, `*.mov`, `*.mkv`, `*.jpg`, `*.jpeg`, `*.png` (with `!docs/**/*.png`), `__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `env/`, `.pytest_cache/`, `.ruff_cache/`, `.env`, `.env.*`, `/dist/`.
- **Gap noted:** `.ipynb_checkpoints/` is not currently listed in `.gitignore` (recommend adding before publishing).

### 3. `LICENSE` File Audit
- **Missing:** There is currently **no `LICENSE` file** in the repository root. Per rules, none was invented; listed under **Requests to Claude** for the boss to choose.

### 4. Dataset Cards Audit (`datasets/*.yaml`, 14 cards)

| Card | Source URL (`homepage`) | License | Integrity Info | Count Status |
| --- | --- | --- | --- | --- |
| `plantdoc` | Present (GitHub) | `CC BY 4.0` | `expected_zip_bytes=994774747`; `url_status: verified`; `sha256: null` (size-pinned only) | `verified` (2,593 / 8,921) |
| `rocole` | Present (Mendeley) | `CC BY 4.0` | `expected_zip_bytes=2245588288`; SHA-256 not pinned | `verified` (1,560 / 1,560) |
| `bracot` | Present (Mendeley) | `CC BY 4.0` | `expected_zip_bytes=1232829574`; SHA-256 not pinned | `report` (300 / null; 1,662 in notes) |
| `blackgram` | Present (Mendeley) | `CC BY 4.0` | `expected_zip_bytes=73637452` + SHA-256 pinned (`a92cc6fe...`) | `verified` (587 / 4,771 raw, 4,770 converted) |
| `fieldplant` | **Missing (`homepage: null`)** (DOI in notes) | `CC BY 4.0 (report)` | Not pinned | `verified` (5,170 / 8,629) |
| `acer_nigrum` | Present | `CC BY 4.0` | Not pinned | `report` |
| `bracol` | Present | `CC BY 4.0` | Not pinned (upstream zip damaged) | `report` |
| `cvppp_lsc` | Present | `Research use` | Not pinned | `recount` |
| `growliflower` | Present | `Check on download` | Not pinned | `recount` |
| `komatsuna` | Present | `Research use` | Not pinned | `recount` |
| `leaf_local` | `null` (local captures) | `Owner (local Leafbot captures; not redistributed)` | Not pinned | `recount` |
| `openimages_negatives` | Present | `CC BY 4.0 (images vary; verify Open Images metadata)` | Not pinned | `report` |
| `phenobench` | Present | `Check on download` | Not pinned | `recount` |
| `releaf` | Present | `Academic use` | Not pinned | `verified` |

---

## Checks

### Per-Doc Executed Command Evidence (11 docs, all `rc=0`)

```text
LINKS_CHECKED=53 BROKEN=0 []
REMAINING_NON_HANDOFF_PRIVATE_HITS: {'tests/unit/test_progress_tracker.py': ['nhatnam']}
DOC_CMD [EVALUATION.md]       rc=0 :: Usage: python -m leafbot.cli eval [OPTIONS] ACTION:{detect|bench|compare|video|final}
DOC_CMD [TRAINING.md]         rc=0 :: Usage: python -m leafbot.cli train queue [OPTIONS]
DOC_CMD [LOCAL_WSL.md]        rc=0 :: Usage: python -m leafbot.cli train local [OPTIONS]
DOC_CMD [COLAB.md]            rc=0 :: usage: make_colab_bundle.py [-h] [--out OUT] [--allow-dirty] [--repo REPO]
DOC_CMD [DEPLOY_EDGE.md]      rc=0 :: {"platform": "Windows-10-10.0.26300-SP0", "python": "3.11.0", ...}
DOC_CMD [WEB_APP.md]          rc=0 :: Usage: python -m leafbot.cli web [OPTIONS]
DOC_CMD [DEMO.md]             rc=0 :: (['CPUExecutionProvider'], True)
DOC_CMD [TRAINING_TRACKER.md] rc=0 :: usage: track_training.py [-h] [--artifact-root ARTIFACT_ROOT] [--out OUT] ...
DOC_CMD [FREEZE.md]           rc=0 :: Usage: python -m leafbot.cli freeze [OPTIONS] COMMAND [ARGS]...
DOC_CMD [REPRODUCE.md]        rc=0 :: Resolved config hash: f06cf2821549c87693bda749df1730a0e4d674cc01e254997b5f1d34a6d3039
DOC_CMD [DATA.md]             rc=0 :: acer_nigrum group=D task=T2 (manual) | blackgram group=A task=T1 (manual) | ...
```

### Final Lint, Format & Notebook Test (`D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-docsaudit`)

```text
$ python -m ruff check .
All checks passed!

$ python -m ruff format --check .
209 files already formatted

$ python -m pytest -p no:cacheprovider tests/unit/test_colab_notebook.py -W ignore
.........                                                                [100%]
9 passed in 16.08s
```

---

## Deviations from plan

- None.

## Requests to Claude / Open Issues for the Boss

1. **Add a `LICENSE` file** in the repository root (currently missing; boss to choose the license, noting Ultralytics dependency is AGPL-3.0).
2. **Sanitize `tests/unit/test_progress_tracker.py` line 369:** replace `nhatnam` with `<user>` in the synthetic UNC path test string (left untouched per doc-audit scope rules).
3. **Add `.ipynb_checkpoints/` to `.gitignore`** so Jupyter checkpoint files cannot be committed accidentally.
4. **Decide on `docs/superpowers/handoffs/**` before public GitHub push:** 32 historical handoff files contain local Windows/WSL paths (`D:\GW_UNIVERSITY\...`, `C:\Users\...`, `/home/nhatnam/...`). Decide whether to keep them internal/untracked, squash/exclude on public export, or sanitize them in a separate pass.
5. **Optional dataset card polish:** `datasets/fieldplant.yaml` has `homepage: null` (DOI is in `notes` / `manual_instructions`), and `datasets/bracot.yaml` still has `expected_annotations: null` / `count_status: report` even though `1,662` polygons were verified.
