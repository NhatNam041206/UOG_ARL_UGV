# Fix 01: P2 (Review Round 1 of 3)

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2` (branch `phase/P2`)
> Addressing: `review-01.md` (`RV01-001`, `RV01-002`)

## Fixes Applied

### RV01-001 (MAJOR): Dataset cards URL verification, `url_status` enforcement, and `docs/DATA.md`
1. **Schema & downloader enforcement (`leafbot/data/download.py`, `leafbot/data/cli.py`):**
   - Added `url_status: Literal["verified", "unverified"] = "unverified"` and optional `url: str | None = None` to `DatasetFileSpec`, plus optional `homepage: str | None = None` to `DatasetCard`.
   - Updated `download_dataset(..., allow_unverified: bool = False)` to refuse any file with `url_status != "verified"` unless `allow_unverified=True` (CLI flag `--allow-unverified` added to `leafbot data download`).
2. **Dataset cards cleaned and HEAD-verified (`datasets/*.yaml`):**
   - Removed every unverified direct file URL across all 12 cards.
   - `plantdoc.yaml`: kept the official GitHub archive URL (`https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/archive/refs/heads/master.zip`) with `url_status: verified` (verified via HTTP HEAD `200 OK`, `Content-Type: application/zip`, `Content-Disposition: attachment; filename=PlantDoc-Object-Detection-Dataset-master.zip`).
   - All other 11 cards (`fieldplant`, `rocole`, `bracot`, `phenobench`, `growliflower`, `releaf`, `cvppp_lsc`, `komatsuna`, `openimages_negatives`, `acer_nigrum`, `bracol`) are now `manual_download: true` with `files: []` and step-by-step `manual_instructions` naming the destination `$ARTIFACT_ROOT/data/raw/<name>/`.
   - Fixed broken/wrong homepages:
     - `growliflower`: updated to `https://rs.ipb.uni-bonn.de/data/growliflower/` (HTTP HEAD `200 OK`).
     - `bracot`: updated to `https://data.mendeley.com/datasets/pmkbyjpf6k/1` (DOI `10.17632/pmkbyjpf6k.1`, HTTP HEAD `200 OK`, distinct from BRACOL's `yy2k5y8mxg/1`).
     - `acer_nigrum`: updated to `https://iowaforestrymedialibrary.org/` (HTTP HEAD `200 OK`).
     - `fieldplant`: set `homepage: null` with a note citing Moupojou et al. (IEEE Access 2023, DOI `10.1109/ACCESS.2023.3263042`) and stating that the Roboflow Universe / Kaggle mirror must be confirmed in a browser (Roboflow returns HTTP 403 to headless HEAD; previous Mendeley URL returned 500).
   - Aligned `expected_images`, `expected_annotations`, and `count_status` strictly with design plan section 5.1 (`phenobench`: `expected_annotations: null`, `count_status: recount`; `acer_nigrum` and `bracol`: `expected_annotations: null`, `count_status: report`).
3. **Documentation & tests (`docs/DATA.md`, `tests/unit/test_data_download.py`):**
   - Documented `url_status`, `--allow-unverified`, and a table explaining which cards are `verified-url` vs `manual` and why in `docs/DATA.md`.
   - Added `test_no_repo_card_has_unverified_non_null_url` asserting that no card in `datasets/*.yaml` has a non-null `url` unless `url_status == "verified"`, and that every manual card has non-empty `manual_instructions`.
   - Added `test_download_refuses_unverified_url_unless_allowed` verifying both Python API and CLI refusal without `--allow-unverified` and success with `--allow-unverified`.

### RV01-002 (MINOR): Report check list cleanup
- Updated `docs/superpowers/handoffs/2026-12-01-P2/report.md`: removed the `--no-respect-gitignore` workaround from Checks, removed item 1 from "Requests to Claude" (fixed by Claude in `.gitignore`), and pasted plain `ruff check --no-cache .` and `ruff format --check --no-cache .` (`122 files already formatted`) output.

## Checks

All checks run from `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2`.

- HTTP HEAD check on every URL remaining in `datasets/*.yaml` → exit 0:
```text
acer_nigrum            homepage                                       -> HTTP 200
bracol                 homepage                                       -> HTTP 200
bracot                 homepage                                       -> HTTP 200
cvppp_lsc              homepage                                       -> HTTP 200
fieldplant             (no URLs; homepage=null, manual_download=True)
growliflower           homepage                                       -> HTTP 200
komatsuna              homepage                                       -> HTTP 200
openimages_negatives   homepage                                       -> HTTP 200
phenobench             homepage                                       -> HTTP 200
plantdoc               homepage                                       -> HTTP 200
plantdoc               file:PlantDoc-Object-Detection-Dataset-master.zip(verified) -> HTTP 200
releaf                 homepage                                       -> HTTP 200
rocole                 homepage                                       -> HTTP 200
```

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
122 files already formatted
```

- `python -m leafbot.cli data download --list` → exit 0:
```text
acer_nigrum            group=D task=T2    (manual)
bracol                 group=D task=T2    (manual)
bracot                 group=A task=T1    (manual)
cvppp_lsc              group=B task=T1    (manual)
fieldplant             group=A task=T1    (manual)
growliflower           group=B task=T1    (manual)
komatsuna              group=B task=T1    (manual)
openimages_negatives   group=C task=negatives (manual)
phenobench             group=B task=T1    (manual)
plantdoc               group=A task=T1    (verified-url)
releaf                 group=B task=T1    (manual)
rocole                 group=A task=T1+T2 (manual)
```

- `python -m pytest -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 64 items

tests\e2e\test_smoke.py ..                                               [  3%]
tests\unit\test_check_env.py ..                                          [  6%]
tests\unit\test_cli.py ...........                                       [ 23%]
tests\unit\test_config.py .................                              [ 50%]
tests\unit\test_data_convert.py .....                                    [ 57%]
tests\unit\test_data_download.py ......                                  [ 67%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 73%]
tests\unit\test_data_splits.py ...                                       [ 78%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 84%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 87%]
tests\unit\test_registry.py ..                                           [ 90%]
tests\unit\test_sources_and_recorder.py ......                           [100%]

============================= 64 passed in 16.35s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=655928
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
Smoke test (cpu) passed: 6/6 checks.
```
