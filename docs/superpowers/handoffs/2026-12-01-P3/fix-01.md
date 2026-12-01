# Fix 01: P3 (2026-12-01)

> Author: AGY (Implementer)
> Responds to: `review-01.md` (status: `CHANGES_REQUIRED`, fix round `1 / 3`)
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3` (branch `phase/P3`, base `5e78bbc`)
> Git state: Uncommitted working tree (no commit, push, tag, or merge; Claude commits after review).

## 1. Summary

| Field | Value |
|---|---|
| Review answered | `review-01.md` (`CHANGES_REQUIRED`) |
| Issues received | 3 (0 blocker / 1 major / 2 minor) |
| Fixed / Disputed / Need boss / Deferred | 3 / 0 / 0 / 0 |

## 2. Response to each issue

### RV01-001 (MAJOR): a command in `docs/EVALUATION.md` does not work

- **Status:** `FIXED`
- **What was done:**
  1. Added `write_synthetic_manifest(images_dir, manifest_path)` to `leafbot/eval/slices.py` (without touching `leafbot/testing/synth.py`).
  2. Updated `docs/EVALUATION.md` section 4.1 so the synthetic dataset generation command also writes `runs/eval_synth/manifest.csv`, making the subsequent watershed slice evaluation command (`--manifest runs/eval_synth/manifest.csv`) run cleanly end to end and populate `slices` in `runs/eval/c0_watershed/metrics.json`.
  3. Added unit test `test_write_synthetic_manifest_produces_slice_tags` in `tests/unit/test_eval_harness.py`.
  4. Executed every command in `docs/EVALUATION.md` in a clean temporary directory (`$env:TEMP\leafbot_p3_doc_verify`) with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3` and verified `slices` keys in `runs/eval/c0_watershed/metrics.json`.
- **Files changed:**
  - `leafbot/eval/slices.py`
  - `docs/EVALUATION.md`
  - `tests/unit/test_eval_harness.py`
- **Verification commands and verbatim output (clean temp directory):**
```text
>>> python -c "from pathlib import Path; from leafbot.testing.synth import generate_synthetic_dataset; from leafbot.eval.slices import write_synthetic_manifest; ds = generate_synthetic_dataset(Path('runs/eval_synth'), seed=42); write_synthetic_manifest(ds.val_folder, ds.root / 'manifest.csv')"
>>> python -m leafbot.cli eval detect --detector classical_exg --dataset runs/eval_synth --split val --negatives runs/eval_synth/images/negatives --dataset-version synth_v1 --out runs/eval/c0_exg_otsu
Eval detect done (classical_exg:exg_otsu): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\c0_exg_otsu
>>> python -m leafbot.cli eval detect --detector classical_exg --set detector.variant=watershed --dataset runs/eval_synth --split val --manifest runs/eval_synth/manifest.csv --negatives runs/eval_synth/images/negatives --dataset-version synth_v1 --out runs/eval/c0_watershed
Eval detect done (classical_exg:watershed): mAP@0.5=0.9629, mAP@0.5:0.95=0.8311, P@op=0.9375, R@op=1.0000 -> runs\eval\c0_watershed
>>> python -m leafbot.cli eval bench --detector classical_exg --frames 500 --warmup 50 --video runs/eval_synth/sample.mp4 --dataset-version synth_v1 --out runs/eval/c0_exg_otsu
Bench done (classical_exg:exg_otsu): FPS=110.19, p50=8.33 ms, p95=13.67 ms, gpu_present=False, dropped=0
>>> python -m leafbot.cli eval compare --metrics runs/eval/c0_exg_otsu/metrics.json --metrics runs/eval/c0_watershed/metrics.json --out reports/leaderboard.md
Wrote leaderboard (2 run(s)) to reports\leaderboard.md and reports\leaderboard.csv.
watershed slices keys: ['background', 'lighting', 'occlusion', 'session_id'] lighting: ['shade', 'sun']
```

### RV01-002 (MINOR): the reported results table cannot be reproduced from the report

- **Status:** `FIXED`
- **What was done:**
  1. Regenerated all four git-ignored C0 run folders (`runs/eval/2026-12-01_c0_{exg_otsu,exg_exr,hsv,watershed}/`) and `reports/leaderboard.{md,csv}` using the exact documented dataset command (`generate_synthetic_dataset(Path('runs/eval_synth'), seed=42)` + `write_synthetic_manifest(ds.val_folder, ds.root / 'manifest.csv')`, `--dataset-version synth_v1`).
  2. Added the exact dataset-generation, `eval detect`, `eval bench`, and `eval compare` commands and the exact reproduced leaderboard table into `docs/superpowers/handoffs/2026-12-01-P3/report.md` (matching `exg_otsu` mAP@0.5 = `0.7761` and `watershed` mAP@0.5 = `0.9629` deterministically).
- **Files changed:**
  - `docs/superpowers/handoffs/2026-12-01-P3/report.md`
- **Verification commands and verbatim output:**
```text
Eval detect done (classical_exg:exg_otsu): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_exg_otsu
Bench done (classical_exg:exg_otsu): FPS=100.48, p50=9.69 ms, p95=13.32 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:exg_exr): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_exg_exr
Bench done (classical_exg:exg_exr): FPS=76.53, p50=12.83 ms, p95=16.45 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:hsv): mAP@0.5=0.7715, mAP@0.5:0.95=0.6212, P@op=0.9231, R@op=0.8000 -> runs\eval\2026-12-01_c0_hsv
Bench done (classical_exg:hsv): FPS=120.18, p50=8.08 ms, p95=10.50 ms, gpu_present=False, dropped=0
Eval detect done (classical_exg:watershed): mAP@0.5=0.9629, mAP@0.5:0.95=0.8311, P@op=0.9375, R@op=1.0000 -> runs\eval\2026-12-01_c0_watershed
Bench done (classical_exg:watershed): FPS=56.05, p50=17.54 ms, p95=21.84 ms, gpu_present=False, dropped=0
Wrote leaderboard (4 run(s)) to reports\leaderboard.md and reports\leaderboard.csv.
```

### RV01-003 (MINOR): the leaderboard shows PASS and MISS on rows that are not acceptance results

- **Status:** `FIXED`
- **What was done:**
  1. Updated `leafbot/eval/compare.py`:
     - Added the note directly under the `Targets:` line: `> Note: Acceptance targets are judged on the locked final \`test\` split only; \`val\` and \`synthetic\` rows are informational and for comparison only.`
     - Marked any row whose `dataset_version` starts with `synth` (case-insensitive) as `synthetic` in the Target column (never `PASS`/`MISS`), and marked non-`test` real rows as informational `PASS (<split>)` / `MISS (<split>)`, reserving bold `**PASS**` / `**MISS**` for `split == "test"` only.
  2. Updated `docs/EVALUATION.md` section 5 to document this rule.
  3. Updated `tests/unit/test_eval_harness.py` to assert the note text and `| synthetic |` target label in the generated `leaderboard.md`.
- **Files changed:**
  - `leafbot/eval/compare.py`
  - `docs/EVALUATION.md`
  - `tests/unit/test_eval_harness.py`
- **Generated `reports/leaderboard.md` (verbatim):**
```markdown
# Leafbot Detection Leaderboard

Targets: **mAP@0.5 >= 0.85**, **FPS >= 10.0** (measured on laptop only).
> Note: Acceptance targets are judged on the locked final `test` split only; `val` and `synthetic` rows are informational and for comparison only.

| Run | Backend | Dataset | Split | mAP@0.5 | Target | mAP@0.5:0.95 | P@op | R@op | FP/img | FPS | Speed | p50 (ms) | p95 (ms) | Config | Git |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| 2026-12-01_c0_watershed | classical_exg:watershed | synth_v1 | val | 0.9629 | synthetic | 0.8311 | 0.9375 | 1.0000 | 0.000 | 56.0 | **PASS** | 17.54 | 21.84 | `d2d9d3beb6eb` | `5e78bbc931ef` |
| 2026-12-01_c0_exg_otsu | classical_exg:exg_otsu | synth_v1 | val | 0.7761 | synthetic | 0.6918 | 0.9231 | 0.8000 | 0.000 | 100.5 | **PASS** | 9.69 | 13.32 | `45a9c4d69906` | `5e78bbc931ef` |
| 2026-12-01_c0_exg_exr | classical_exg:exg_exr | synth_v1 | val | 0.7761 | synthetic | 0.6918 | 0.9231 | 0.8000 | 0.000 | 76.5 | **PASS** | 12.83 | 16.45 | `c278a69a802b` | `5e78bbc931ef` |
| 2026-12-01_c0_hsv | classical_exg:hsv | synth_v1 | val | 0.7715 | synthetic | 0.6212 | 0.9231 | 0.8000 | 0.000 | 120.2 | **PASS** | 8.08 | 10.51 | `e7c69094f3b3` | `5e78bbc931ef` |
```

## 3. Regression checks

All commands run in `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3`:

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
101 files already formatted
```

- `python -m pytest tests -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 62 items

tests\contract\test_detector_contract.py .....                           [  8%]
tests\e2e\test_smoke.py ..                                               [ 11%]
tests\unit\test_check_env.py ..                                          [ 14%]
tests\unit\test_classical_exg.py .......                                 [ 25%]
tests\unit\test_cli.py ...........                                       [ 43%]
tests\unit\test_coco_eval.py ..                                          [ 46%]
tests\unit\test_config.py .................                              [ 74%]
tests\unit\test_eval_harness.py ......                                   [ 83%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 87%]
tests\unit\test_registry.py ..                                           [ 90%]
tests\unit\test_sources_and_recorder.py ......                           [100%]

============================= 62 passed in 20.02s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=674205
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
Smoke test (cpu) passed: 8/8 checks.
```

## 4. Scope confirmation

- Fixed ONLY RV01-001, RV01-002, and RV01-003 inside `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P3`.
- No edits to `CLAUDE.md`, `pyproject.toml`, `leafbot/core/**`, `leafbot/testing/synth.py`, or any files outside the P3 worktree.
- No commits, pushes, tags, or merges performed.
