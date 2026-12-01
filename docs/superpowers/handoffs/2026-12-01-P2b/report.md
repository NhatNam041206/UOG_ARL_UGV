# Handoff: P2b-scale

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2b` (branch `phase/P2b`, base `17e6002`)
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; awaiting Claude review and boss approval).

## Done

- **(1) Resolution histogram, relative & 640x480-equivalent leaf scale quantiles, and >2x mismatch warnings (`leafbot data stats`):**
  - `leafbot/data/stats.py`: Extended `DatasetStats` with `short_side_raw_px_median`, `short_side_rel_h_quantiles` (`p5/p25/p50/p75/p95` of box short side / image height), `box_height_rel_h_quantiles` (`p5/p25/p50/p75/p95` of box height / image height), and `short_side_640x480_px_quantiles` (`scale = 480 / image_height`). Added `compute_scale_mismatch_warnings()` emitting a one-line warning whenever any two datasets' median leaf short side at 640x480-equivalent scale differs by more than `2.0x`. Updated `render_inventory_markdown()` and `write_inventory()` JSON output (`reference_height_px`, `datasets`, `scale_warnings`) with resolution histograms (`WxH` counts), scale tables, and warnings.
  - `leafbot/data/cli.py` (`stats_cmd`): Echoes scale mismatch warnings when present.
  - Tests: `tests/unit/test_data_scale.py::test_stats_resolution_histogram_scale_quantiles_and_mismatch_warning`.
- **(2) Object-scale normalization on export (`leafbot data export --scale-to-median-leaf-px N`):**
  - `leafbot/data/export_scale.py`: Implemented `compute_dataset_scale_plan()` (`factor = N / median_leaf_short_side`, clamped to `[0.25, 2.0]`), `copy_or_scale_image()` (respecting `--max-long-side` cap while leaving default `--max-long-side`-only behavior unchanged), `scale_coco_segmentation()` (scaling both polygon lists and COCO RLE dict masks consistently), and `write_scale_factors_json()`.
  - `leafbot/data/export_yolo.py` & `leafbot/data/export_coco.py`: Wired optional `scale_to_median_leaf_px` (off by default) into `export_coco_to_yolo()`, `export_coco_to_rfdetr()`, and `export_coco_to_mmdet()`, writing `scale_factors.json` next to the export with per-dataset factor, source/output resolutions, clamp flag, max-long-side cap count, and resulting median leaf short side.
  - `leafbot/data/cli.py` (`export_cmd`): Added `--scale-to-median-leaf-px` option and writes top-level `scale_factors.json` when `--format all` is used.
  - Tests: `tests/unit/test_data_scale.py::test_export_scale_to_median_leaf_px_round_trip_and_clamping` (multi-resolution `1280x960` and `320x240` synthetic datasets built inside the test, verifying round-trip box/polygon accuracy within `1 px`, scaled RLE masks, `[0.25, 2.0]` clamping, `--max-long-side` cap, unchanged default behavior, and `scale_factors.json`).
- **(3) Data-driven tercile size buckets in evaluation (`leafbot eval`):**
  - `leafbot/eval/coco_eval.py`: Added `derive_area_ranges_from_coco()` computing terciles (33.3rd / 66.7th percentiles) of active leaf area at `640x480` frame scale (`scale = 480 / image_height`). Updated `evaluate_coco_dicts()` and `evaluate_detector_on_coco()` additively to accept `area_ranges_from` and always record `area_ranges_source` (`"coco_default"` or `"derived"`) and `area_ranges` (plus `area_ranges_meta` when derived) in `metrics.json`. Default stays COCO ranges (`32^2`, `96^2`) with zero change to existing numbers.
  - `leafbot/cli.py` (`eval_cmd`): Added additive `--area-ranges-from <gt.json>` option.
  - Tests: `tests/unit/test_eval_buckets.py` (tercile math, 2x-resolution frame-scale equivalence, ignore filtering, empty-GT error, `coco_default` vs `derived` recording via Python API and CLI).
- **(4) Documentation (`docs/DATA.md` & `docs/EVALUATION.md`):**
  - Added section **"Image Size and Object Scale"** to both `docs/DATA.md` (section 10) and `docs/EVALUATION.md` (section 6) documenting the camera-resolution labeling/evaluation policy, deferring export scale matching until local median leaf size is measured, and 640x480 pixel definitions for `min_box_px`, ignore threshold, and size buckets.

## Checks

All checks were run from `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2b` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2b`.

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
130 files already formatted
```

- `python -m pytest -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2b
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 88 items

tests\contract\test_detector_contract.py .....                           [  5%]
tests\e2e\test_smoke.py ..                                               [  7%]
tests\unit\test_check_env.py ..                                          [ 10%]
tests\unit\test_classical_exg.py .......                                 [ 18%]
tests\unit\test_cli.py ...........                                       [ 30%]
tests\unit\test_coco_eval.py ..                                          [ 32%]
tests\unit\test_config.py .................                              [ 52%]
tests\unit\test_data_convert.py .....                                    [ 57%]
tests\unit\test_data_download.py ......                                  [ 64%]
tests\unit\test_data_export_prelabel_flow.py ....                        [ 69%]
tests\unit\test_data_scale.py ..                                         [ 71%]
tests\unit\test_data_splits.py ...                                       [ 75%]
tests\unit\test_data_stats_sample_dedup.py ....                          [ 79%]
tests\unit\test_eval_buckets.py ..                                       [ 81%]
tests\unit\test_eval_harness.py ......                                   [ 88%]
tests\unit\test_pipeline_and_sinks.py ..                                 [ 90%]
tests\unit\test_registry.py ..                                           [ 93%]
tests\unit\test_sources_and_recorder.py ......                           [100%]

============================= 88 passed in 47.89s =============================
```

- `python -m leafbot.cli smoke --level cpu` → exit 0:
```text
[PASS] synth_dataset: train=8, val=4, neg=3, video=sample.mp4
[PASS] pipeline_image: frames=1, detections=2, schema=1
[PASS] pipeline_folder: frames=4
[PASS] pipeline_video_sync: frames=50, mp4_bytes=665787
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
[PASS] classical_baseline: frames=20, total_dets=60
[PASS] coco_eval_and_compare: mAP@0.5=0.7761, neg_fp_img=0.000, rows=1
Smoke test (cpu) passed: 8/8 checks.
```

- Re-ran documented `docs/EVALUATION.md` commands (sections 4.1, 4.2, 4.4, plus section 6 `--area-ranges-from`, cleaning up temporary `runs/` and `reports/` afterward) → exit 0, confirming existing metrics are **identical** to P3 (`exg_otsu`: `mAP@0.5=0.7761`, `mAP@0.5:0.95=0.6918`, `P@op=0.9231`, `R@op=0.8000`; `watershed`: `mAP@0.5=0.9629`, `mAP@0.5:0.95=0.8311`, `P@op=0.9375`, `R@op=1.0000`):
```text
Generated runs/eval_synth
Eval detect done (classical_exg:exg_otsu): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\c0_exg_otsu
Eval detect done (classical_exg:watershed): mAP@0.5=0.9629, mAP@0.5:0.95=0.8311, P@op=0.9375, R@op=1.0000 -> runs\eval\c0_watershed
Wrote leaderboard (2 run(s)) to reports\leaderboard.md and reports\leaderboard.csv.
Eval detect done (classical_exg:exg_otsu): mAP@0.5=0.7761, mAP@0.5:0.95=0.6918, P@op=0.9231, R@op=0.8000 -> runs\eval\c0_terciles
c0_exg_otsu: area_ranges_source=coco_default small=[0.0, 1024.0] med=[1024.0, 9216.0] large=[9216.0, 10000000000.0] rec_s=None rec_m=0.721429 rec_l=1.0
c0_watershed: area_ranges_source=coco_default small=[0.0, 1024.0] med=[1024.0, 9216.0] large=[9216.0, 10000000000.0] rec_s=None rec_m=0.907143 rec_l=1.0
c0_terciles: area_ranges_source=derived small=[0.0, 3513.67] med=[3513.67, 5123.0] large=[5123.0, 10000000000.0] rec_s=0.6 rec_m=1.0 rec_l=0.62
```

- Scope & zero-media check (`git status --short`, `git ls-files '*.jpg' '*.png' '*.mp4'`, recursive media scan) → exit 0, zero media files:
```text
 M docs/DATA.md
 M docs/EVALUATION.md
 M leafbot/cli.py
 M leafbot/data/cli.py
 M leafbot/data/export_coco.py
 M leafbot/data/export_yolo.py
 M leafbot/data/stats.py
 M leafbot/eval/coco_eval.py
?? leafbot/data/export_scale.py
?? tests/unit/test_data_scale.py
?? tests/unit/test_eval_buckets.py
```

## Results

- All existing `EVALUATION.md` metrics (`exg_otsu`, `watershed`, `smoke --level cpu`) are bit-for-bit identical to P3 with `"area_ranges_source": "coco_default"`.
- Passing `--area-ranges-from` on `synth_v1` `val` derives terciles `[3513.67, 5123.0]` px² and populates non-null recalls across all three size buckets (`recall_small=0.6`, `recall_medium=1.0`, `recall_large=0.62`) while keeping `map_50=0.7761` and `map_50_95=0.6918` unchanged.
- Real public/local dataset scale histograms and `--scale-to-median-leaf-px` target value `N` are not yet measured because real datasets are not available here (policy: option stays off until local field data exists).

## Deviations from plan

- **Added `leafbot/data/export_scale.py`:** Placed shared scale-factor computation, image resizing with clamp + `--max-long-side` cap, polygon/RLE mask scaling, and `scale_factors.json` writing in `leafbot/data/export_scale.py` (within owned `leafbot/data/export_*.py`) to avoid duplicating scaling logic across `export_yolo.py` and `export_coco.py`.
- **`leafbot data stats --json-out` schema:** Wrapped JSON stats output in `{"reference_height_px": 480, "datasets": [...], "scale_warnings": [...]}` so the JSON output includes both per-dataset scale quantiles/resolution histograms and the cross-dataset `scale_warnings` list.

## Requests to Claude

1. **`CLAUDE.md` phase marker:** Left untouched per ownership rules; please update when committing/merging `phase/P2b`.

## Open issues / questions for the boss

1. Once the first local field capture batch (~300+ frames at `640x480`) is labeled, run `leafbot data stats` across local + public datasets to inspect median leaf short side at `640x480`-equivalent scale and confirm the `--scale-to-median-leaf-px N` target for public pretraining exports.
