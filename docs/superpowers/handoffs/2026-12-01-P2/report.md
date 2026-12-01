# Handoff: P2

> Date: 2026-12-01
> Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2` (branch `phase/P2`)
> Implementer: AGY
> Git state: Uncommitted working tree (no commits, pushes, tags, or merges; awaiting Claude review and boss approval).

## Done

- **Shared data I/O & canonical COCO utilities:**
  - `leafbot/data/__init__.py`: Package exports.
  - `leafbot/data/_io.py`: `resolve_artifact_root()`, `sha256_file()`, `atomic_write_bytes()`, `atomic_write_text()`, `atomic_copy()`, `write_sha256sums()`, `verify_sha256sums()`, `iter_images()`.
  - `leafbot/data/coco_utils.py`: Canonical single-class `leaf` COCO schema (`category_id=1`), `empty_coco()`, `load_coco()`, `save_coco()`, `clip_bbox_xywh()`, `polygon_to_bbox_and_area()`, `mask_to_polygons_and_bbox()`, `is_border_truncated()`, `get_image_size()`, `validate_canonical_coco()`.
- **P2.1 Downloaders and dataset cards:**
  - `datasets/*.yaml` (12 strict dataset cards covering every dataset in design plan section 5.1 A–D): `fieldplant.yaml`, `plantdoc.yaml`, `rocole.yaml`, `bracot.yaml`, `phenobench.yaml`, `growliflower.yaml`, `releaf.yaml`, `cvppp_lsc.yaml`, `komatsuna.yaml`, `openimages_negatives.yaml`, `acer_nigrum.yaml`, `bracol.yaml`.
  - `leafbot/data/download.py`: Strict Pydantic `DatasetCard` / `DatasetFileSpec`, `load_dataset_card()`, `list_dataset_cards()`, and resumable `download_dataset()` supporting `http://`, `https://`, and `file://`, HTTP `Range` (206) resume from `.part` files, skip-if-valid, atomic copy from local staging to `$ARTIFACT_ROOT/data/raw/<name>/`, SHA-256 verification, `SOURCE.md` generation, and `SHA256SUMS`.
  - Tests: `tests/unit/test_data_download.py` (all 12 cards validated; local `file://` download + skip-on-rerun; local temp HTTP server with HTTP 206 Range resume + bad SHA-256 rejection; manual-download card error).
- **P2.2 Format converters and visual checker:**
  - `leafbot/data/convert/__init__.py`: Format registry (`CONVERTERS`) and `convert_dataset()` dispatcher.
  - `leafbot/data/convert/voc.py`: Pascal VOC XML (FieldPlant, PlantDoc) -> canonical `leaf` COCO JSON (`original_class`, `truncated`, `difficult -> ignore=1`).
  - `leafbot/data/convert/labelbox.py`: Labelbox JSON/NDJSON v1 & v2 (RoCoLe) -> canonical `leaf` COCO JSON with polygon masks, `original_class`, and leaf-side classification metadata.
  - `leafbot/data/convert/via.py`: VIA JSON (BRACOT) -> canonical `leaf` COCO JSON (polygons, rects, ellipses, `_via_img_metadata`, `original_class`).
  - `leafbot/data/convert/coco.py`: Multi-class COCO normalizer -> canonical single-class `leaf` COCO JSON preserving masks and `original_class`, dropping non-leaf background classes.
  - `leafbot/data/convert/png_masks.py`: PNG instance masks (PhenoBench, GrowliFlower, ReLeaf, CVPPP LSC, KOMATSUNA) supporting both 8/16-bit integer ID masks and RGB color-coded masks -> polygon masks + tight boxes + pixel area.
  - `leafbot/data/convert/visualize.py`: `draw_coco_annotations()`, `render_data_check()` (renders up to 20 random overlays to `runs/data_check/<name>/`), and `render_labeling_guide_examples()` (generates synthetic GOOD vs BAD panels on demand with zero images committed to git).
  - Tests: `tests/unit/test_data_convert.py` (2 hand-made samples per converter for all 5 formats + canonical schema validation + visual check & guide-example rendering).
- **P2.3 Dataset inventory and inter-annotator agreement:**
  - `leafbot/data/stats.py`: `compute_dataset_stats()`, `discover_coco_datasets()`, `render_inventory_markdown()`, `write_inventory()` (writes `$ARTIFACT_ROOT/data/INVENTORY.md`, optional `--doc-copy` such as `docs/DATA_INVENTORY.md`, and optional JSON), plus `compute_inter_annotator_f1()` (box-level F1 at IoU >= 0.5 for design 5.3 QA).
  - Tests: `tests/unit/test_data_stats_sample_dedup.py`.
- **P2.4 Frame sampler and perceptual-hash dedup:**
  - `leafbot/data/sample_frames.py`: `sample_video_frames()` and `sample_recording_frames()` extracting frames at target FPS + `frames.csv`.
  - `leafbot/data/dedup.py`: 64-bit DCT `compute_phash()`, `hamming_distance()`, `group_near_duplicates()` (Union-Find grouping at Hamming <= 6, sharpest/first representative selection, `dedup_groups.csv`, JSON summary), and `load_dedup_groups_csv()`.
  - Tests: `tests/unit/test_data_stats_sample_dedup.py`.
- **P2.5 Manifest schema and leakage-free group splits:**
  - `leafbot/data/manifest.py`: Strict `ManifestRow` Pydantic model (`image, plant_id, session_id, lighting, occlusion, background, labeler, label_version` + optional `dedup_group, is_negative, notes`), `load_manifest()`, `save_manifest()`, `validate_manifest()`.
  - `leafbot/data/splits.py`: `make_splits()` (deterministic 70/10/20 group split keeping `plant_id` and `dedup_group` atomic units intact, holding out whole unseen session(s) in `test` when >= 3 sessions exist, routing `is_negative` rows to `negatives.txt`, writing `splits/*.txt`, `SHA256SUMS`, `split_summary.json`), `check_split_leakage()`, `assert_no_split_leakage()` (`SplitLeakageError`), `verify_splits_dir()`, `filter_coco_by_images()`.
  - Tests: `tests/unit/test_data_splits.py` (including explicit plant leakage, dedup-group leakage, and tampered SHA256SUMS failure tests).
- **P2.6 Exporters and Drive push:**
  - `leafbot/data/export_yolo.py`: `export_coco_to_yolo()` (YOLO detection + optional YOLO-seg polygons, empty 0-byte `.txt` files for negatives, optional `--max-long-side` resize, `dataset.yaml`) and `import_yolo_to_coco()`.
  - `leafbot/data/export_coco.py`: `export_coco_to_rfdetr()`, `export_coco_to_mmdet()`, `import_coco_export()`, and `push_dataset_export()` (zips exports atomically to `$ARTIFACT_ROOT/data/exports/<version>/` with verified `SHA256SUMS`).
  - Tests: `tests/unit/test_data_export_prelabel_flow.py` (round-trip verification within 1 px across YOLO, RF-DETR, and MMDet; empty negative label checks; zip + `SHA256SUMS` push verification).
- **P2.7 Pre-labeling:**
  - `leafbot/data/prelabel.py`: `prelabel_images()` supporting any registered Leafbot detector plugin (`DETECTORS`), optional lazy `owlv2` / `grounding_dino` open-vocabulary backends, optional ExG polygon mask refinement (`--refine exg`) and SAM hook, outputting CVAT-compatible COCO 1.0 (`coco_prelabels.json`) and Label Studio pre-annotation tasks (`label_studio_tasks.json`) with `validate_label_studio_tasks()`.
  - Tests: `tests/unit/test_data_export_prelabel_flow.py`.
- **P2.8 Local data flow & CLI wiring:**
  - `leafbot/data/local_flow.py`: `prepare_local_session()` (`$ARTIFACT_ROOT/recordings/<session>/` -> sample -> dedup -> prelabel -> `manifest_template.csv`) and `finalize_local_dataset()` (normalize -> validate manifest -> leakage-checked splits -> export YOLO/RF-DETR/MMDet/COCO -> `INVENTORY.md` -> Drive `push`), keeping all data strictly under `$ARTIFACT_ROOT`.
  - `leafbot/data/cli.py`: Typer subcommand group (`download`, `convert`, `stats`, `sample`, `dedup`, `split`, `verify-splits`, `export`, `push`, `prelabel`, `local-prepare`, `local-finalize`, `agreement`, `render-guide-examples`).
  - `leafbot/cli.py`: Edited **only** the `data` subcommand block (lines 163–166) to mount `data_app`.
  - Tests: `tests/unit/test_data_export_prelabel_flow.py`.
- **P2.9 Documentation:**
  - `docs/DATA.md`: Complete developer guide covering storage layout, dataset cards, download, convert, visual checks, stats/inventory, sampling, dedup, manifest, leakage-free splits, export, push, pre-labeling, and local capture flow.
  - `docs/LABELING_GUIDE.md`: Annotator guide covering single-class `leaf` blade rules, 30% visibility & 16 px short-side `ignore` threshold, `truncated` flag, overlapping leaves, manifest tags, GOOD vs BAD ASCII diagrams + on-demand synthetic PNG generator (`leafbot data render-guide-examples`), and 20% double-labeling F1 >= 0.85 QA protocol.

## Checks

All checks were run from `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2` with `PYTHONPATH=D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P2`.

- `ruff check --no-cache .` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache .` → exit 0:
```text
122 files already formatted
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
[PASS] pipeline_video_sync: frames=50, mp4_bytes=650053
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] recorder_replay: frames=10, timestamps_exact=True
Smoke test (cpu) passed: 6/6 checks.
```

- `docs/DATA.md` & `docs/LABELING_GUIDE.md` CLI walkthrough on synthetic data (in temporary `runs/`, removed afterwards) → all exit 0:
```text
>>> generate synthetic dataset
Generated synth + manifest: 19 rows
>>> python -m leafbot.cli data download --list
acer_nigrum            group=D task=T2    (url)
bracol                 group=D task=T2    (url)
bracot                 group=A task=T1    (url)
cvppp_lsc              group=B task=T1    (manual)
fieldplant             group=A task=T1    (url)
growliflower           group=B task=T1    (url)
komatsuna              group=B task=T1    (url)
openimages_negatives   group=C task=negatives (manual)
phenobench             group=B task=T1    (url)
plantdoc               group=A task=T1    (url)
releaf                 group=B task=T1    (url)
rocole                 group=A task=T1+T2 (url)
>>> python -m leafbot.cli data convert ...
Converted (coco): images=12, annotations=41 -> runs\demo_data\canonical\coco_all.json
Rendered 12 visual check image(s) -> runs\demo_data\data_check\synth
>>> python -m leafbot.cli data stats ...
Inventory written (2 dataset(s), 16 images, 55 boxes) -> runs\demo_data\drive\data\INVENTORY.md
>>> python -m leafbot.cli data sample ...
Sampled 10 frame(s) (src_fps=10.00, target_fps=2.00) -> runs\demo_data\sampled
>>> python -m leafbot.cli data dedup ...
Dedup complete: total=10, groups=1, kept=1, dropped=9
>>> python -m leafbot.cli data split ...
Splits written to runs\demo_data\splits: train=10, val=2, test=4, negatives=3
>>> python -m leafbot.cli data verify-splits ...
Splits verified cleanly (zero leakage, hashes OK): runs\demo_data\splits
>>> python -m leafbot.cli data export ...
[yolo] images=12, neg=3, boxes=41 -> runs\demo_data\exports_staging\yolo
[rfdetr] images=12, neg=3, boxes=41 -> runs\demo_data\exports_staging\rfdetr\train\_annotations.coco.json
[mmdet] images=12, neg=3, boxes=41 -> runs\demo_data\exports_staging\mmdet\annotations\instances_train.json
>>> python -m leafbot.cli data push ...
Pushed 3 archive(s) -> runs\demo_data\drive\data\exports\leaf_demo_v1 (verified=True, sums=SHA256SUMS)
>>> python -m leafbot.cli data prelabel ...
Pre-labeled 4 image(s) with 8 box(es) (backend=detector:dummy, refine=exg).
>>> python -m leafbot.cli data local-prepare ...
Prepared session=s01: sampled=10, kept=3, prelabels=6 -> runs\demo_data\drive\data\staging\leaf_local\s01
>>> python -m leafbot.cli data agreement ...
{
  "shared_images": 4.0,
  "matched_boxes": 14.0,
  "boxes_a": 14.0,
  "boxes_b": 14.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0
}
>>> python -m leafbot.cli data render-guide-examples ...
Rendered 3 guide example image(s) -> runs\guide_examples
Cleaned up runs/.
```

- Scope & zero-media check (`git diff leafbot/cli.py`, `git ls-files '*.jpg' '*.png' '*.mp4'`, and recursive media scan) → exit 0, empty media list, and only the `data` subcommand block touched in `leafbot/cli.py`:
```diff
diff --git a/leafbot/cli.py b/leafbot/cli.py
index 5585b40..cfbd38c 100644
--- a/leafbot/cli.py
+++ b/leafbot/cli.py
@@ -160,10 +160,9 @@ def smoke(
     typer.echo(f"Smoke test ({level}) passed: {len(steps)}/{len(steps)} checks.")
 
 
-@app.command()
-def data() -> None:
-    """Download, convert, inspect, split, and export datasets (P2)."""
-    typer.echo("Data tooling is stubbed in P1 and will be implemented in phase P2.")
+from leafbot.data.cli import data_app  # noqa: E402
+
+app.add_typer(data_app, name="data")
 
 
 @app.command()
```

## Results

- No model training, COCO evaluation, or real-dataset downloads were run in P2 (all P2 tooling was built and verified end-to-end on deterministic synthetic data, local `file://` archives, and a local `127.0.0.1` HTTP Range test fixture).

## Deviations from plan (including what could not be run)

- **No Colab, Google Drive, or live internet access in this environment:**
  - **P2.1 real dataset downloads:** Could not download the real public archives (FieldPlant, PlantDoc, RoCoLe, BRACOT, PhenoBench, GrowliFlower, ReLeaf, KOMATSUNA, Acer nigrum, BRACOL) from the internet or write to `MyDrive/leafbot/`. `sha256` fields in `datasets/*.yaml` remain `null` until the first Colab run records real archive checksums. Download, skip-if-valid, HTTP 206 Range resume, `SOURCE.md`, `SHA256SUMS`, and checksum-failure paths were verified locally via `file://` and a local `127.0.0.1` HTTP fixture (`tests/unit/test_data_download.py`).
  - **P2.2 visual checks on real datasets:** Verified `render_data_check()` on synthetic converted datasets; real 20-image-per-dataset visual checks under `runs/data_check/<name>/` will be run on Colab after downloading real datasets.
  - **P2.3 real `docs/DATA_INVENTORY.md` recount:** `leafbot data stats` supports writing both `$ARTIFACT_ROOT/data/INVENTORY.md` and `--doc-copy docs/DATA_INVENTORY.md`, verified on synthetic datasets. No `docs/DATA_INVENTORY.md` with fake/synthetic numbers was committed to the repo; real recounts replacing the "recount" cells will be generated once real datasets are downloaded on Colab.
  - **P2.6 Drive push visibility:** Verified `leafbot data push` against a temporary local `artifact_root` directory (zips + verified `SHA256SUMS`); pushing to real `MyDrive/leafbot/data/exports/` requires Colab/Drive access.
  - **P2.7 CVAT / Label Studio live UI import & GPU open-vocab/SAM:** Verified canonical COCO 1.0 JSON and Label Studio percentage-coordinate task JSON schemas programmatically (`validate_canonical_coco`, `validate_label_studio_tasks`) with the `dummy` detector and `exg` mask refiner. Live opening inside a running CVAT/Label Studio server and GPU inference with `owlv2` / `grounding_dino` / `sam` weights could not be executed here.
  - **P2.8 real robot field capture:** Simulated end-to-end with `FrameRecorder` on a synthetic video writing to a temporary `$ARTIFACT_ROOT/recordings/s01/` and running `prepare_local_session` -> `finalize_local_dataset`.
- **P2.9 labeling guide visual examples without committing binary PNGs:** To keep zero `.png`/`.jpg` files in the repo, `docs/LABELING_GUIDE.md` includes ASCII GOOD vs BAD diagrams plus the reproducible command `leafbot data render-guide-examples --out <dir>` (`leafbot/data/convert/visualize.py`) that renders synthetic side-by-side PNG examples on demand.

## Requests to Claude

1. **`CLAUDE.md` phase marker:** Left untouched per phase ownership rules (`Current phase: P1.`). Please update when committing/merging P2 and P3.
2. **`leafbot/storage.py` consolidation (P4.1):** Did not edit `leafbot/storage.py` (outside P2 ownership). Artifact-root resolution, atomic file copies, and `SHA256SUMS` helpers currently live in `leafbot/data/_io.py` and can be unified with `leafbot/storage.py` in P4.1.
3. **`leafbot/testing/smoke.py`:** Left untouched (owned by P3 in parallel). All P2 components are covered by `tests/unit/test_data_*.py`.

## Open issues / questions for the boss

1. Confirm the labeling rules in `docs/LABELING_GUIDE.md` (blade-only box excluding petiole, >= 30% visible and > 16 px short side, `truncated` and `ignore` rules, and 20% double-labeling F1 >= 0.85 gate).
2. Confirm whether `cvppp_lsc` and `openimages_negatives` should be downloaded manually for Colab pretraining or deferred until after Group A (FieldPlant, PlantDoc, RoCoLe, BRACOT) + local data are ready.
3. Run `leafbot data download <name>` and `leafbot data stats --doc-copy docs/DATA_INVENTORY.md` on Colab once Drive is mounted to populate archive SHA-256 hashes in `datasets/*.yaml` and replace the "recount" cells in the inventory.
