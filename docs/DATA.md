# Leafbot Data Tooling Guide

This guide covers the end-to-end data lifecycle for Leafbot leaf detection (T1) and leaf-side classification (T2): downloading public datasets on Colab, converting formats to canonical single-class `leaf` COCO JSON, recounting inventory statistics, capturing and preparing local field sessions, generating leakage-free splits, exporting training formats, and pushing verified archives to Google Drive.

> **Storage rule:** No images, videos, archives, weights, or run outputs live in the git repository. All data lives under `ARTIFACT_ROOT` (for example `/content/drive/MyDrive/leafbot` on Colab or the synced Google Drive folder on the laptop). The repository contains only dataset cards (`datasets/*.yaml`), code, configs, and documentation.
>
> **Test-split rule:** Never open, train on, or tune thresholds with any `splits/test.txt` before phase P9. Use `val` for all model selection and tuning decisions.

---

## 1. Storage Layout Under `ARTIFACT_ROOT`

Set `ARTIFACT_ROOT` in your environment (or pass `--artifact-root <dir>` to any `leafbot data` command):

```text
$ARTIFACT_ROOT/
  recordings/<session_id>/               # Raw field captures from laptop FrameRecorder
    frame_000000.jpg ...
    index.csv
  data/
    raw/<dataset_name>/                  # Original downloaded archives + SOURCE.md + SHA256SUMS
    staging/<dataset>/<session_id>/      # Sampled frames, dedup_groups.csv, prelabels, manifest template
    processed/<dataset_version>/         # Canonical COCO JSON, splits/*.txt, export staging
    exports/<dataset_version>/           # Zipped YOLO / RF-DETR / MMDet / COCO exports + SHA256SUMS
    INVENTORY.md                         # Recounted dataset statistics
```

---

## 2. Public Dataset Cards and Downloaders (`leafbot data download`)

Every public dataset from design plan section 5.1 (Groups A–D) has a YAML card in `datasets/<name>.yaml` specifying its homepage, license, version, format, count status, and downloadable file specs (`filename`, `url`, `url_status: verified | unverified`, optional `sha256`).

List all available dataset cards:

```bash
leafbot data download --list
```

Download a dataset with a verified direct URL on Colab (downloads to local SSD first, verifies SHA-256 if pinned, copies atomically to `$ARTIFACT_ROOT/data/raw/<name>/`, writes `SOURCE.md` and `SHA256SUMS`, and skips files already present and valid):

```bash
export ARTIFACT_ROOT=/content/drive/MyDrive/leafbot
leafbot data download plantdoc --local-dir /content/dl_tmp
```

### URL Verification Policy and Manual Cards

- Every `files[].url` entry carries `url_status` (`verified` or `unverified`, defaulting to `unverified`). `leafbot data download` **refuses** any `unverified` URL unless `--allow-unverified` is explicitly passed.
- Repository dataset cards must never ship unverified direct download URLs (enforced by `tests/unit/test_data_download.py`).
- Partial downloads resume automatically via HTTP `Range` when `--local-dir` retains `.part` files.

Current card download modes:

| Mode | Dataset cards | Why |
|---|---|---|
| `verified-url` (`manual_download: false`) | `plantdoc` | Official GitHub `master.zip` archive verified via HTTP HEAD (`200 OK`, `application/zip`) |
| `manual` (`manual_download: true`) | `fieldplant` | Roboflow Universe returns HTTP 403 to headless HEAD requests and no direct unauthenticated archive URL is verified (`homepage: null`; confirm Roboflow/Kaggle mirror from paper DOI `10.1109/ACCESS.2023.3263042`) |
| `manual` (`manual_download: true`) | `rocole`, `bracot`, `bracol` | Mendeley Data datasets require interactive browser/API tokens for archive downloads rather than static direct URLs |
| `manual` (`manual_download: true`) | `phenobench`, `growliflower`, `cvppp_lsc`, `komatsuna` | Hosted behind license acceptance, registration portals, or unverified archive filenames on academic servers |
| `manual` (`manual_download: true`) | `releaf`, `acer_nigrum` | Direct Zenodo archive filenames/DOIs must be confirmed on the project portal before pinning |
| `manual` (`manual_download: true`) | `openimages_negatives` | Sampled subset (~500 leaf-free backgrounds) generated via FiftyOne / Open Images downloader on Colab |

For manual cards, follow `manual_instructions` in `datasets/<name>.yaml` and store the downloaded archive under `$ARTIFACT_ROOT/data/raw/<name>/`. Once a direct URL is confirmed on Colab, update the card with `url_status: verified` and record the archive's `sha256`.

---

## 3. Format Converters (`leafbot data convert`)

All external formats convert into one **canonical single-class `leaf` COCO JSON** (`category_id=1`, `name="leaf"`), retaining polygon masks where available and preserving the source label under `annotation["attributes"]["original_class"]`.

Supported `--format` values:

| `--format` | Source datasets | Preserved details |
|---|---|---|
| `voc` | FieldPlant, PlantDoc | Pascal VOC XML boxes, `original_class`, `truncated`, `difficult -> ignore=1` |
| `labelbox` | RoCoLe | Labelbox v1/v2 polygons & boxes, `original_class`, `leaf_side` (`adaxial`/`abaxial`) |
| `via` | BRACOT | VIA polygons, rects, ellipses, `_via_img_metadata`, `original_class` |
| `coco` | Any multi-class COCO JSON | Merges leaf classes to `leaf`, excludes background/weed, preserves masks |
| `png_masks` | PhenoBench, GrowliFlower, ReLeaf, CVPPP LSC, KOMATSUNA | 8/16-bit integer ID masks & RGB color-coded instance masks -> polygons + tight boxes |

Example conversion with optional 20-image visual sanity check (`--check-dir`):

```bash
leafbot data convert \
  --format coco \
  --input runs/demo_data/synth/annotations/coco_train.json \
  --images runs/demo_data/synth/images \
  --output runs/demo_data/canonical/coco_all.json \
  --check-dir runs/demo_data/data_check/synth \
  --check-samples 20
```

Inspect the rendered overlay images in `--check-dir` (green = normal leaf, blue-orange = truncated, orange = ignore) before training.

---

## 4. Dataset Inventory (`leafbot data stats`)

`leafbot data stats` recounts exact images, annotated vs empty/negative images, boxes, masks, ignore/truncated counts, box area/short-side size buckets, and image resolutions. It writes `$ARTIFACT_ROOT/data/INVENTORY.md` and can write a copy to `docs/DATA_INVENTORY.md` (`--doc-copy`):

```bash
leafbot data stats \
  --coco synth_train=runs/demo_data/synth/annotations/coco_train.json \
  --coco synth_val=runs/demo_data/synth/annotations/coco_val.json \
  --artifact-root runs/demo_data/drive \
  --json-out runs/demo_data/drive/data/inventory.json
```

To scan an entire folder of converted datasets automatically:

```bash
leafbot data stats \
  --data-dir "$ARTIFACT_ROOT/data/processed" \
  --artifact-root "$ARTIFACT_ROOT" \
  --doc-copy docs/DATA_INVENTORY.md
```

---

## 5. Frame Sampling and Near-Duplicate Removal (`sample` & `dedup`)

During field runs, record video or a `FrameRecorder` session at operating speed, then sample at 1–2 FPS and group near-duplicates (64-bit DCT pHash Hamming distance `<= 6`):

```bash
# Sample frames from a video file at 2 FPS
leafbot data sample \
  --video runs/demo_data/synth/sample.mp4 \
  --out runs/demo_data/sampled \
  --fps 2.0 \
  --session s01

# Group near-duplicates (Hamming <= 6) and select the sharpest representative per group
leafbot data dedup \
  --images runs/demo_data/sampled \
  --max-hamming 6 \
  --keep sharpest \
  --out-csv runs/demo_data/dedup_groups.csv \
  --out-json runs/demo_data/dedup_summary.json
```

Sampling from a `FrameRecorder` directory (`index.csv` + JPEGs) uses `--recording <session_dir>` instead of `--video`.

---

## 6. Manifest Schema and Leakage-Free Splits (`split` & `verify-splits`)

### 6.1 `manifest.csv` Columns

Every local dataset requires a `manifest.csv` with the following columns:

| Column | Required | Allowed / example values |
|---|---|---|
| `image` | Yes | POSIX relative path under `images/` (e.g. `s01/s01_000001.jpg`) |
| `plant_id` | Yes | Unique plant identifier (e.g. `plant_014`) |
| `session_id` | Yes | Capture session identifier (e.g. `s01`, `s02`, ...) |
| `lighting` | Yes | `sun`, `shade`, `overcast`, `mixed`, `unknown` |
| `occlusion` | Yes | `low`, `medium`, `high`, `none`, `unknown` |
| `background` | Yes | `soil`, `mulch`, `weeds`, `gravel`, `concrete`, `mixed`, `unknown` |
| `labeler` | Yes | Annotator ID or initials |
| `label_version` | Yes | Labeling guide / batch version (e.g. `v1`) |
| `dedup_group` | Optional | Group ID from `dedup_groups.csv` (e.g. `grp_0003`) |
| `is_negative` | Optional | `true` / `false` (leaf-free background frames routed to `negatives.txt`) |
| `notes` | Optional | Free-text note |

### 6.2 Creating and Verifying Splits

`leafbot data split` enforces group integrity so **no `plant_id` and no `dedup_group` ever appear in two splits**, holds out whole unseen session(s) in `test` when `>= 3` sessions exist, and writes `train.txt`, `val.txt`, `test.txt`, optional `negatives.txt`, `SHA256SUMS`, and `split_summary.json`:

```bash
leafbot data split \
  --manifest runs/demo_data/manifest.csv \
  --out runs/demo_data/splits \
  --seed 42 \
  --ratios 0.7,0.1,0.2

leafbot data verify-splits \
  --manifest runs/demo_data/manifest.csv \
  --splits-dir runs/demo_data/splits
```

`verify-splits` exits non-zero if any split file checksum does not match `SHA256SUMS` or if any image, `plant_id`, or `dedup_group` leaks across splits.

---

## 7. Exporting Training Formats and Pushing to Drive (`export` & `push`)

Export canonical COCO JSON to Ultralytics YOLO, RF-DETR (Roboflow COCO), and MMDetection formats. Leaf-free negative images (`--negatives`) are exported with **empty 0-byte `.txt` files** for YOLO and zero-annotation image entries for RF-DETR and MMDetection. Pass `--max-long-side 1280` to resize large field photos cleanly while rescaling boxes and polygons.

```bash
leafbot data export \
  --coco runs/demo_data/synth/annotations/coco_train.json \
  --images runs/demo_data/synth/images \
  --out runs/demo_data/exports_staging \
  --format all \
  --split train \
  --negatives runs/demo_data/synth/images/negatives \
  --max-long-side 1280

leafbot data push \
  --src runs/demo_data/exports_staging \
  --version leaf_demo_v1 \
  --artifact-root runs/demo_data/drive
```

`leafbot data push` writes zipped archives and a verified `SHA256SUMS` file to `$ARTIFACT_ROOT/data/exports/<version>/`.

---

## 8. Model-Assisted Pre-Labeling (`leafbot data prelabel`)

Generate pre-labels importable into **CVAT** (`coco_prelabels.json`, COCO 1.0) and **Label Studio** (`label_studio_tasks.json`, percentage coordinates):

```bash
# Using a registered Leafbot detector plugin (e.g. dummy, classical_exg, or trained yolo_ultralytics)
leafbot data prelabel \
  --images runs/demo_data/synth/images/val \
  --out runs/demo_data/prelabels \
  --backend detector \
  --detector dummy \
  --conf 0.25 \
  --refine exg \
  --format both
```

On Colab with `transformers` installed, open-vocabulary pre-labeling is also supported:

```bash
leafbot data prelabel \
  --images "$ARTIFACT_ROOT/data/staging/leaf_local/s01/kept" \
  --out "$ARTIFACT_ROOT/data/staging/leaf_local/s01/prelabels" \
  --backend owlv2 \
  --prompt leaf \
  --conf 0.25 \
  --format both
```

---

## 9. End-to-End Local Capture Flow (`local-prepare` & `local-finalize`)

1. **Laptop capture:** Record field frames directly into the Drive-synced `$ARTIFACT_ROOT/recordings/<session_id>/` directory using `FrameRecorder` (`resolve_recording_dir(session_id)`).
2. **Prepare for labeling (Colab or laptop):** Sample frames, deduplicate, generate CVAT + Label Studio pre-labels, and create `manifest_template.csv`:

```bash
leafbot data local-prepare \
  --session s01 \
  --dataset leaf_local \
  --video runs/demo_data/synth/sample.mp4 \
  --artifact-root runs/demo_data/drive \
  --fps 2.0 \
  --max-hamming 2 \
  --detector dummy
```

3. **Human labeling & QA:** Upload `kept/` images and `prelabels/coco_prelabels.json` (CVAT) or `prelabels/label_studio_tasks.json` (Label Studio), follow [docs/LABELING_GUIDE.md](LABELING_GUIDE.md), complete `manifest.csv` with plant/session/condition tags, and verify 20% double-labeling agreement (`leafbot data agreement --coco-a ... --coco-b ...`).
4. **Finalize & push to Drive:** Normalize labeled COCO export, generate leakage-checked splits, export YOLO + RF-DETR + MMDet, update `INVENTORY.md`, and push zipped exports with `SHA256SUMS`:

```bash
leafbot data local-finalize \
  --dataset leaf_local \
  --version leaf_local_v1 \
  --coco <labeled_coco.json> \
  --manifest <completed_manifest.csv> \
  --images <kept_images_dir> \
  --artifact-root "$ARTIFACT_ROOT"
```

---

## 10. Image Size and Object Scale

The robot camera operates at **640x480**, whereas public datasets span many resolutions and physical leaf scales. Leafbot follows a **measure first, scale-match on export only when grounded by local data, and record everything** policy:

1. **Label and evaluate at camera resolution (640x480):** Local field captures are recorded, labeled, and evaluated at `640x480`. Fixed pixel rules — `min_box_px = 24` in postprocessing, the `16 px` short-side labeling ignore threshold, and evaluation size-bucket thresholds — are all defined in `640x480` frame pixels.
2. **Measure resolution and leaf scale in `leafbot data stats`:**
   - Every dataset report in `INVENTORY.md` and `--json-out` records the image resolution histogram (`WxH` counts), box short side and box height as fractions of image height (`p5 / p25 / p50 / p75 / p95`), and box short side projected to `640x480`-equivalent pixels (`scale = 480 / image_height`).
   - Whenever two datasets differ by more than **2.0x** in median leaf short side at `640x480`-equivalent scale, `leafbot data stats` emits a one-line warning in `INVENTORY.md`, JSON output (`scale_warnings`), and CLI output.
3. **Scale-match public exports only once the local median leaf size is known:**
   - Until local labeled field data exists, leave `--scale-to-median-leaf-px` **off** (default) and use the `INVENTORY.md` / JSON stats report as the scale evidence.
   - Once the local median leaf short side `N` (at `640x480`) is measured from local data, pass `--scale-to-median-leaf-px N` to `leafbot data export`. The exporter computes `factor = N / source_median_leaf_short_side`, clamps it to `[0.25, 2.0]`, never exceeds `--max-long-side` if specified, scales images, boxes, polygons, and RLE masks consistently, and writes `scale_factors.json` next to the export:

```bash
leafbot data export \
  --coco runs/demo_data/synth/annotations/coco_train.json \
  --images runs/demo_data/synth/images \
  --out runs/demo_data/exports_scaled \
  --format all \
  --split train \
  --max-long-side 1280 \
  --scale-to-median-leaf-px 48
```

