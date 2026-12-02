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
| `manual` (`manual_download: true`) | `rocole`, `bracot`, `bracol`, `blackgram` | Mendeley Data datasets require interactive browser/API tokens for archive downloads rather than static direct URLs. `blackgram` is uploaded by hand; its SHA-256 is pinned |
| `manual` (`manual_download: true`) | `soycotton` | figshare (DOI 10.6084/m9.figshare.28466636, version 3). Uploaded by hand as `soycotton.zip`; the MD5 published for `SoyCotton.zip` is pinned and checked |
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
| `voc` | FieldPlant, PlantDoc, black gram | Pascal VOC XML boxes, `original_class`, `truncated`, `difficult -> ignore=1`. Black gram sets `bind_by_stem` (see its section below) |
| `labelbox` | RoCoLe | Labelbox v1/v2 polygons & boxes, `original_class`, `leaf_side` (`adaxial`/`abaxial`) |
| `via` | BRACOT | VIA polygons, rects, ellipses, `_via_img_metadata`, `original_class` |
| `coco` | Any multi-class COCO JSON; SoyCotton | Merges leaf classes to `leaf`, excludes background/weed. RLE masks (compressed or not) are decoded and written as polygons (`segmentation_source: rle`); image names are found under the images folder |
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

## Real archive layouts

The public archives in the upload set (bracot, rocole, plantdoc, blackgram) were read from the zips themselves
(the zips are not modified; the SHA-256 values are in `SHA256SUMS`). The SoyCotton layout is the published
one and has not been checked against its zip yet (see its section). Each row lists what the converter reads and
what it deliberately ignores. Layout rules live in `leafbot/data/convert/layouts.py`; they search
recursively under `data/raw/<name>/`, so a single top-level folder is handled.

| Dataset | Zip top folder and contents | Converter input (read) | Ignored (and why) |
|---|---|---|---|
| `bracot` | `bracot-data/train/` (240 JPG, `via_export_json.json`, `train_annotation_coco.json`), `bracot-data/test/` (60 JPG, same pair) | both `via_export_json.json` (VIA polygons), merged | `*_annotation_coco.json`: same objects (checked: same image names, boxes within 1 px for all 300 images) |
| `rocole` | `RoCoLe A robusta coffee leaf images dataset/Annotations/` (`RoCoLE-json.json`, `RoCoLE-coco.json`, `RoCoLE-csv.csv`, `RoCoLe-voc.tar.gz`, `RoCoLe-classes.xlsx`), `.../Photos/` (1,560 JPG) | `RoCoLE-json.json` (Labelbox v1: one `Leaf` polygon per row, `state`, `classification`) | `RoCoLE-coco.json` (URL file names, string ids: not readable by the COCO converter); CSV and VOC tar (same objects); class table |
| `plantdoc` | `PlantDoc-Object-Detection-Dataset-master/TRAIN/` and `TEST/` (JPG and XML pairs), `train_labels.csv`, `test_labels.csv` | the XML files in both folders (Pascal VOC), resolved per folder | the CSVs (same boxes as the XML: 8,921 CSV rows = 8,921 XML objects) |
| `blackgram` | `Dataset/Dataset/`: `Images/` (587 JPG, 1024x1024), `Annotations/VOC XML format/` (587 XML), `Annotations/YOLO format/` (587 txt and `Labels.txt`), `Annotations/Single CSV file/labels.csv` | the VOC XML files, each bound to the image with its own file name (`bind_by_stem`) | the YOLO txt (its boxes equal the XML exactly, 0 px) and the CSV (1 px off on 539 images); `Labels.txt` (names only) |
| `soycotton` | Published layout (not checked): `SoyCotton.zip` with `annotations/coco.json` (RLE masks), 640 PNG 1600x1200 | `annotations/coco.json` anywhere under the folder | nothing known yet |

**Split folders are information, not the test split.** Each image keeps `source_split` (`train`, `test`)
and `source_annotation` in its COCO attributes, so the dataset's own folders are visible. The project does
**not** use the datasets' test folders as the locked test split. Training data uses the project's group split
(`leafbot data split`, whole sessions to one side, leakage check), which is what the test numbers come from.

### Counts from the real archives (pasted from the run, 2026-12-01)

| Dataset | Images (converted) | Boxes (converted) | Raw objects in source | Published (card or plan) | Difference and reason |
|---|---|---|---|---|---|
| `bracot` | 300 | 1,662 | 1,662 | 300 images, 1,662 instances | none; matches |
| `rocole` | 1,560 | 1,560 | 1,560 | 1,560 images, 2,329 objects (card) | 2,329 is not reproduced by any file in the archive (VOC tar, CSV and COCO hold the same 1,560). Reported, not forced |
| `plantdoc` | 2,593 (one per XML) | 8,921 | 8,921 | 2,569 images, 8,851 boxes (plan) | 24 more images than the plan, 70 more boxes. The archive has 2,593 XML files; 2 XML reference JPGs that are not in the archive (their 5 boxes are excluded from training data). Reported, not forced |
| `blackgram` | 587 | 4,770 | 4,771 | 587 images, 4,771 boxes (card) | One object is a zero-height box (BG0559, `ymin == ymax`) and the zero-area rule drops it (`dropped_objects` = 1). Otherwise identical: every converted box equals its XML box, pixel for pixel |

Nothing is dropped in conversion for bracot, rocole and plantdoc (`dropped_objects` = 0). Each run writes
`canonical/<name>/conversion_report.json` with the inputs, the split folders, the searched patterns and the
raw object count, so these numbers can be re-checked.

### Image orientation (EXIF): the frame the labels use

A JPEG has stored pixels and an EXIF orientation tag. OpenCV's default read and Ultralytics' loader
rotate the pixels by that tag, so a label drawn on the stored pixels can look wrong to the trainer.
Each image is therefore given a label frame, decided once and never guessed (`leafbot/data/orientation.py`):

- **Declared size** (PlantDoc XML `<size>`): equal to the stored size means `stored`; equal to the stored
  size with width and height swapped, with orientation 5 to 8, means `displayed`; anything else is `ambiguous`.
- **No declared size** (RoCoLe, BRACOT, VIA and Labelbox sizes come from the image): every label point fits the
  stored frame and not the displayed frame means `stored`; the reverse means `displayed`; otherwise `ambiguous`.
- **Orientation 0 or 1**: no rotation, so no frame question (`none`).
- **Orientation 2, 3, 4**: the size is kept, so the frame cannot be decided: `ambiguous`.
- **Ambiguous images are excluded from training and listed** (file name and reason) in
  `canonical/<name>/conversion_report.json` and in the training preparation output. Labels are never changed.

**Training copies** are written in the frame the labels use. A `stored` image is written with its stored
pixels and no tag. A `displayed` image is written with the rotation applied to the pixels. Both are re-encoded
once as JPEG at quality 95 (the only lossy step). Orientation-1 images are copied byte for byte. The EDA reads
images in the same frame, so its size and outside-image counts mean what they say.

The real archives, as measured in this phase:
- **RoCoLe:** all 1,560 photos carry orientation 6 (1,501) or 8 (59). The labels are on the stored frame
  (1,558 images fit the stored frame only; 2 small, central polygons fit both frames and are excluded as
  ambiguous). Nothing is on the displayed frame.
- **BRACOT:** all 300 photos have orientation 1. No frame question.
- **PlantDoc:** of the 2,591 readable JPG, 2,557 have orientation 1 (or no tag). Among the rest, the declared
  XML size decides 21 `stored` and 5 `displayed`. 8 images are `ambiguous` and excluded: 3 with orientation 3
  (size kept, frame not decidable), 5 whose XML size matches neither frame. 2 XML names point at JPGs that are
  missing from the archive.

### Windows file names (PlantDoc)

PlantDoc contains names Windows cannot store: 183 names with `?` (for example `1421_0.jpeg?itok=FMtmgePj.jpg`),
and 10 pairs that differ only by case (`Blueberry-Leaf.jpg` and `blueberry-leaf.jpg`). On Windows the extraction
writes `%3F` for `?` and a `~2` suffix for the second name of a case pair, and writes `_name_map.json` (archive
path to disk path). `resolve_reference` reads that map first, so the XML references still reach the right file.
On Linux and macOS nothing changes. The Windows behaviour is tested with `windows=True` on every platform; the
POSIX `?` test is marked to run only on POSIX.

### Black gram (blackgram): measured 2026-12-02

The zip (SHA-256 `a92cc6fe...`, 73,637,452 bytes, CC BY 4.0, Mendeley data v1) has one top folder `Dataset/Dataset/`.
The same 4,771 objects are in three annotation files, and the converter reads the VOC XML (integer corners, object
names). The YOLO boxes equal the XML boxes exactly. The CSV is 1 px off on 539 images. The object names are
`LA` (976), `LB` (2,359) and `LC` (1,436), kept as `original_class` and mapped to `leaf`. The archive does not say
what LA, LB and LC mean. All 587 photos have EXIF orientation 1, so there is no frame question. There are no split
folders; the project's group split is used.

**Stale file names.** Seven XML files (`BG0581.xml` to `BG0587.xml`) name the next JPG in their `<filename>`: for
example `BG0581.xml` names `BG0582.jpg`. The boxes in each XML are the ones of its own file name (checked against
the CSV and the YOLO copies). The layout therefore sets `bind_by_stem`: each XML is bound to the image with its own
file name. The default VOC rule (the `<filename>`) would attach each of those seven sets of boxes to the neighbouring
JPG; `tests/unit/test_blackgram_soycotton.py` shows it. The seven images are listed in `conversion_report.json`
(`stale_xml_filename_images`) and keep the stale name as `xml_filename`.

### SoyCotton (layout not checked yet)

The figshare zip (`SoyCotton.zip`, 271,333,076 bytes, MD5 `843740e2...`, version 3, CC BY 4.0) was not on disk when
this converter was written. Its layout is the published one: `annotations/coco.json` with RLE masks, 640 PNG at
1600x1200, 7,221 soybean and 5,190 cotton leaf masks. The converter reads that file, decodes each RLE mask (the
compressed string form and the list form; the decoder is checked against pycocotools), and writes the mask as
polygons. The box is the JSON box when present and the mask box otherwise. No count is reported for SoyCotton yet:
the first real conversion must be checked against this section.

### Missing or damaged archives

- A damaged or incomplete upload is never extracted. `locate_dataset` checks, in order: the size against the card's
  `expected_zip_bytes` (`size_mismatch`), the MD5 and the SHA-256 when the card pins them (`md5_mismatch`,
  `sha_mismatch`), and that the zip can be read (`bad_zip`, for example a file cut off during the upload). The
  result carries the file size, the expected size and the advice to upload the file again through Google Drive.
  Extraction goes to `raw/<name>.partial` and is renamed only when it succeeded.
- Expected sizes are pinned for plantdoc (994,774,747 bytes), rocole (2,245,588,288), bracot (1,232,829,574),
  blackgram (73,637,452) and soycotton (271,333,076).
- `bracol`: the published Mendeley archive is a damaged zip (verified 2026-12-01: 1,407 local file headers, no
  end-of-archive record). It is not in the upload set and is not converted.
- `soycotton`: the zip was not on disk when this was written. It is not converted until it is uploaded.
- `rocole` and others: if a required annotation file is missing, conversion reports `failed` with the searched
  patterns and the first 25 names found in the folder.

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

