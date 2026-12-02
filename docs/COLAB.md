# Training on Google Colab with the upload bundle

This guide is for the person who runs training. You need a Google account, a Colab GPU, and the bundle
(`leafbot-colab.zip`, `leafbot_colab_train_eda.ipynb`, `SHA256SUMS`, `README_COLAB.txt`). No git clone and no
Google Drive are required. Drive is optional and recommended, because the Colab local disk is lost when the
runtime disconnects.

The notebook does the whole chain: unpack, install, dataset upload, conversion, EDA for every dataset,
training data preparation, a smoke test, resumable training, evaluation on val, the leaderboard, the ONNX
export, and a results download. To run the same chain locally on a WSL2 GPU without Google Drive, see
[LOCAL_WSL.md](LOCAL_WSL.md).

## 1. Build the bundle (once per commit, on the laptop)

The bundle is built from the **committed** `HEAD` only. Commit first.

```bash
python scripts/make_colab_bundle.py --out dist/colab
```

The output folder contains:

| File | What it is |
|---|---|
| `leafbot-colab.zip` | The repository at `HEAD`, in a top folder `leafbot-vision/`. Includes `notebooks/` and `constraints.txt`. No `.git`, no data, weights, runs, or recordings |
| `leafbot_colab_train_eda.ipynb` | The notebook (taken from the same archive) |
| `SHA256SUMS` | SHA-256 of the zip and the notebook |
| `README_COLAB.txt` | The five steps below, the commit, and whether the tree was dirty |

A dirty working tree is refused. `--allow-dirty` builds anyway from `HEAD` and records that the uncommitted
changes are **not** in the zip.

## 2. The click path in Colab (five steps)

1. **Open the notebook.** In Google Colab: *File > Upload notebook* and choose `leafbot_colab_train_eda.ipynb`.
2. **Choose a GPU.** *Runtime > Change runtime type > Hardware accelerator: GPU* (T4, L4 or A100 if offered).
3. **Upload the bundle.** Click the folder icon on the left (the file panel). Click the upload icon and choose
   `leafbot-colab.zip`. It lands in `/content`. (Optional: check `SHA256SUMS` the same way.)
4. **Upload the datasets you have (optional).** In the file panel, create the folder `/content/data_zips`
   (right-click > New folder), then upload each archive there as `<dataset>.zip`. The names are listed in
   Step 3 of the notebook. A dataset you do not upload is listed as `missing` and skipped. A damaged or incomplete upload is reported and
   never extracted; section 6a says what to do.
5. **Run all cells.** *Runtime > Run all*. Each step prints what it did. Before Step 2, the settings form fields
   appear on the right of the cell.

Settings (Step 2 form fields):

| Field | Default | Meaning |
|---|---|---|
| `USE_DRIVE` | `False` | Mount Google Drive and store checkpoints there. Recommended |
| `DRIVE_PATH` | `/content/drive/MyDrive/leafbot` | ARTIFACT_ROOT when Drive is used |
| `DATASET_VERSION` | `colab_v1` | Name of the training data version |
| `SWEEP` | `s0_first_run` | Training sweep from `configs/sweeps/` (`s0_first_run`, `s1_models_tier1`, `s1_models_tier2`, `s2_imgsz`, `demo_tiny`) |
| `MAX_HOURS` | `1.0` | The queue stops starting new runs after this; run the cell again to resume |
| `SEED` | `42` | Seed for splits, sample grids, and training |
| `DEMO_SYNTHETIC` | `False` | Generate synthetic datasets and run the tiny CPU sweep (no real data) |

**Without Drive, everything (checkpoints included) is on the Colab local disk and is lost on disconnect.** The
notebook prints this warning when it starts. With Drive, a disconnect only interrupts the run: running Step 7
again resumes from the last checkpoint.

## 3. Trying it with no data (DEMO)

Set `DEMO_SYNTHETIC = True` in Step 2 and run all cells. The notebook creates three synthetic datasets at
320x240, 640x480, and 1280x960 with different leaf sizes. Every EDA section, the summary with its scale-mismatch
warnings, the training data preparation, a one-epoch CPU training run, the evaluation, and the results zip all
run on them. Their numbers describe the synthetic data only.

## 4. What each step produces

| Step | Output (under ARTIFACT_ROOT) |
|---|---|
| 0 Upload | `/content/leafbot-vision` (the repository), SHA check result |
| 1 Install | `constraints_colab.txt` (torch, numpy, OpenCV, and Windows-only pins removed), the package installed with `[train,web]` |
| 3 Datasets | `data/raw/<name>/` and `SOURCE.md` (archive SHA-256) for each uploaded dataset |
| 4 EDA | `data/canonical/<name>/coco.json`, `data/eda/<name>/` (`eda.json`, `EDA.md`, `plots/`, `sample_grid.png`), `data/eda/EDA_SUMMARY.md` |
| 5 Data | `data/training/<version>/` (images, COCO splits, YOLO export, `SHA256SUMS`), and a copy on `/content/data_local` |
| 6 Smoke | `leafbot smoke --level colab` (GPU, real kill and resume) |
| 7 Train | `runs/train/<run_id>/` (checkpoints, `results.csv`, `status.json`), resumable |
| 8 Evaluate | `runs/eval/<run_id>/metrics.json` (val only), `reports/leaderboard.md` |
| 9 Register | `registry/models.yaml` (ONNX, calibrator, metrics) |
| 10 Download | `leafbot_results.zip`: reports, leaderboard, metrics, EDA, registry, ONNX, calibrators. No raw data, no `.pt` |

## 5. Reading the EDA

Each dataset section shows its `EDA.md` (counts, box sizes at the raw and 640x480-equivalent scale, aspect
ratios, boxes per image, labels, annotation sanity, near-duplicates, group leakage when splits exist) and the
sample grid. The cross-dataset summary ends with the scale-mismatch warnings (two datasets whose medians differ
by more than 2x) and a short guide for the decision: rescale each dataset to the camera's median leaf size
(`leafbot data export --scale-to-median-leaf-px <px>`), or keep the originals and accept the spread.

## 6. Datasets and the upload names

Every dataset card in `datasets/*.yaml` has a row in Step 3 with its license, whether the download is manual,
the upload name (`<name>.zip`), and the card's instructions. `leaf_local` is your own labeled captures: zip
`images/`, `annotations/coco.json` (canonical single-class `leaf` COCO) and `manifest.csv` as `leaf_local.zip`.
In that COCO, each `file_name` is relative to the extraction root, so write it as `images/<file>.jpg`. The manifest
enables the plant and session group split.

**The real archives are not flat.** Each dataset zip has a top folder (for example `bracot-data/`,
`RoCoLe A robusta coffee leaf images dataset/`, `PlantDoc-Object-Detection-Dataset-master/`, `Dataset/` for black gram), and the annotation
files sit in subfolders. The converters search recursively under `data/raw/<name>/` with per-dataset rules, so
you upload the zip unchanged. The layouts, the counts and what each converter reads are in
`docs/DATA.md` under "Real archive layouts". If a required file is missing, the step reports the patterns it
searched and the names it found.

Datasets with format `classification` or `images_only` have no boxes; they are reported and not used for box EDA.

## 6a. Damaged or incomplete archives, and the Google Drive route

A large archive can be cut off during an upload. The notebook never extracts such a file. Step 3 prints one status
per dataset:

| Status | Meaning |
|---|---|
| `extracted`, `already_present` | The archive is in place |
| `missing` | No `<dataset>.zip` in `/content/data_zips`; the dataset is skipped |
| `size_mismatch` | The file size is not the size the card publishes (an incomplete upload, or not the published file) |
| `md5_mismatch`, `sha_mismatch` | The checksum is not the one the card pins |
| `bad_zip` | The zip cannot be read, for example its end-of-archive record is missing |

For `size_mismatch` and `bad_zip` the cell prints the advice: upload the whole file to Google Drive as
`MyDrive/leafbot/data_zips/<dataset>.zip`, then copy it to `/content/data_zips/`. Nothing is extracted in these
cases, and nothing is deleted either: the file stays where it is until you upload it again.

The Drive route:

1. Upload the archive to Google Drive (Drive for desktop or the Drive web page). Wait until the upload has finished.
2. In Step 2 set `USE_DRIVE = True`. The Drive-copy cell in Step 3 copies every `MyDrive/leafbot/data_zips/<dataset>.zip`
   that is missing in `/content/data_zips` or has another size. Local files of the same size are left alone.
3. Or copy one file by hand in a Colab cell:
   `!cp "/content/drive/MyDrive/leafbot/data_zips/<dataset>.zip" "/content/data_zips/<dataset>.zip"`
4. Run that dataset's cell in Step 3 again.

The Drive-copy cell compares sizes, not checksums. The locate cell then checks the checksum wherever the card pins one.
Without Drive, the copy is on the Colab local disk and is lost when the runtime disconnects.

Sizes the cards pin (bytes): plantdoc 994,774,747; rocole 2,245,588,288; bracot 1,232,829,574; blackgram 73,637,452.

## 7. Known limits

- The notebook runs `leafbot smoke --level colab`, which requires a Colab GPU and Drive, and training on a
  real dataset needs the sweep you choose to fit the GPU and the time limit (see `docs/TRAINING.md`).
- Public datasets have no plant identity, so each public image is its own plant for the split. Near-duplicates
  are still kept in the same split.
- The test split is written for the record in Step 5 and never loaded in this notebook. It is opened once, in
  the P9 final test.
- **Real Colab run not verified:** the generated notebook (`notebooks/leafbot_colab_train_eda.ipynb`) has been tested offline with `OFF_COLAB = True` on synthetic data; execution on real Google Colab GPU hardware and Drive mount has **not yet been verified**.
