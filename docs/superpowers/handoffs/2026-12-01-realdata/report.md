# Handoff: realdata (dataset converters and Colab glue on the real archives)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-realdata`, branch `phase/realdata`, base `main` 6a507f8.
**Nothing committed, pushed, tagged, or merged.** The working tree holds the changes listed below.
`colab_datasets\` was only read (zips, `SHA256SUMS`, `README_DATASETS.txt`); its files are unchanged.

## Done

1. **Recursive discovery and merge** (`leafbot/data/convert/layouts.py`, new)
   - Per-dataset rules, each read from the real zip (evidence string in `LAYOUTS`):
     - `plantdoc`: `voc` over every folder named `TRAIN` or `TEST` that holds XML.
     - `bracot`: `via` over `via_export_json.json` (both split folders). `*_annotation_coco.json` excluded.
     - `rocole`: `labelbox` over `RoCoLE-json.json`. `RoCoLE-coco.json`, CSV, VOC tar, and XLSX excluded.
     - `leaf_local`: `coco` over `coco.json` (no real archive exists; no layout details claimed).
   - Several inputs are merged into one canonical COCO with unique image and annotation ids. `file_name` is relative to the extraction root. Each image keeps `source_annotation` and `source_split` attributes. The dataset's own split folders are metadata only.
   - A missing input raises `FileNotFoundError` listing the searched patterns and the first 25 names in the folder.
   - Raw object counts are compared with the canonical box count. Differences are reported as `dropped_objects`.
2. **Converters use the resolver** (`leafbot/data/convert/voc.py`, `via.py`, `labelbox.py`)
   - Image names are resolved with `resolve_reference` (`leafbot/data/names.py`, new): name map first, then the file next to the annotation, then the Windows-safe name, then a base-name search that prefers the same folder. This is what keeps the duplicate basenames between TRAIN and TEST apart.
   - Labelbox v1 (RoCoLe): `Leaf` entries become polygons. Their `state` is kept as an attribute. The plain `classification` string is kept as `classification` and used as `original_class`. The very-old Labelbox branch is unchanged.
   - VIA and VOC `file_name` now resolves relative to the annotation's own folder first.
3. **Windows extraction** (`leafbot/data/colab.py`, `_safe_extract`)
   - On Windows only: invalid characters become `%xx`, case collisions get a `~2` suffix, and `_name_map.json` records every changed member. On Linux and macOS extraction is unchanged (`extractall`).
4. **Colab glue** (`leafbot/data/colab.py`)
   - `convert_to_canonical` uses the layouts. It writes `canonical/<name>/conversion_report.json` (inputs, split folders, discovery, searched patterns, ignored files, raw object count, dropped objects, ignore and truncated flags).
   - `meta.json` `images_dir` is the extraction root, as before.
   - `prepare_training_data`: flat image names use the full relative path (`/` replaced with `__`). Before, the basename alone could collide across folders.
5. **Dataset cards** (notes only; card values unchanged): `datasets/rocole.yaml`, `bracot.yaml`, `plantdoc.yaml`, `bracol.yaml` (damaged-archive note appended). All four load with `load_dataset_card`.
6. **Docs**: `docs/DATA.md` new section "Real archive layouts" (layouts, counts, orientation, Windows names, missing archives). `docs/COLAB.md`: "The real archives are not flat" paragraph added; `leaf_local` file-name rule corrected to be relative to the extraction root.
7. **Tests**
   - `tests/unit/test_real_layouts.py` (new, synthetic trees copying the real folder names and JSON shapes, tiny generated JPGs): PlantDoc TRAIN/TEST with duplicate basenames, CSV twins, difficult flags, per-folder resolution; BRACOT two VIA files and COCO twins; RoCoLe nested Labelbox with state and classification; error messages; Windows name planning (forced `windows=True`); name-map resolution; POSIX-only `?` name test; the training flat-name rule.
   - `tests/e2e/test_real_data_zips.py` (new): marker `real_data`, reads `LEAFBOT_REAL_DATA_ZIPS`, extracts to `tmp_path`, asserts the counts below.
   - `conftest.py` (new, repository root): registers the `real_data` marker and deselects it unless `LEAFBOT_REAL_DATA_ZIPS` is set.
8. **Notebook**: no cells changed. `python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb` produces a byte-identical file (`git diff -- notebooks` is empty).

## Checks

Commands run in the worktree with `PYTHONPATH` set to the worktree root.

`python -m pytest -p no:cacheprovider tests -W ignore -o addopts="" -q -rs` (default run, no variable set):
```
372 passed, 1 skipped, 1 deselected in 253.08s (0:04:13)
SKIPPED [1] tests\unit\test_real_layouts.py:348: POSIX allows '?' in file names
```
- The skip is the POSIX-only `?` test you asked for. It does not run on Windows. It is listed here, not hidden.
- The deselected test is the real-data test (no variable set).

`LEAFBOT_REAL_DATA_ZIPS="D:/GW_UNIVERSITY/ARL/UGV/colab_datasets" python -m pytest -p no:cacheprovider tests/e2e/test_real_data_zips.py -W ignore -o addopts="" -v`:
```
tests/e2e/test_real_data_zips.py::test_real_archives_convert_with_expected_counts PASSED [100%]
1 passed in 124.33s (0:02:04)
```

`python -m ruff check .`
```
All checks passed!
ruff check exit=0
```

`python -m ruff format --check .`
```
199 files already formatted
ruff format exit=0
```

`python -m leafbot.cli smoke --level cpu`
```
[PASS] colab_demo_eda: datasets=3, eda_done=3
[PASS] colab_demo_eda_summary: summary=EDA_SUMMARY.md, warnings=2
[PASS] colab_demo_training_data: images=36, boxes=117, splits={'train': 21, 'val': 3, 'test': 12}
...
Smoke test (cpu) passed: 27/27 checks.
smoke exit=0
```

### Real pipeline run (three real zips, temp artifact root outside the repo)

Zip SHA-256 (from `locate_dataset`, matching `SHA256SUMS`):
```
bracot   d583c11c8a549878bd27a60919f7925156b4b9c7bd6a59e8f87a5714d68ef13b
rocole   31daa765fb0cc27d4b9b897fa6350aacf0087ee5771d3c7599d2ac7041b866ff
plantdoc 5a1c4e745967c7cc13b4b38c407e933c5137074932339c00e0d4fc17506c68ac
```

`convert_to_canonical` (per dataset, printed status):
```
bracot   converted  images 300   boxes 1662  raw_objects 1662  dropped 0  ignore 0  truncated 152
rocole   converted  images 1560  boxes 1560  raw_objects 1560  dropped 0  ignore 0  truncated 321
plantdoc converted  images 2593  boxes 8921  raw_objects 8921  dropped 0  ignore 1  truncated 1872
```
Inputs: bracot `test/` and `train/` `via_export_json.json`; rocole `Annotations/RoCoLE-json.json`; plantdoc `TEST/` and `TRAIN/` (XML).

`eda_for_dataset` (status and counts, from `eda.json`):
```
bracot   done  images 300  annotated 300  empty 0   boxes 1662  ignore 0  truncated 152  missing 0  corrupt 0  size_mismatch 0
rocole   done  images 1560 annotated 1560 empty 0   boxes 1560  ignore 0  truncated 321  missing 0  corrupt 0  size_mismatch 1560
plantdoc done  images 2593 annotated 2582 empty 11  boxes 8921  ignore 1  truncated 1872 missing 2  corrupt 0  size_mismatch 24
```

`summarize_eda` writes `EDA_SUMMARY.md`. Its scale warning (2x rule on median short side at 640x480-equivalent):
```
WARNING: Scale mismatch (>2.0x) between 'rocole' (median 243.3 px @ 640x480-eq) and 'plantdoc' (median 111.5 px @ 640x480-eq): ratio=2.18x.
```

`prepare_training_data` (datasets bracot, rocole, plantdoc, seed 42, ratios 0.7/0.1/0.2):
```
images 4451, boxes 12138
split_images {'train': 3115, 'val': 445, 'test': 891}
leakage: none (assert_no_split_leakage passed)
missing: plantdoc/NCLB.jpg, plantdoc/powdery-mildew-on-squash-leaves.jpg
```
Check: 4451 = 300 + 1560 + (2593 - 2). 12138 = 1662 + 1560 + 8921 - 5 (the boxes on the two missing images).

### Per-dataset EDA (from each `EDA.md`; 640x480-equivalent = scaled to 480 px height)

**bracot** (`EDA.md`)
- Counts: 300 images, 300 annotated, 0 empty, 1,662 boxes, 0 ignore, 152 truncated, 0 orphans.
- Files: 0 missing, 0 corrupt, 0 declared-vs-decoded size mismatch.
- Resolution: 4032x3024 for all 300 images.
- Short side at 640x480-eq (px): p5 72.07 / p25 102.38 / **p50 130.63** / p75 165.99 / p95 232.98. Area at 640x480-eq (px^2) median 28962.1.
- Boxes per image: median 5 (p5 3, p95 9). Aspect (w/h) median 0.63.
- Sanity: outside image 0; zero area 0; duplicate boxes 0; images without boxes 0. Near-duplicate groups: 1 (1 redundant image).

**rocole** (`EDA.md`)
- Counts: 1,560 images, 1,560 annotated, 0 empty, 1,560 boxes, 0 ignore, 321 truncated.
- Files: 0 missing, 0 corrupt, **1,560 declared-vs-decoded size mismatches** (see the orientation section; declared 2048x1152, decoded 1152x2048).
- Resolution (declared): 2048x1152: 768, 1280x720: 479, 4128x2322: 313.
- Short side at 640x480-eq (px): p5 159.59 / p25 205.17 / **p50 243.33** / p75 292.08 / p95 366.19. Area median 52463.2 px^2.
- Boxes per image: 1 for all images. Aspect (w/h) median 2.74.
- Classes: healthy 791, rust_level_1 344, red_spider_mite 167, rust_level_2 166, rust_level_3 62, rust_level_4 30.
- Sanity: **outside image 1558** (box checked against the decoded 1152x2048 frame; the boxes lie in the stored 2048x1152 frame); zero area 0; duplicate boxes 0. Near-duplicate groups: 90 (93 redundant images).

**plantdoc** (`EDA.md`)
- Counts: 2,593 images, 2,582 annotated, **11 empty**, 8,921 boxes, 1 ignore (`difficult`), 1,872 truncated.
- Files: **2 missing** (NCLB.jpg, powdery-mildew-on-squash-leaves.jpg), 0 corrupt, 24 declared-vs-decoded size mismatches.
- Resolution: very mixed (hundreds of distinct sizes). Most common: 1600x1200 (66 images), 1024x768 (56). The full table is in the EDA.md of that run.
- Short side at 640x480-eq (px): p5 35.79 / p25 71 / **p50 111.5** / p75 178.03 / p95 394.22. Area median 18193.4 px^2.
- Boxes per image: median 2 (p95 11). Boxes by COCO size bucket: small 109, medium 1,385, large 7,427 (original pixels).
- Sanity: outside image 28; zero area 0; duplicate boxes 1; images without boxes 11; missing image files 2. Near-duplicate groups: 68 (71 redundant images).
- Labels: 20 original class names (e.g. Blueberry leaf 849, Tomato leaf yellow virus 829). No side labels.

Group leakage in each EDA: "not checked, no manifest given". The three-dataset training prep above did check it (leakage: none).

### Counts against published numbers

| Dataset | Converted (images / boxes) | Published (card / plan) | Reason for any difference |
|---|---|---|---|
| bracot | 300 / 1,662 | 300 / 1,662 (card value `expected_annotations` null; the 1,662 figure is from the brief) | none |
| rocole | 1,560 / 1,560 | 1,560 / **2,329** (card) | the archive holds 1,560 polygons in every file that carries them (JSON, CSV, VOC tar). 2,329 is not reproduced by any file here. Reported, not forced. Card value left as published |
| plantdoc | 2,593 / 8,921 | 2,569 / 8,851 (plan) | the archive has 2,593 XML files, and the CSV rows and XML objects both give 8,921. 2 XML references to missing JPGs. Reported, not forced |

## Results

- Converted canonical COCO and EDA are in the temp artifact root, which has been deleted (see Deviations). The numbers above are reproduced from the pasted outputs.
- `real_data` integration test: `1 passed` (above).
- No run folder with `run.json` is produced in this phase (no training). No metric is reported in this handoff.

## Deviations from plan

1. **`real_models` marker does not exist.** I searched the repository (`grep` for `real_models`, `markers`, `addopts`): no such marker is used or registered. I created the `real_data` marker in `conftest.py` with the same behaviour you described (deselected unless the variable is set). **Request:** tell me if the existing marker is named elsewhere (another branch) so the names match.
2. **`pyproject.toml` not edited** (rule). `addopts = "-q"` is unchanged; the deselection hook is in `conftest.py`.
3. **Windows name handling instead of WSL.** I did not use WSL. The Windows-only sanitiser and `_name_map.json` were implemented and run on this Windows machine. Linux behaviour is unchanged by design, but **not run** on Linux or WSL (see UNVERIFIED).
4. **`leaf_local` layout:** no real archive exists. The layout only says "`coco.json` anywhere under the folder"; I removed a `images/` subfolder assumption that broke the existing contract (`meta.json` `images_dir` = extraction root). Documented in COLAB.md: file names are relative to the extraction root.
5. **Training-name collisions fixed** in `prepare_training_data` (full relative path). This was a bug that would have merged duplicate basenames across TRAIN and TEST.
6. **EXIF orientation not changed** in any file. This is a training decision (see BLOCKED).
7. **Card values not changed** (`expected_annotations` 2329 for rocole, 8851 for plantdoc). Only notes changed.
8. **`convert_inputs` signature** takes both the extraction root and the images root (needed for `leaf_local`), and `convert_to_canonical` writes `conversion_report.json` (an extra file, not in the plan).

## Open issues / questions for the boss

### BLOCKED (needs a decision before a training run uses these data)

- **RoCoLe EXIF orientation (1,560 of 1,560 photos).** Each photo has EXIF orientation 6 (1,501) or 8 (59). All 1,560 polygons lie in the **stored** frame (e.g. 2048x1152) and none in the rotated frame (1152x2048). Readers that apply EXIF (OpenCV `imread` default, PIL `exif_transpose`, Ultralytics' loader) show the photos rotated relative to the labels. Options:
  - (a) rewrite only the EXIF orientation tag to 1 in the training copy (no pixel change; the displayed frame becomes the stored frame the labels use). **Recommended.**
  - (b) rotate the pixels and the polygon coordinates together.
  Not applied. The raw zip is untouched.
- **PlantDoc orientation.** 36 readable JPG carry an orientation tag other than 1 (6: 21, 8: 5, 3: 3, 0: 7). The XML sizes do not follow one frame consistently; the EDA reports 24 declared-vs-decoded mismatches. Needs a per-image rule or a decision to exclude those images.
- **2,329 (RoCoLe card).** The archive does not contain it. Decide whether to change the card value to 1,560 or keep the published figure with the note.

### UNVERIFIED

- **Linux and WSL.** The PlantDoc `?` and case-collision handling was tested on Windows only (`windows=True` forced in the unit tests; the real extraction ran on Windows). The POSIX `?` test is skipped here by design. Not run on Linux/WSL.
- **Real Colab.** Not run. No Colab session was used in this phase.
- **RoCoLe side labels (adaxial/abaxial).** Not in the archive. The filename letter E/H is an unverified hypothesis and is **not** encoded anywhere. The T2 side task cannot be built from this archive.
- **BRACOL.** Not converted (damaged archive; not in the upload set). The damage was verified on 2026-12-01 (1,407 local headers, no end-of-archive record), as recorded in the card note.
- **Near-duplicate grouping** (pHash, Hamming <= 6) is reported, not acted on.

### Requests to Claude

- `real_models` marker: absent (see Deviations 1).
- `pyproject.toml`: marker and `addopts` not changed (rule). Please confirm whether you want the marker registered there instead of `conftest.py`.
- Permission to decide the RoCoLe EXIF option above (a or b) and the PlantDoc per-image rule.
- Notebook: unchanged; regenerated output is byte-identical.

### Cleanup

- Temporary extractions deleted: the scratch artifact roots (`scratchpad\real_art`, `scratchpad\pipe`, `scratchpad\inspect`, `scratchpad\plantdoc_xml`) and the pytest `tmp_path` folders from the real-data run (4.3 GB). Pytest's `witcurrent` pointer remains as a dangling link.
- `colab_datasets\`: the three zips, `SHA256SUMS`, `README_DATASETS.txt`, and `_not_for_upload\` are unchanged (not written to).
