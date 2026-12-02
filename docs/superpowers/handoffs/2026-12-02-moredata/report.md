# Handoff: moredata (black gram converter, SoyCotton converter, damaged archives)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-moredata`, branch `phase/moredata`, base `main` da1ffe9.
**Nothing committed, pushed, tagged, or merged.** Changes are in the working tree only.
`colab_datasets\` was only read. The four zips keep their sizes (blackgram 73,637,452; bracot 1,232,829,574;
plantdoc 994,774,747; rocole 2,245,588,288). `soycotton.zip` is not on disk.

## Done

1. **Black gram** (`datasets/blackgram.yaml`, `leafbot/data/convert/layouts.py`, `voc.py`)
   - The archive was inspected on the zip itself. Layout: `Dataset/Dataset/` with `Images/` (587 JPG, 1024x1024,
     EXIF orientation 1 on all), `Annotations/VOC XML format/` (587 XML), `Annotations/YOLO format/` (587 txt and
     `Labels.txt`), `Annotations/Single CSV file/labels.csv`.
   - Converter input is the **VOC XML**. Checked on the archive: the YOLO boxes equal the XML boxes exactly
     (0 px, same 4,771 objects); the CSV is 1 px off on 539 images (48 exact). The XML has integer corners and
     the object names.
   - Original classes are kept as `original_class`: LA 976, LB 2,359, LC 1,436. All are mapped to `leaf`. The
     archive does not say what LA, LB and LC mean.
   - **Defect found and handled:** seven XML files (`BG0581.xml` to `BG0587.xml`) name the next JPG in
     `<filename>`. The default VOC rule would attach each set of boxes to the neighbouring image. The layout sets
     `bind_by_stem`: each XML is bound to the image with its own file name. The stale name is kept as
     `attributes.xml_filename` and listed in `conversion_report.json` (`stale_xml_filename_images`, 7 entries).
   - Label frame: all 587 `none` (orientation 1, no frame question).

2. **SoyCotton** (`datasets/soycotton.yaml`, `layouts.py`, `convert/coco.py`, new `convert/rle.py`)
   - **Not run on the real zip: the zip is not on disk.** Built from the published layout only:
     `annotations/coco.json` with RLE masks. The converter is tested on synthetic fixtures.
   - `convert/rle.py` decodes COCO RLE (compressed string and uncompressed list) with numpy. It is checked against
     pycocotools in a unit test (`tests/unit/test_blackgram_soycotton.py`).
   - The COCO converter writes each mask as polygons (`segmentation_source: rle`), so no RLE reaches the YOLO
     export. The JSON box is used when present; otherwise the mask box. Image names are found under the
     extraction folder (`resolve_reference`), so a name without its folder still resolves.
   - Card: `manual_download: true`, figshare DOI `https://doi.org/10.6084/m9.figshare.28466636`, MD5
     `843740e2c003d395dd42cd7dbb68c90b` pinned for upload name `soycotton.zip`, `expected_zip_bytes` 271,333,076.
     Published counts (640 images, 12,411 masks = 7,221 soybean + 5,190 cotton) are recorded as `count_status: report`
     (not measured).

3. **Damaged or incomplete archives** (`leafbot/data/colab.py`, `leafbot/data/download.py`)
   - `locate_dataset` returns a status and never raises for a bad archive. Order of checks: size against
     `expected_zip_bytes` (`size_mismatch`), MD5 then SHA-256 when pinned (`md5_mismatch`, `sha_mismatch`), then
     opening the zip (`bad_zip`, with the exception text). Each non-extracted result carries the file size, the
     expected size (when pinned) and the advice text.
   - The advice (`upload_advice`) says to upload the whole file to Google Drive as
     `MyDrive/leafbot/data_zips/<name>.zip` and copy it with `!cp`. Paths are POSIX even when built on Windows.
   - Extraction goes to `raw/<name>.partial` and is renamed only on success. A killed or failed run leaves no
     folder that looks already present. A leftover `.partial` from a killed run is removed on the next call.
   - Expected sizes pinned: plantdoc 994,774,747; rocole 2,245,588,288; bracot 1,232,829,574; blackgram 73,637,452;
     soycotton 271,333,076.
   - `print_locate_result` prints the status and the advice. `copy_zips_from_drive` copies from Drive where the
     local file is missing or has another size (matching files are left alone). The notebook has a Drive-copy cell
     (runs only when `USE_DRIVE` is True) before the locate cells.

4. **Notebook**: regenerated with `python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb`.
   Step 3 text covers bad archives and the Drive route. Each locate cell prints through `print_locate_result`.
   The notebook test (`committed notebook equals generator output`) passes.

5. **Tests** (all synthetic except one marked real test)
   - `tests/unit/test_blackgram_soycotton.py` (new, 16 tests): nested black gram tree with stale `<filename>` and
     YOLO/CSV distractors; the default VOC rule shown to misbind; `bind_by_stem` as a per-dataset rule; RLE against
     pycocotools (compressed and uncompressed); RLE polygons and tight box; SoyCotton COCO with RLE (mask-derived
     box, species kept, names found under a subfolder); card values; size mismatch; truncated zip (`bad_zip`, no
     folder left); same-size garbage; interrupted-extraction retry; MD5 pin; advice printing; Drive copy.
   - `tests/e2e/test_real_data_zips.py`: new `test_blackgram_real_archive_counts` under the existing `real_data`
     marker (`LEAFBOT_REAL_DATA_ZIPS`). The module docstring now names blackgram.zip.

6. **Docs**: `docs/DATA.md` (blackgram and SoyCotton rows in the real-layout table, counts, the black gram section,
   the SoyCotton section marked "layout not checked yet", the damaged-archive statuses and pinned sizes).
   `docs/COLAB.md` (section 6a: statuses, the advice, the Drive route, pinned sizes; "upload" step points to 6a).

## Counts: black gram against the published numbers

| | Published (card, brief) | Measured on the real zip | Explanation |
|---|---|---|---|
| Images | 587 | 587 converted, 587 used | none |
| Objects (XML = YOLO = CSV) | 4,771 | 4,771 raw objects in XML, YOLO and CSV | none |
| Boxes converted | 4,771 | **4,770** | one object is zero-height (BG0559, LB, `ymin == ymax == 746`). The existing zero-area rule drops it; `dropped_objects` = 1 |

Every converted box equals its XML box pixel for pixel (checked for all 587 images; the one image with the dropped
box has 12 of 13). The published figure is not forced: the 4,770 boxes are what the pipeline produces, and the
difference is the one zero-height object.

## Checks (run in the worktree, `PYTHONPATH` = worktree root)

`python -m pytest -p no:cacheprovider tests -W ignore -rs` (full default run):
```
401 passed, 2 deselected in 279.16s (0:04:39)
```
No SKIPPED line (`grep -c SKIPPED` = 0). The 2 deselected are the real-data tests (no variable set).

Real-data tests (`LEAFBOT_REAL_DATA_ZIPS="D:/GW_UNIVERSITY/ARL/UGV/colab_datasets"`):
```
tests/e2e/test_real_data_zips.py::test_blackgram_real_archive_counts PASSED   (16.30 s)
tests/e2e/test_real_data_zips.py::test_real_archives_convert_with_expected_counts PASSED
tests/e2e/test_real_data_zips.py ... 2 passed in 165.00s (0:02:45)
```
The second is the existing three-archive test, re-run because the VOC and COCO converters changed. Its counts are
unchanged: bracot 300/1,662, rocole 1,560/1,560, plantdoc 2,593/8,921.

`python -m ruff check .` → `All checks passed!`
`python -m ruff format --check .` → `203 files already formatted`

`python -m leafbot.cli smoke --level cpu`:
```
[PASS] colab_demo_eda: datasets=3, eda_done=3
[PASS] colab_demo_eda_summary: summary=EDA_SUMMARY.md, warnings=2
[PASS] colab_demo_training_data: images=36, boxes=117, splits={'train': 21, 'val': 3, 'test': 12}
Smoke test (cpu) passed: 27/27 checks.
exit 0
```
Note: the command in the brief ends with a `.`; the CLI rejects it (`Got unexpected extra argument (.)`, exit 2).
The smoke was run without it, as in CLAUDE.md.

## Real pipeline run: four zips, temp artifact root, deleted afterwards

Temp root: scratchpad `art_pipe` (outside the repo). Steps run in order: locate, convert, EDA, summary,
`prepare_training_data` with bracot, rocole, plantdoc and blackgram (seed 42, ratios 0.7/0.1/0.2).

Locate (all four extracted; checksums checked where pinned, sizes matched the cards):
```
[bracot] extracted   [rocole] extracted   [plantdoc] extracted   [blackgram] extracted
blackgram: sha_note 'verified against the card; size matches the card (73637452 bytes)'
```

Convert:
```
bracot    converted  images 300   boxes 1662  raw_objects 1662  dropped 0  truncated 152
rocole    converted  images 1560  boxes 1560  raw_objects 1560  dropped 0  truncated 321
plantdoc  converted  images 2593  boxes 8921  raw_objects 8921  dropped 0  ignore 1  truncated 1872
blackgram converted  images 587   boxes 4770  raw_objects 4771  dropped 1  truncated 2706
blackgram inputs: ['Dataset/Dataset/Annotations/VOC XML format']
```

EDA (counts from each `eda.json`):
```
bracot    done  images 300   annotated 300  empty 0   boxes 1662  missing 0  corrupt 0  size_mismatch 0
rocole    done  images 1560  annotated 1560 empty 0   boxes 1560  missing 0  corrupt 0  size_mismatch 1560
plantdoc  done  images 2593  annotated 2582 empty 11  boxes 8921  missing 2  corrupt 0  size_mismatch 5
blackgram done  images 587   annotated 587  empty 0   boxes 4770  missing 0  corrupt 0  size_mismatch 0
```
Scale warnings (2x rule, median short side at 640x480-equivalent):
```
WARNING: Scale mismatch (>2.0x) between 'rocole' (median 243.3 px) and 'blackgram' (median 90.5 px): ratio=2.69x.
WARNING: Scale mismatch (>2.0x) between 'rocole' (median 243.3 px) and 'plantdoc' (median 111.5 px): ratio=2.18x.
```
Black gram alone is within 2x of PlantDoc (111.5 / 90.5 = 1.23).

`prepare_training_data`:
```
copy_kinds {'copied': 3444, 'restamped': 1579, 'rotated': 5}
images 5028, boxes 16888
split_images {'train': 3519, 'val': 503, 'test': 1006}
leakage: none (assert_no_split_leakage passed)
missing: ['plantdoc/NCLB.jpg', 'plantdoc/powdery-mildew-on-squash-leaves.jpg']
ambiguous_frame: rocole 2 (both frames); plantdoc 8 (3 orientation 3, 5 declared size matches neither frame)
```
Arithmetic, replicated from the same skip order as the code (missing file first, then ambiguous frame), per dataset
(images / boxes used):
```
bracot 300 / 1662 + rocole 1558 / 1558 + plantdoc 2583 / 8898 + blackgram 587 / 4770 = 5028 / 16888
```
`copied` = bracot 300 + blackgram 587 + plantdoc 'none' 2557 = 3444. `restamped` = rocole 1558 + plantdoc 21 = 1579.
`rotated` = plantdoc 5 (displayed frame).

The temp root (about 19 GB) and the scratch copies were deleted. The pytest `tmp_path` extractions of the real-data
runs of this session were deleted too.

**Log noise:** the run printed 2,398 libjpeg lines `Invalid SOS parameters for sequential JPEG`. They come from six
RoCoLe photos, about 95 lines each: C6P36E2, C7P25E1, C8P13H2, C8P5E2, C9P9E2, C9P9H2 (attributed by merging stdout
and stderr while reading the raw archives). The photos still decode, and the EDA reports them as readable. One
decoded preview (C6P36E2) looks normal. The other five were not inspected.

## Deviations from the brief and from design

1. **Smoke command**: no trailing `.` (the CLI rejects it). See Checks.
2. **`bind_by_stem` is a per-dataset layout rule.** The VOC default is unchanged, so PlantDoc keeps its current
   binding (see Open issue A).
3. **COCO converter changes apply to every COCO-format input**, not only SoyCotton: image names are resolved under the
   images folder (a direct name still resolves as before), and RLE masks become polygons (polygon input is unchanged).
   leaf_local and the synthetic COCO fixtures are unaffected in the tests.
4. **Card model** (`leafbot/data/download.py`, allowed): new `DatasetFileSpec.md5` and `DatasetCard.expected_zip_bytes`.
5. **Extraction goes through `<raw>.partial`** before the rename. This changes where bytes land during extraction.
6. **Tests import pycocotools** (already in the `[train]` extra and used by `leafbot/eval`). The decoder itself
   needs only numpy.
7. **Notebook print**: the locate cells call `print_locate_result(...)` instead of printing the dict. The dict is still returned.
8. **CLAUDE.md "Current phase" line** not updated: CLAUDE.md is outside the allowed edit list. Please update it at the handoff.

## Open issues and decisions for the boss

### A. PlantDoc has the same stale-`<filename>` defect (decision needed)

The black gram defect also exists in PlantDoc, once with a visible effect. The XML `Early-blight-example.ashx%3Fmw=250.xml`
names `Early-blight.jpg`, which is also the name of `Early-blight.xml`. So `TRAIN/Early-blight.jpg` appears twice in the
canonical COCO (two annotation sets), and the example image's own boxes are attached to the wrong image.
- The training copy and the YOLO label file are written under the same flat name `plantdoc__Early-blight.jpg`, so one
  of the two label sets is overwritten.
- Scan of all 99 PlantDoc XML whose `<filename>` stem differs from their own: most are URL-encoded `?` names (for
  example `1421_0.jpeg%3Fitok=...`), which already resolve through the name map. Only this pair shares a reference.
- **Dry run** (not applied, scratch only): with `bind_by_stem=True` for PlantDoc, the conversion gives the same
  counts (2,593 images, 8,921 boxes) and no duplicate file name.
- **Proposed**: set `bind_by_stem=True` in the PlantDoc layout. This changes the canonical image attributes and
  the training copy of that one image, so it needs approval. Not applied.

### B. Six RoCoLe photos decode with a libjpeg warning (verify)

C6P36E2, C7P25E1, C8P13H2, C8P5E2, C9P9E2, C9P9H2 print `Invalid SOS parameters for sequential JPEG` on every decode.
The EDA reports them as readable. One preview looks normal. A visual check of all six is recommended before training.

### C. SoyCotton is unverified

No real conversion was run. The layout, the RLE form and the file names are the published ones. The first real
conversion must be read against `datasets/soycotton.yaml` notes. Its published counts are not measured yet.

### D. Black gram details to confirm

- LA, LB and LC meaning is not in the archive. The original class is kept; the single class is `leaf`.
- 2,706 of 4,770 boxes are `truncated` under the existing border rule (any edge within 2 px). That is a property of
  the photos (many leaves touch the frame), not a change of rule. Confirm it is wanted for the EDA.
- The zero-height box (BG0559) is dropped by the existing zero-area rule (reported).

## Unverified

- Linux, WSL and Colab were not run. Windows name handling is unchanged from realdata.
- SoyCotton: no real zip (see C).
- The Drive-copy cell and `!cp` advice were tested as functions (synthetic); not run on Colab.

## Cleanup

- Temp artifact roots (scratchpad `art_pipe`, `art_bg`) deleted.
- This session's pytest real-data extractions (`pytest-272`, `pytest-274`) deleted. The pytest `pytest-current` link was left alone.
- `colab_datasets\` unchanged (read only). Only the `blackgram.zip`, `bracot.zip`, `plantdoc.zip`, `rocole.zip` files and the README/SHA256SUMS are there; no `soycotton.zip`.
