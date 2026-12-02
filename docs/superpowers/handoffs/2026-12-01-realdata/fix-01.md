# Fix round 1: realdata (RV01-001, RV01-002, RV01-003)

Worktree `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-realdata`, branch `phase/realdata`. Only RV01-001 to RV01-003 were fixed. Nothing committed, pushed, tagged or merged. `colab_datasets\` was only read.

Decision applied: review option (a). Labels are never changed. The training copy is written in the frame the labels use.

## RV01-001: EXIF orientation (MAJOR), done

Changes:
- `leafbot/data/orientation.py` (new): per-image label-frame decision (`stored`, `displayed`, `none`, `ambiguous`, `missing`), the frame-aware reader used by EDA and training, and the training-copy writer.
  - Declared size (VOC XML `<size>`): equal to the stored size means `stored`; equal to the swapped size with orientation 5 to 8 means `displayed`; otherwise `ambiguous`.
  - No declared size: every label point fits one frame and not the other means that frame; otherwise `ambiguous`.
  - Orientation 0/1: `none` (no frame question).
  - Orientation 2, 3, 4 (size kept): `ambiguous`.
- `leafbot/data/convert/voc.py`: records whether the image size came from the XML (`size_source`).
- `leafbot/data/colab.py`:
  - `convert_to_canonical` decides each image's frame, sets `width`/`height` to the label frame, and writes `label_frames` counts and `ambiguous_frame_images` to `conversion_report.json`.
  - `prepare_training_data` excludes ambiguous images, writes each training copy with `write_training_copy` (stored: pixels as stored, tag removed; displayed: rotation applied to pixels; both re-encoded once at JPEG quality 95; none: byte copy), and reports `copy_kinds` and `ambiguous_frame`.
- `leafbot/data/eda.py`: reads images and draws sample grids in the label frame, so `size_mismatch` and `outside image` use the frame the labels use.
- `tests/unit/test_orientation.py` (new, 11 tests, none skipped): synthetic JPEGs with EXIF orientation 6 and 8 written with Pillow. Labels drawn in the stored frame and in the displayed frame; read back with `cv2.imread` default flags (the trainer's read); the ambiguous case; the declared-size cases; orientation 3; orientation 1 byte copy; the EDA check.

Bug found while re-running the real data and fixed in this round: the first version marked all 26 BRACOT images ambiguous. They are orientation 1, and a polygon point one pixel outside the frame was treated as a frame question. Orientation 1 has no frame question, so that check was removed.

Test output:
```
tests/unit/test_orientation.py ...........  (11 passed)
```

### Real run (fresh scratchpad root, foreground, one dataset at a time)

Each dataset was located, converted, and EDA'd, then its extraction was deleted before the next. Training prep then used all three extractions together, in one foreground command, and fit in memory.

```
== BRACOT
LOCATE extracted
CONVERT converted images 300 boxes 1662 dropped 0
FRAMES {'stored': 0, 'displayed': 0, 'none': 300, 'ambiguous': 0, 'missing': 0}
EDA done outside 0 size_mismatch 0 missing 0 corrupt 0

== RoCoLe
LOCATE extracted
CONVERT converted images 1560 boxes 1560 dropped 0
FRAMES {'stored': 1558, 'displayed': 0, 'none': 0, 'ambiguous': 2, 'missing': 0}
AMBIG {'file_name': 'RoCoLe A robusta coffee leaf images dataset/Photos/C2P23E1.jpg', 'reason': 'label points fit both frames'}
AMBIG {'file_name': 'RoCoLe A robusta coffee leaf images dataset/Photos/C4P27H1.jpg', 'reason': 'label points fit both frames'}
EDA done outside 0 size_mismatch 0 missing 0 corrupt 0 dup 0

== PlantDoc
LOCATE extracted
CONVERT converted images 2593 boxes 8921 dropped 0
FRAMES {'stored': 21, 'displayed': 5, 'none': 2557, 'ambiguous': 8, 'missing': 2}
AMBIG ...TRAIN/bb2581.jpg | orientation 3 keeps the size (mirror or 180 degrees); not decidable
AMBIG ...TRAIN/downy-mildew-on-soybeans-2csq9n7.jpg | orientation 3 keeps the size (mirror or 180 degrees); not decidable
AMBIG ...TRAIN/early-blight-1-la_potatoleaf.jpg | declared (590, 443) differs from stored (600, 894)
AMBIG ...TRAIN/Early-blight.jpg | declared (640, 480) differs from stored (598, 332)
AMBIG ...TRAIN/Fig%202b.%20GLS%20backlit%20copy.jpg | declared (3264, 2448) differs from stored (852, 639)
AMBIG ...TRAIN/Figure%201.jpg | declared (400, 227) differs from stored (1080, 614)
AMBIG ...TRAIN/IMG_5251.jpg | orientation 3 keeps the size (mirror or 180 degrees); not decidable
AMBIG ...TRAIN/markjones-corn-001.jpg | declared (3264, 2448) differs from stored (500, 375)
EDA done outside 4 size_mismatch 5 missing 2 corrupt 0 dup 1 no_ann 11
```

Before and after for RoCoLe (EDA outside-image boxes): 1,558 before this fix (checked against the displayed frame), 0 now.

Training preparation, three datasets together (foreground, one command):
```
datasets ['bracot', 'rocole', 'plantdoc']
images 4441
boxes 12118
split_images {'train': 3108, 'val': 444, 'test': 889}
leakage none (assert_no_split_leakage passed)
copy_kinds {'copied': 2857, 'restamped': 1579, 'rotated': 5}
missing (2, ['plantdoc/NCLB.jpg', 'plantdoc/powdery-mildew-on-squash-leaves.jpg'])
ambiguous_frame 10
```
Checks on these numbers (arithmetic from the outputs above):
- Images: 300 + 1,558 + 2,583 = 4,441. That is BRACOT; RoCoLe minus 2 ambiguous; PlantDoc minus 2 missing and 8 ambiguous (2,593 - 10 = 2,583).
- Copy kinds: 2,857 copied = 300 BRACOT + 2,557 PlantDoc orientation 1; 1,579 restamped = 1,558 RoCoLe stored + 21 PlantDoc stored; 5 rotated = PlantDoc displayed. Total 4,441.
- Boxes: 12,118 - 1,662 (BRACOT) - 1,558 (RoCoLe, one box per image) = 8,898 PlantDoc boxes in training, so 23 of 8,921 PlantDoc boxes are excluded (the 2 missing images and the 8 ambiguous ones).

Excluded, with reasons (all listed, none guessed):
```
rocole/...C2P23E1.jpg: label points fit both frames
rocole/...C4P27H1.jpg: label points fit both frames
plantdoc/...TRAIN/bb2581.jpg: orientation 3 keeps the size (mirror or 180 degrees); not decidable
plantdoc/...TRAIN/downy-mildew-on-soybeans-2csq9n7.jpg: orientation 3 keeps the size (mirror or 180 degrees); not decidable
plantdoc/...TRAIN/early-blight-1-la_potatoleaf.jpg: declared (590, 443) differs from stored (600, 894)
plantdoc/...TRAIN/Early-blight.jpg: declared (640, 480) differs from stored (598, 332)
plantdoc/...TRAIN/Fig%202b.%20GLS%20backlit%20copy.jpg: declared (3264, 2448) differs from stored (852, 639)
plantdoc/...TRAIN/Figure%201.jpg: declared (400, 227) differs from stored (1080, 614)
plantdoc/...TRAIN/IMG_5251.jpg: orientation 3 keeps the size (mirror or 180 degrees); not decidable
plantdoc/...TRAIN/markjones-corn-001.jpg: declared (3264, 2448) differs from stored (500, 375)
```

### Ten RoCoLe training copies read back with OpenCV (the trainer's default read)

Each copy is read with `cv2.imread` default flags. The check is that the size matches the canonical size, that no EXIF rotation tag is left, and that every polygon point lies inside the image (1 px tolerance).

```
rocole copies available: 1558 | checking 10
rocole__C10P10E1.jpg  read 2048x1152 canonical 2048x1152 exif_tag_left=None points=33 x=[88,1822] y=[2,804] inside=True
rocole__C11P12H2.jpg  read 2048x1152 canonical 2048x1152 exif_tag_left=None points=25 x=[114,1666] y=[119,871] inside=True
rocole__C12P20H1.jpg  read 2048x1152 canonical 2048x1152 exif_tag_left=None points=39 x=[0,2018] y=[278,990] inside=True
rocole__C1P29E2.jpg   read 2048x1152 canonical 2048x1152 exif_tag_left=None points=26 x=[255,1799] y=[340,811] inside=True
rocole__C2P38E2.jpg   read 4128x2322 canonical 4128x2322 exif_tag_left=None points=13 x=[1256,2722] y=[133,2058] inside=True
rocole__C3P8E1.jpg    read 4128x2322 canonical 4128x2322 exif_tag_left=None points=41 x=[364,3387] y=[292,1681] inside=True
rocole__C5P16E1.jpg   read 2048x1152 canonical 2048x1152 exif_tag_left=None points=16 x=[99,1766] y=[223,752] inside=True
rocole__C6P22H2.jpg   read 1280x720 canonical 1280x720 exif_tag_left=None points=18 x=[294,1122] y=[189,571] inside=True
rocole__C7P30H1.jpg   read 1280x720 canonical 1280x720 exif_tag_left=None points=23 x=[120,1227] y=[141,587] inside=True
rocole__C8P37E2.jpg   read 1280x720 canonical 1280x720 exif_tag_left=None points=37 x=[0,1276] y=[187,514] inside=True
ALL TEN OK: True
```

## RV01-002: skipped test, done

- `tests/unit/test_real_layouts.py`: the skipped POSIX `?` test is replaced by `test_question_mark_name_round_trips_through_the_name_map`. It runs on every platform, with no OS-specific file creation: it checks the identity plan off Windows, the Windows-safe disk name (`%3F`), and resolution through the name map. A second test covers a safe reference name. There are no `skip` markers left under `tests/` or in `conftest.py`.
- The test that exercised the Windows path used to force a flag; the new test does the same without a platform skip.

Default run (no environment variable, pyproject `addopts` unchanged):
```
python -m pytest -p no:cacheprovider tests -W ignore -rs
........................................................................ [ 37%]
........................................................................ [ 56%]
........................................................................ [ 74%]
........................................................................ [ 93%]
.........................                                                [100%]
385 passed, 1 deselected in 267.98s (0:04:27)
```
No `SKIPPED` line. The deselected test is the real-data test, which needs the variable.

## RV01-003: dataset card counts, done

- `datasets/rocole.yaml`: `expected_images: 1560`, `expected_annotations: 1560`, `count_status: verified`. The published 2,329 is kept in the notes with its source (the original card entry), marked as not reproduced by any file in the archive.
- `datasets/plantdoc.yaml`: `expected_images: 2593`, `expected_annotations: 8921`, `count_status: verified`. The published 2,569 images and 8,851 boxes (source: the project plan) are kept in the notes. The notes now also give the frame decision: 8 images ambiguous and excluded, and 5 size mismatches as the EDA reports them in the label frame.
- `datasets/bracot.yaml`: unchanged.

Loaded with the card loader:
```
rocole 1560 1560 verified
bracot 300 None report
plantdoc 2593 8921 verified
```

## DATA.md check against the finished run

The "Image orientation (EXIF): the frame the labels use" section was rewritten for the applied rule. Each number in it was checked against this run:
- RoCoLe: orientation 6 (1,501) and 8 (59); 1,558 stored; 2 ambiguous excluded. Matches the run.
- BRACOT: 300 orientation 1. Matches.
- PlantDoc: 2,591 readable; 2,557 none; 21 stored; 5 displayed; 8 ambiguous (3 orientation 3, 5 declared-size mismatches); 2 missing. Matches.
- The "Counts from the real archives" table: RoCoLe 1,560 / 1,560, PlantDoc 2,593 / 8,921, BRACOT 300 / 1,662. Matches the conversion output.

The stale PlantDoc card sentence "24 size mismatches" is corrected to the EDA's 5 in the label frame.

## Final checks (foreground)

```
== ruff check
All checks passed!
exit=0
== ruff format --check
201 files already formatted
exit=0
== notebook regenerate
notebooks\leafbot_colab_train_eda.ipynb
notebook diff lines: 0
== smoke cpu
[PASS] colab_demo_eda: datasets=3, eda_done=3
[PASS] colab_demo_eda_summary: summary=EDA_SUMMARY.md, warnings=2
[PASS] colab_demo_training_data: images=36, boxes=117, splits={'train': 21, 'val': 3, 'test': 12}
Smoke test (cpu) passed: 27/27 checks.
smoke exit=0
```

Real-data integration test (variable set, foreground):
```
LEAFBOT_REAL_DATA_ZIPS="D:/GW_UNIVERSITY/ARL/UGV/colab_datasets" pytest tests/e2e/test_real_data_zips.py -v
tests/e2e/test_real_data_zips.py::test_real_archives_convert_with_expected_counts PASSED [100%]
1 passed in 141.89s (0:02:21)
```
This test asserts the converted counts, which are unchanged by the frame rule (ambiguous images are excluded only at training prep). It does not assert frame counts; the frame counts are pasted above.

## Deviations and open items

1. The earlier pipeline run was killed by the system for low memory, and I did not restart it without your go-ahead. You approved the restart, so this round ran it in the foreground, one dataset at a time, as instructed. Training prep fit in one foreground command, so it was not split.
2. The EDA summary (`EDA_SUMMARY.md`) was not regenerated in this round. The per-dataset EDA numbers are pasted above from each dataset's `eda.json`.
3. The training copies of `displayed` and `stored` images are re-encoded once at JPEG quality 95. This is the only lossy step, and it is stated in DATA.md. Labels are not changed.
4. Ambiguous images are excluded, not resolved: 2 RoCoLe, 8 PlantDoc. A per-image decision for those is for you to make.
5. Not verified: Ultralytics' own loader was not run on the copies. The read-back used OpenCV's default read, which is the same read the trainer does. Real Colab was not run.
6. Scratchpad output (the fix round's extractions, canonical files, training copies and stderr files) is deleted below, together with the pytest temp folders from the real-data test.
