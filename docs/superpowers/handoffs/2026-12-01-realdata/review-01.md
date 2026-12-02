# Review 01: realdata (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the worktree (base `6a507f8`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 1 major, 2 minor.

The converters now work on the real archives and the counts are credible (BRACOT 300 images and 1,662 boxes, equal to the published numbers). The remaining problem is image orientation, which would silently corrupt training on RoCoLe.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check` | clean (199 files) |
| V2 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty; `colab_datasets/` unchanged |
| V3 | my own look inside `rocole.zip`: the first 12 photos | every photo is stored as 2048x1152 with EXIF orientation 6; the first polygon runs to x = 1764, which is larger than the 1152 pixel width of the displayed frame: the labels are in the stored frame (confirms the implementer's finding) |
| V4 | the implementer's real-data run (pasted in the report) | bracot 300 / 1,662; rocole 1,560 / 1,560; plantdoc 2,593 / 8,921; three-dataset split 3,115 / 445 / 891 with no leakage; the single real-data test passed |

## 3. Issues

### RV01-001 (MAJOR): EXIF orientation puts RoCoLe (and some PlantDoc) labels in a different frame than the image the trainer sees
- Ultralytics and OpenCV apply the EXIF orientation when they read a JPEG; the RoCoLe polygons are in the stored frame. Trained as is, every one of the 1,560 RoCoLe images (and an unknown number of PlantDoc images) has labels that do not fit the image. The EDA also reports 1,558 false "outside image" boxes and 1,560 size mismatches, and its sample grids are drawn on rotated images.
- **Decision (Claude): option (a).** Labels stay as they are; the training copy gets the stored frame. Implement:
  1. One helper (in `leafbot/data/names.py` or a new `leafbot/data/orientation.py`) that reads the stored size and the EXIF orientation of an image **without applying it**, and a per-image rule: if the annotation's declared size (width, height) equals the stored size, the labels are in the stored frame; if it equals the stored size with width and height swapped and the orientation is one of 5 to 8, the labels are in the displayed frame; otherwise the image is ambiguous. Ambiguous images are excluded from training and listed (name and reason) in `conversion_report.json`; never guessed.
  2. Datasets without a declared size per image (RoCoLe: check what the Labelbox file declares; if nothing, use the evidence from the real data that all polygons lie inside the stored frame and none inside the swapped one, and state that rule in the report) are decided by whether every label point fits inside the stored frame and not the displayed frame.
  3. In the training copy (YOLO/COCO exports, `prepare_training_data`): for images whose labels are in the stored frame and whose orientation is not 1, write the copy with the pixels as stored and the orientation tag removed (re-encode at JPEG quality 95 once, and say so in the docs); for images whose labels are in the displayed frame, apply the orientation to the pixels (exif_transpose) and write that. Boxes and polygons are never changed. Add the decision per image count (stored, displayed, ambiguous) to `conversion_report.json`.
  4. EDA: read sizes and draw sample grids in the same frame the labels use, so `size_mismatch` and `outside image` mean what they say (RoCoLe must drop from 1,558 outside boxes to the true number, expected near 0).
  5. Tests: synthetic JPEGs with orientation 6 and 8 (write them with PIL and an EXIF block) for each case, asserting that a label drawn on the stored frame ends up on the same object in the training copy as read back with OpenCV (apply the same read the trainer uses), plus the ambiguous case. No test is skipped.
- Claude verifies: re-runs the real-data test (`LEAFBOT_REAL_DATA_ZIPS=D:/GW_UNIVERSITY/ARL/UGV/colab_datasets`), extracts ten RoCoLe training copies, reads them with OpenCV and checks the polygon points fall inside the image; reads the EDA numbers.

### RV01-002 (MINOR): a test is skipped on this platform
- `tests/unit/test_real_layouts.py:348` skips on Windows ("POSIX allows `?` in file names"). The project rule is no skipped tests. Fix: make the check platform-independent (exercise the name-resolution code with an in-memory name list and a forced platform flag, as the Windows tests already do), or run the real POSIX behaviour inside WSL (Ubuntu-22.04 is installed; use a venv there, not the system Python) and paste that run. The default run must show 0 skipped.

### RV01-003 (MINOR): dataset card counts
- `rocole.yaml` says 2,329 annotations; the archive has 1,560 (one leaf polygon per image) in every format. `plantdoc.yaml` follows the plan (2,569 images, 8,851 boxes) while the archive holds 2,593 and 8,921. Set `expected_images` and `expected_annotations` to the measured archive values, keep the published figure in the card notes with its source, and set `count_status` accordingly (a measured count is `verified`). BRACOT stays as is.

## 4. What the fix round must not do
Fix only RV01-001 to RV01-003. Never modify or delete anything in `D:\GW_UNIVERSITY\ARL\UGV\colab_datasets`; extract only into temp folders and delete them afterwards. No new features, no commit, push, tag or merge. Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-realdata type=DONE round=fix-01`.

## 5. Notes (not issues)
- RoCoLe has one box per image and no side labels in the archive. The file-name letters E and H might mean the two leaf sides (the paper says both surfaces are photographed); this stays unverified and is not encoded.
- Near-duplicate groups are reported, not acted on.

## 6. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.
