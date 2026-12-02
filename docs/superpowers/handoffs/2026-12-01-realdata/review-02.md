# Review 02: realdata (2026-12-01)

Reviewer: Claude. Subject: `fix-01.md` and the worktree (base `6a507f8`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 1 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests -rs`, `python -m leafbot.cli smoke --level cpu` | clean (201 files); 385 passed, 1 deselected (the real-data test), no skipped test; smoke 27 of 27 |
| V2 | search for skip markers in `tests/` and `conftest.py` | none |
| V3 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core`; `sha256sum -c` of `colab_datasets/SHA256SUMS` | empty; all three zips OK (the data folder was not touched) |
| V4 | **my own real-data run on RoCoLe**: locate, convert, `prepare_training_data` through the notebook glue, then 40 random training copies read back with `cv2.imread` (default flags, as the trainer reads) | 1,560 images and 1,560 boxes converted; frames `stored` 1,558, `ambiguous` 2; 1,558 images prepared (1,090 train, 156 val, 312 test); 40 of 40 copies read at the canonical size with every polygon point inside the image (examples: 2048x1152, 4128x2322, 1280x720) |
| V5 | the implementer's real runs (pasted in `fix-01.md`) | BRACOT 300 / 1,662 (orientation none); PlantDoc 2,593 / 8,921 (21 stored, 5 displayed, 8 ambiguous, 2 missing images); three-dataset training set 4,441 images, 12,118 boxes, split 3,108 / 444 / 889, no leakage; arithmetic of the counts checked by the implementer and consistent |

## 3. Notes (not issues)

- 10 images are excluded as undecidable and listed: 2 RoCoLe, 8 PlantDoc (3 with EXIF orientation 3, 5 with a declared size that matches neither frame). A per-image decision is the boss's, if wanted.
- Training copies of images with a rotation tag are re-encoded once at JPEG quality 95 (stated in `docs/DATA.md`).
- Ultralytics' own loader was not run on the copies; OpenCV's default read is the same read the trainer uses.
- Real Colab, Linux and WSL were not run: the Windows name handling is tested on Windows only; Linux behaviour is the unchanged `extractall`.
- RoCoLe has one box per image and no side label in the archive; the T2 side task cannot be built from it.

## 4. Decision

APPROVED. Commit on `phase/realdata`, merge into `main`, rebuild the Colab bundle.
