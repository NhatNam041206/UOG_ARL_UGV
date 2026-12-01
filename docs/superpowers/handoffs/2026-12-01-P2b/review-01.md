# Review 01: P2b-scale (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P2b worktree (branch `phase/P2b`, base `17e6002`). AGY's account is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests`, `python -m leafbot.cli smoke --level cpu` | clean (130 files); 88 passed; smoke 8 of 8 |
| V2 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core`, `leafbot/testing` | empty |
| V3 | `derive_area_ranges_from_coco` on 6 boxes of areas 1000 to 6000 px2 | thresholds 2666.67 and 4333.33: equal to numpy percentiles 33.3 and 66.7 by hand |
| V4 | the same boxes doubled in a 1280x960 image | identical thresholds (frame-scale invariance) |
| V5 | report: the documented `EVALUATION.md` commands are unchanged (exg_otsu 0.7761, watershed 0.9629), `area_ranges_source` is recorded as `coco_default` or `derived` | consistent with the earlier P3 numbers |
| V6 | scale plan | factor = N / median leaf short side, clamped to [0.25, 2.0], recorded in `scale_factors.json`; off by default |

## 3. Notes (not issues)

- The export factor is one value per dataset file. Images of very different resolutions inside one dataset keep their relative differences. That is acceptable until real per-dataset statistics exist; the stats command now shows how large the spread is.
- No real dataset was measured. The target `N` is a boss/data decision once the first local labeled frames exist.

## 4. Decision

P2b APPROVED. Commit on `phase/P2b` and merge into `main`.
