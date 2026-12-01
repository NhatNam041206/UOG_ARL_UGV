# Review 01: P6 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P6 worktree (branch `phase/P6`, base `ae3e3ed`). The implementer was Claude CLI with Haiku, which took over from AGY after its quota ran out. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (153 files); 216 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 14 of 14 passed, including `p6_video_tracking`, `p6_calibration_reject`, `p6_crops` |
| V3 | my own ECE example: 6 detections with scores 0.95, 0.85, 0.65, 0.55, 0.35, 0.15 and labels 1,1,0,1,0,0, 15 bins | code 0.30, hand 0.30 |
| V4 | my own AURC example: scores 0.9, 0.8, 0.7, 0.6, outcomes correct, correct, wrong, correct | selective risks 0, 0, 0.3333, 0.25; AURC 0.145833 (hand: 0.14583); optimal AURC 0.0625 (hand: 0.0625) |
| V5 | diff of `CLAUDE.md`, `pyproject.toml` | empty |
| V6 | the report's test list: split `test` refused for every fit entry point, ID switches and EMA oracles | present and passing |

## 3. Notes (not issues)

- The ECE before and after calibration is measured on the same validation detections the calibrator was fitted on (stated in the report). It is a wiring check, not evidence of calibration quality.
- `leafbot eval video` (plan section 4.2) is not in the CLI yet; the function exists (`evaluate_video_stability`). It is added when the branches are merged.
- When merged with P8, the smoke test has both agents' appended steps; the step-count pins must be set to the combined number. Done at merge.

## 4. Decision

P6 APPROVED. Commit on `phase/P6` and merge into `main`.
