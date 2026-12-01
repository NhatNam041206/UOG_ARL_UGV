# Review 02: P3 (2026-12-01)

Reviewer: Claude. Subject: `fix-01.md` and the P3 worktree (base `5e78bbc`). AGY's account is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 1 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest -q tests` | clean; 62 passed |
| V2 | lines 51, 57, 63 and 79 of `docs/EVALUATION.md` run in a clean temp directory | all succeed; exg_otsu mAP@0.5 0.7761 and watershed 0.9629, equal to the report; `metrics.json` has the `lighting`, `occlusion`, `background`, `session_id` slices (RV01-001 fixed) |
| V3 | report: dataset generation command and the four run commands are written out, numbers match the rerun (RV01-002 fixed) | yes |
| V4 | generated `leaderboard.md` | note under the targets line; synthetic rows labelled `synthetic`, not PASS/MISS (RV01-003 fixed) |
| V5 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core/`, `synth.py` | empty (scope kept) |

## 3. Notes (not issues)

- All figures are synthetic and CPU-only (no GPU); no real-data result exists.
- The operating-point precision/recall treats an ignore region by IoU, while pycocotools treats it as a crowd region; the two can differ slightly on edge cases. Nothing to fix now.

## 4. Decision

P3 APPROVED. Commit on branch `phase/P3`; merging to `main` waits for the boss.
