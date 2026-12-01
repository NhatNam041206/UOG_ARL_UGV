# Review 01: P3 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of the P3 worktree (base `5e78bbc`). AGY's account is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 1 major, 2 minor.

The implementation is sound. The problems are in the documentation and in how the reported numbers can be reproduced.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check --no-cache .`, `ruff format --check .` | clean (101 files) |
| V2 | `python -m pytest -q tests` (PYTHONPATH = worktree, `leafbot.__file__` checked) | 61 passed |
| V3 | `python -m leafbot.cli smoke --level cpu` | 8 of 8 passed |
| V4 | hand-computed AP: 2 GT boxes, 3 detections (TP 0.9, FP 0.8, TP 0.7), 101-point interpolation = 0.8350 | `evaluate_coco_dicts` returns 0.834983 |
| V5 | same set plus an `ignore` box over the unmatched detection | AP@0.5 = 1.0, fp = 0 (ignore respected) |
| V6 | the four commands of `docs/EVALUATION.md` in a clean temp dir | detect (otsu) works, bench works, compare works; the watershed command fails (RV01-001) |
| V7 | `--split test` | refused with the P9 message |
| V8 | read of `run.json` | records git SHA with a `-dirty` suffix, config hash, hardware, library versions |

## 3. Issues

### RV01-001 (MAJOR): a command in `docs/EVALUATION.md` does not work
- The second `eval detect` example passes `--manifest runs/eval_synth/manifest.csv`. The synthetic generator writes no manifest, so the command ends with `Eval detect error: Manifest file not found`. The plan requires every guide command to be executed (section 4 of the implementation plan, and P3.7).
- Fix: make the example runnable end to end. Either show a short, executed way to create a manifest for the synthetic set (a documented one-liner or a helper inside `leafbot/eval/`; do not edit `synth.py`), or show the slice example with a manifest that the document creates. The slice table must appear in `metrics.json` in that run. Run every command of the document in a clean temp directory and paste the output.
- Claude verifies: runs all document commands in a clean directory.

### RV01-002 (MINOR): the reported results table cannot be reproduced from the report
- The table in the report comes from a dataset called `synth_p3_v1` (10 val images, 10 negatives) that no command in the report or the document creates. The documented command (seed 42) gives a different value for the same detector (`exg_otsu` mAP@0.5 0.7761, against 0.8704 in the report). Both are synthetic, but a figure must trace to a command.
- Fix: add to the report the exact commands (including the dataset generation call with its arguments and seed) that produced the four run folders, or regenerate the four runs with the documented commands and replace the table. Run folders stay git-ignored.
- Claude verifies: reruns the commands and compares the metrics.

### RV01-003 (MINOR): the leaderboard shows PASS and MISS on rows that are not acceptance results
- `leaderboard.md` marks `mAP@0.5 >= 0.85` as PASS or MISS for `val` and synthetic rows, which reads like an acceptance result. The target applies to the locked local test split only.
- Fix: print the targets row-wise only for informational use: add a line under the targets text saying that targets are judged on the final test split and that `val` and synthetic rows are for comparison only, and mark rows whose dataset version starts with `synth` as `synthetic`. Add a test for the note.
- Claude verifies: reads the generated markdown.

## 4. What the fix round must not do
Fix only RV01-001 to RV01-003. No new features, no commit, push, tag or merge, no edits to files owned by the other phase. Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-P3 type=DONE round=fix-01`.

## 5. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.
