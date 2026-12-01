# Review 01: P5 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of the P5 worktree (branch `phase/P5`, base `17e6002`). AGY's account is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 0 major, 1 minor.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest -q tests`, `python -m leafbot.cli smoke --level cpu` (PYTHONPATH = worktree) | clean (132 files); 120 passed; smoke 8 of 8 |
| V2 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | only 11 import lines added to `register_builtin_plugins` (allowed) |
| V3 | `compute_tile_spans` for 640 and 480 px, 2 tiles, 20% overlap | (0,356),(284,640) and (0,267),(213,480): equals the hand calculation tile = size / (n - (n-1) * overlap) |
| V4 | `unflip_box_horizontal((100,20,200,80), 640)` | (440,20,540,80): equals 640 - x |
| V5 | timing of `none`, `clahe_lab`, `grayworld`, `exg_mask`, `msrcr` (transform only, 640x480 random frame) | same order of magnitude as the report (clahe 4.7 ms, grayworld 2.4 ms, exg_mask 8.2 ms, msrcr about 125 ms against 105 ms reported; other agents were running at the same time) |
| V6 | registry names | `full`, `static`, `tiling`, `vegetation` registered; every plugin has a strict config model |

## 3. Issues

### RV01-001 (MINOR): the latency table has no command behind it
- The latency figures in the report and in `docs/PLUGINS_PREPROCESS_ROI.md` section 1.2 were produced by an ad-hoc script that is not in the repository, so nobody can rerun it (rule 4 of the implementation plan: every figure traces to a command).
- Fix: add a small script `scripts/bench_preprocess.py` (new file; options for iteration count and plugin list, seed fixed, synthetic 640x480 frame from `leafbot.testing.synth`), rerun it, and replace the table in the report and in the doc with its output. Write the exact command and the date under the table, and say the figures are from a shared laptop CPU with no other tuning. Add a test that the script runs for two cheap plugins with 3 iterations.
- Claude verifies: runs the script and compares order of magnitude.

## 4. What the fix round must not do
Fix only RV01-001. No new features, no commit, push, tag or merge. Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-P5 type=DONE round=fix-01`.

## 5. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.

## 6. Notes for the boss (not issues)
- MSRCR measures about 105 ms (fast variant) on CPU, over the whole 100 ms frame budget, and the exact variant about 670 ms; `bilateral` about 33 ms; `nlmeans` about 1.8 s. Only P1, P2, P3, P6 and the combined P7 fit a 10 ms preprocess budget on CPU. Whether MSRCR stays in the S3 sweep as an offline reference is a boss decision.
- The sweeps S3 to S5 only exist as YAML files. They need the Colab queue and real data.
