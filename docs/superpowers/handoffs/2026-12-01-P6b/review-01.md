# Review 01: P6b (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P6b worktree (base `c9cdf0f`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (165 files); 239 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 17 of 17 passed |
| V3 | read of the diff in `leafbot/core/pipeline.py` | only the public `stop_event` property and the stop handling in `iter_results` changed |
| V4 | my own timing: 20 frames of the synthetic 10 fps clip, `dummy` detector | paced realtime: 20 processed, 0 dropped, 1.97 s (last frame due at 1.9 s); paced sync: 20 frames, 1.94 s; unpaced realtime: 2 processed, 18 dropped, 0.04 s |
| V5 | `stop()` before a run | the run yields 0 frames |
| V6 | `leafbot eval video --help` | action `video` and `--source-type` present |
| V7 | diff of `CLAUDE.md`, `pyproject.toml` | empty |

## 3. Notes (not issues)

- A `stop()` between two runs ends the next run (stated in the report and the docstring).
- The wall-clock timing tests use wide bands; on a very loaded machine they could be flaky.
- The web wrapper keeps its own pacing (loop and speed options); merging the two later is optional.

## 4. Decision

P6b APPROVED. Commit on `phase/P6b` and merge into `main`.
