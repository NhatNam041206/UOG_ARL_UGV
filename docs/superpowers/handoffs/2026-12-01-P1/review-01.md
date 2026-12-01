# Review 01: P1 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree. AGY's account is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0 (two notes below).

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check --no-cache .`, `ruff format --check .` | clean (96 files) |
| V2 | `pytest -q tests` | 42 passed |
| V3 | `leafbot smoke --level cpu` | exit 0, 6 of 6 checks passed |
| V4 | `leafbot run --dry-run --set` with typos under `detector`, `source`, `roi`, `tracker`, `sinks.0`, `preprocess`, an unknown detector type, a sink index out of range | every one exits 2 (the review-02 carry-forward from P0 is closed) |
| V5 | JSONL from `leafbot run --source video:<synthetic clip> --detector dummy` | `schema: 1`, `frame_id`, `ts`, `session`, `status`, `leaves[]` with `id/box/conf/status/reason`, `latency_ms`, `backend`: matches design plan 2.3; `overlay.mp4` written |
| V6 | grep of `pipeline.py` and `cli.py` for branching on plugin names | none; stages are created through the registries |
| V7 | search for image/video/weight files in the repo and `git ls-files` | none |
| V8 | read of the realtime loop | capture thread, size-1 queue, stale frames dropped and counted; a capture error is re-raised in the consumer; the remaining `pass` statements are an empty-queue race and a `destroyWindow` error |

## 3. Notes (not issues)

1. **Recorder fidelity:** frames are stored as JPEG as the plan says, so replayed pixels differ slightly (tested with mean error below 2 levels); ids and timestamps are exact. AGY reported this as a deviation. Accepted.
2. **Realtime mode with a file source** reads the whole file as fast as it can and processes about 2 of 50 frames. That matches P1.4, but the P8 Live page with a `video:` source needs the source paced at the file's FPS. It is now a requirement of P8.
3. The live camera cannot be tested here; it is covered by unit tests with a mocked capture and stays on the boss's list for a manual check.

## 4. Decision

P1 APPROVED. Next: P2 (data tooling) and P3 (classical baseline and evaluation harness) in parallel, in separate worktrees, after the baseline commit.
