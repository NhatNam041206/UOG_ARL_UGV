# Review 01: P8 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P8 worktree (branch `phase/P8`, base `ae3e3ed`). The implementer was Claude CLI with Haiku, which took over from AGY after its quota ran out. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (154 files); 160 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 14 of 14 passed (web image, web video job, web live from a `video:` source included) |
| V3 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty |
| V4 | path traversal probes (`..`, `%2f`) against `/api/runs/*/asset/*`, `/api/web-assets/*`, `/static/*` | 403 or 404, no file outside the allowed folders was returned |
| V5 | upload of 21 MB image; a text file as image | 413 and 400 |
| V6 | `/api/models` with an empty registry | empty list (only registry models with status done and validation metrics are shown) |
| V7 | read of the JS that inserts API data into HTML | values go through `escapeHtml` |
| V8 | default bind host | `127.0.0.1`; LAN access needs `--host 0.0.0.0` |

## 3. Notes (not issues)

- Not checked in a browser (no screenshots, layout and console not seen by anyone yet); the checklist in the report is for a human check. The camera, real trained models and GPU switching are untested here.
- Requests to Claude in the report concern `leafbot/core/pipeline.py` (a public `stop_event`, optional pacing for file sources in realtime mode). They are not done: P6 is editing `pipeline.py` in parallel; handled after P6 is merged.
- The single-model-slot rule (HTTP 409 when another path holds the model) is a stricter reading of "one model resident"; accepted and documented.

## 4. Decision

P8 APPROVED. Commit on `phase/P8` and merge into `main`.
