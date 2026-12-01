# Review 01: P9b (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P9b worktree (base `e855cd8`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 0 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (183 files); 303 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 24 of 24 passed |
| V3 | diff of `CLAUDE.md`, `leafbot/core` | empty; `pyproject.toml` changed only in the dev extra (`ruff==0.15.5`), as allowed |
| V4 | read of `kill_process_tree` | children are collected first, killed, then the parent; waits for every process; raises if a child survives |
| V5 | read of `constraints.txt` header and the install command in README and REPRODUCE | the pins come from the environment that produced the reviewed results; the plain install command is documented as resolving newer versions |

The implementer's own two-stage clean-clone proof is in the report. After the commit Claude repeats it from a real clone of `main` (section 3).

## 3. Notes

- The implementer also fixed a P9 test that assumed a dirty tree (`git.dirty is True`) and one stale sentence in `docs/FIELD_RUN_CHECKLIST.md`: both disclosed and accepted.
- The constraints file was generated on Windows with Python 3.11; Linux and macOS installs are not verified.

## 4. Decision

P9b APPROVED. Commit on `phase/P9b` and merge into `main`.
