# Review 01: P9 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the P9 worktree (branch `phase/P9`, base 984a1b2, before P7 was merged). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED** for the parts that can be built without real data. The real freeze, the real final test and the field run are BLOCKED (no local test set, no approval, no robot). Fix rounds used 0 of 3. Open issues 0; four follow-ups are carried into phase P9b (section 3).

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests` | clean (171 files); 261 passed |
| V2 | `python -m leafbot.cli smoke --level cpu` | 21 of 21 passed (4 freeze and final steps) |
| V3 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty |
| V4 | `leafbot freeze --dry-run-synthetic --allow-dirty`, then `leafbot freeze verify` | writes `freeze.yaml`, verifies, exit 0 |
| V5 | the same file with `accept_threshold` edited | `[MISMATCH]` on `freeze_hash`, `freeze_id` and `pipeline.config_hash` |
| V6 | `leafbot eval final` in real mode on a synthetic freeze | refused (exit 3): a synthetic freeze only runs with `--dry-run-synthetic` |
| V7 | search for code that creates `freeze.approved` or `final.lock` outside the gate | none; the approval is only read, the lock is created exclusively before the test split is opened |

## 3. Follow-ups (phase P9b)

1. **Windows process-tree kill** in the hard-kill-and-resume helper (`run_subprocess_kill_and_resume` in `leafbot/testing/smoke.py`): in a fresh venv the launcher is killed but the training child keeps the log open, and `test_subprocess_hard_kill_and_resume_on_cpu` fails with `WinError 32` (found by the implementer's clean-clone run). This is a defect in code approved in P4; fix it and prove it in a fresh venv.
2. **Dependency reproducibility:** pin ruff in the dev extra and add a constraints file from the environment that produced the reviewed results; `ruff format --check` fails in a fresh install because newer ruff formats Markdown code blocks.
3. **Documentation made stale by merge order:** README and `docs/TROUBLESHOOTING.md` say TensorRT and MQTT are stubs and P7 is in progress; after the P7 merge they are implemented (TensorRT blocked on this machine only). Update them, and link `docs/DEPLOY_EDGE.md`.
4. **Clean-clone proof of REPRODUCE.md** from a real commit (now possible, the work is committed): fresh clone, fresh venv, ruff, pytest, smoke, freeze dry run, with the outputs pasted.

## 4. Blocked (need the boss)

Real freeze inputs (locked splits, manifest, negatives), `freeze.approved` (boss only), the real final test, the field run on the robot, camera testing, GPU measurements.

## 5. Decision

P9 APPROVED (synthetic parts). Commit on `phase/P9` and merge into `main`; P9b follows.
