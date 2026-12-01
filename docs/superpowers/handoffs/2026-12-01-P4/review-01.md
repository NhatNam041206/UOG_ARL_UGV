# Review 01: P4 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of the P4 worktree (branch `phase/P4`, base `17e6002`). AGY's account is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 0 major, 1 minor.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check` | clean (134 files) |
| V2 | `python -m pytest tests` (PYTHONPATH = worktree) | 106 passed |
| V3 | `python -m leafbot.cli smoke --level cpu` | 11 of 11 passed (train, resume, eval, ONNX with max diff 1.5e-05, registry sync) |
| V4 | **hard kill**: a separate process runs a 4-epoch tiny CPU training; Claude kills it after epoch 2 was written to the artifact folder, then starts the same config again | status after the kill is `running`, epoch 2; the new process resumes from `last.pt` at epoch 2, finishes at epoch 4, status `done`; `results.csv` epochs `[1, 2, 3, 4]` with no duplicates or gaps |
| V5 | read of `queue.py` | `done` skipped; `interrupted`, `running` and `pending` are started or resumed (plan 3.8 rule 3) |
| V6 | notebook | nbformat 4.5, 21 cells, no loops, function or class definitions in any code cell |
| V7 | diff of `CLAUDE.md`, `pyproject.toml`; media/weight files in the tree | empty |
| V8 | `python -m leafbot.cli smoke --level colab` here | refuses with a clear message (no Colab runtime, no CUDA) |

The core is good: the resume logic works against a real process kill, not only against the test's cooperative stop.

## 3. Issues

### RV01-001 (MINOR): the `colab` smoke level does not follow the plan
- Plan section 3 says `leafbot smoke --level colab` runs the same chain at imgsz 320 for 3 epochs on GPU, with the checkpoint going to a temporary folder under the artifact root on Drive and a real kill-and-resume (the cell interrupts training after epoch 1 and starts it again). The implementation only switches the device to `"0"` and otherwise repeats the CPU parameters, with a plain interruption. This level is what the boss runs before every long Colab session, so a gap here means the first Colab run discovers it.
- Fix: make `run_smoke` use a small parameter table per level (`cpu`: imgsz 160, 2 epochs, temp dir; `colab`: imgsz 320, 3 epochs, a temp folder under `get_artifact_root()`, interrupt after epoch 1 then resume). Put the table in one place, make the resume step in the colab level run the training in a separate process that is killed (as in Claude's V4, using `subprocess`), and delete the temp folder at the end (only that folder, never anything else under the artifact root). Add a unit test that checks the parameter selection for both levels, and a test that the colab level creates its temp folder under a given artifact root, with the actual training mocked so it runs on CPU in seconds. State in the report that the Colab run itself is pending.
- Claude verifies: reads the table, runs the unit tests, runs `smoke --level cpu`, and runs the separate-process kill step once on CPU through a small override if the code offers one.

## 4. What the fix round must not do
Fix only RV01-001. No new features, no edits to `CLAUDE.md` or `pyproject.toml`, no commit, push, tag or merge. Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-P4 type=DONE round=fix-01`.

## 5. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.

## 6. Notes for the boss (not issues)
- Blocked on Colab and real data: P4.4 full GPU training of YOLO26n and RF-DETR-N, P4.9 notebook run and re-run after a disconnect, P4.10 sweeps S1 and S2. The sweep YAML files expand to 6, 6 and 9 runs.
- `rfdetr` is not in any extra of `pyproject.toml`. Which version to pin should be decided on the first Colab run; Claude will add it then.
