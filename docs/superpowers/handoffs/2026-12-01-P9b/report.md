# Handoff: P9b (follow-ups found by the P9 clean-clone run)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P9b`, branch `phase/P9b`, base `main` = e855cd8. **Nothing committed, pushed, tagged, or merged.** All changes are uncommitted, so the proof below is in two stages (A: committed `main` HEAD; B: committed HEAD plus this phase's files overlaid).

## Done

1. **Process-tree kill** (`leafbot/testing/smoke.py`, item 1 only)
   - New `kill_process_tree(proc)`: collects the children recursively with `psutil`, kills them, kills the parent, waits for the parent, and waits for the children. It raises `RuntimeError` if a child is still alive after the wait, because a live child keeps the log locked.
   - Children are collected before the parent is killed, because orphans are re-parented and can no longer be found from the parent.
   - Used at all four former kill sites: the normal kill after the checkpoint, the timeout branch, and the `finally` cleanup. The `finally` now always tears down the tree, including children left behind by a launcher that has already exited.
   - POSIX behaviour is the same: children are killed too, which is the intended cleanup. No POSIX run was done here (Windows only).
   - Tests (`tests/unit/test_smoke_process_tree.py`, 3 tests): a parent that starts a child holding the log handle; after the tree kill the child is gone and the log deletes; an already-exited process is a no-op; two children are both killed.
2. **Dependency reproducibility** (item 2)
   - `pyproject.toml` (the only edit allowed there): `dev` extra pins `ruff==0.15.5`.
   - `constraints.txt` (new, repo root): 78 pinned packages, the full install closure of the `[train,web,dev]` extras. It was computed from the installed metadata of the global Python 3.11 that produced the reviewed results (numpy 1.26.4, opencv-python 4.10.0.82, torch 2.9.1, torchvision 0.24.1, ultralytics 8.4.162, onnx 1.22.0, onnxruntime 1.28.0, pydantic 2.11.4, fastapi 0.165.0, uvicorn 0.41.0, starlette 1.10.0, httpx 0.28.1, pycocotools 2.0.11, scikit-learn 1.5.2, scipy 1.17.1, matplotlib 3.9.2, paho-mqtt 2.1.0, psutil 6.0.0, pytest 9.0.2, ruff 0.15.5, typer 0.24.1, PyYAML 6.0.2, Pillow 12.3.0). Every package named in the boss's list is present. The header says how it was generated and what it covers.
   - `README.md` and `docs/REPRODUCE.md` document `pip install -e ".[train,web,dev]" -c constraints.txt` and say that the plain command resolves newer versions.
3. **Stale documentation** (item 3)
   - `README.md`: status line now says P0 to P9 are merged, lists what is implemented, and what is blocked (TensorRT engine build, Mosquitto check, camera, real final test, field run) with the reason for each. Links `docs/DEPLOY_EDGE.md`.
   - `docs/TROUBLESHOOTING.md`: rewritten. TensorRT and MQTT entries now describe the implemented code, the fallback chain, the MQTT config fields and defaults (from `leafbot/sinks/mqtt.py`), and the blocked checks with the actual messages. Links `DEPLOY_EDGE.md`. The `runtime bench` command is listed.
   - `docs/FIELD_RUN_CHECKLIST.md`: its statement "MQTT sink is not implemented" was stale; corrected (the sink exists; Mosquitto check and motion-module integration are untested). This file is outside the boss's list; it was the only other stale statement found in a sweep of `README.md` and `docs/*.md`.
   - `docs/REPRODUCE.md`: install uses the constraints file; the two "known differences" that are now fixed (ruff version, Windows kill-resume) are removed; the platform limit of the constraints file is documented.
4. **Clean-clone proof**: see below.
5. **One fix to a P9 test, outside the boss's list** (disclosed, see Deviations): `tests/unit/test_freeze_final.py::test_freeze_records_every_required_field_and_verifies` asserted `git.dirty is True`. That holds only in a dirty worktree; in the clean clone it correctly records `False`. The assertion now compares with the actual state (`git_state()`).

## Checks

Worktree (PYTHONPATH = worktree root, global Python 3.11):

`python -m ruff check .`
```
All checks passed!
```

`python -m ruff format --check .`
```
183 files already formatted
```

`python -m pytest -p no:cacheprovider tests -W ignore`
```
303 passed in 237.61s (0:03:57)
pytest exit=0
```

`python -m leafbot.cli smoke --level cpu`
```
[PASS] freeze_verify: verifies=True, tampered_detected=True
[PASS] final_dry_run: report=FINAL_dry_run_synthetic.md, labelled_synthetic_no_verdicts=True
[PASS] final_gate_synthetic_refused: real final refuses a synthetic freeze
Smoke test (cpu) passed: 24/24 checks.
smoke exit=0
```

## Clean-clone proof (two stages)

Environment for both stages: a fresh venv (`python -m venv`, outside any checkout), `pip install -e ".[train,web,dev]" -c <constraints>`, then every command through the venv's own executables (`<venv>\Scripts\python.exe -m ...`, `<venv>\Scripts\leafbot.exe`). Scratch folders are under the session scratchpad.

### Stage A: `git clone` of main HEAD (e855cd8), committed code only

- Clone: `git clone D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-P9b`; HEAD `e855cd8 docs: update current phase line (P9b)`; `git status` clean. The clone was read from the worktree's repository because it has the same object store and the same commit as `main`. The main repo directory was not touched.
- Install: `pip install -e ".[train,web,dev]" -c constraints_for_stageA.txt`, exit 0. The constraints file was copied **from the worktree into a scratch folder outside the clone**, because `constraints.txt` is not committed yet. The clone stayed clean.
- Versions in the venv: numpy 1.26.4, opencv-python 4.10.0.82, torch 2.9.1, ultralytics 8.4.162, onnxruntime 1.28.0, ruff 0.15.5, pytest 9.0.2, pydantic 2.11.4 (match the constraints). 79 packages including the editable `leafbot`.
- `ruff check .`: All checks passed, exit 0. `ruff format --check .`: 182 files already formatted, exit 0.
- `pytest tests -W ignore`: **298 passed, 2 failed**, exit 1. Failures:
  - `tests/unit/test_train_smoke_levels.py::test_subprocess_hard_kill_and_resume_on_cpu`: `PermissionError: [WinError 32] ... _smoke_subproc_yolo26n_*.log` (the known process-tree bug, fixed in this phase).
  - `tests/unit/test_freeze_final.py::test_freeze_records_every_required_field_and_verifies`: `assert (False is True)` (the test assumption fixed in this phase).
- `leafbot smoke --level cpu`: **24/24 passed**, exit 0. This includes the kill-resume step, which uses the same helper as the failing test (see Differences).
- Freeze dry run exactly as `docs/REPRODUCE.md` section 4 (no flags): `freeze_id=f1389378f2d5 synthetic=True git_sha=e855cd8... dirty=False`, exit 0; `Freeze verifies: every hash matches.`, exit 0; `eval final --dry-run-synthetic`: `Final report written: ...FINAL_dry_run_synthetic.md`, exit 0. The report has 0 occurrences of PASS or MISS.
- Commands kept in the docs, run in stage A:
  - `leafbot run --source video:<synthetic clip> --detector classical_exg --out <dir>`: exit 0, `Processed 50 frame(s) (mode=sync, dropped=0, detector=classical_exg).`
  - `leafbot models list --only-done` (empty ARTIFACT_ROOT): exit 0, `No registered models found in ...\registry\models.yaml`.
  - `leafbot export info`: exit 0.
  - `leafbot export trt --onnx ... --engine ...`: exit 2, `BLOCKED: TensorRT engine build is BLOCKED: the 'tensorrt' package is not installed on this machine. Build on the RTX laptop with the [trt] extra.` (as documented).
  - `leafbot runtime bench --config <yaml> --frames 30 --warmup 5 --source-fps 30 --out <dir>`: exit 0 (JSON written).
  - `leafbot web --help`, `leafbot models sync --help`: exit 0.
- `leafbot eval bench --config <yaml> --frames 20 --warmup 5 --out <dir>` (stage B clone): `Bench done (classical_exg:exg_otsu): FPS=81.02, p50=11.61 ms, p95=16.48 ms, gpu_present=False, dropped=0`, exit 0. Small frame counts, so this is a check of the command, not a measurement.

### Stage B: stage A clone plus this phase's files overlaid

Overlay: the nine files from `git ls-files -m -o --exclude-standard` (constraints.txt, tests/unit/test_smoke_process_tree.py, README.md, docs/FIELD_RUN_CHECKLIST.md, docs/REPRODUCE.md, docs/TROUBLESHOOTING.md, leafbot/testing/smoke.py, pyproject.toml, tests/unit/test_freeze_final.py). The clone is dirty after this, so the freeze needs `--allow-dirty`.

- `ruff check .`: All checks passed. `ruff format --check .`: 183 files already formatted.
- Changed tests, named (`-o addopts="" -v`):
  - `tests/unit/test_smoke_process_tree.py::test_kill_process_tree_kills_child_and_releases_log` PASSED
  - `tests/unit/test_smoke_process_tree.py::test_kill_process_tree_is_safe_on_an_already_exited_process` PASSED
  - `tests/unit/test_smoke_process_tree.py::test_kill_process_tree_kills_several_children` PASSED
  - `tests/unit/test_train_smoke_levels.py::test_subprocess_hard_kill_and_resume_on_cpu` PASSED
  - `tests/unit/test_freeze_final.py::test_freeze_records_every_required_field_and_verifies` PASSED
  - `5 passed`
- Full suite: `303 passed in 227.04s (0:03:47)`, exit 0.
- `leafbot smoke --level cpu`: `Smoke test (cpu) passed: 24/24 checks.`, exit 0.
- Freeze dry run with `--allow-dirty`: `freeze_id=ba859cecb4ae synthetic=True ... dirty=True`, verify OK, `eval final --dry-run-synthetic` exit 0.

## Results

- No metrics are reported in this phase. The only numbers printed are from synthetic data and from a smoke-size bench (20 frames), and they are not measurements of Leafbot. Every number in a report comes from a run folder.
- The 10 FPS target has not been measured here (no GPU run). Unchanged from P9.

## Differences found in the clean-clone run (all of them)

1. **Kill-resume test failed in stage A (pytest), not in stage B.** The mechanism: the venv's `python.exe` is a launcher that starts the real interpreter as a child, and `kill()` killed only the launcher. Process sampling during the failing run showed the chain `pytest` → launcher → `leafbot.cli train run`. Fixed by the process-tree kill; verified by the named PASS in stage B.
2. **The same helper passed inside `leafbot smoke` in stage A, and failed inside pytest in stage A.** I did not isolate why the two paths differ. Stage B passes both, so I am not claiming a root cause beyond the process tree.
3. **Freeze test assumed a dirty tree.** `test_freeze_records_every_required_field_and_verifies` failed in the clean clone (`dirty` is `False` there). Fixed: the test compares with the actual state. This is a P9 test bug that the clean clone exposed; the fix is outside the boss's list of files and is disclosed here.
4. **`pip check` conflict seen once, not in the venv.** An earlier `pip check` run reported `pyppeteer 2.0.0 requires websockets<11` with `websockets 16.1` installed. That run used the global interpreter; `pyppeteer` is not installed in the venv. The venv's own `pip check` reports `No broken requirements found.`
5. **`ruff format --check .` clean with the pin.** In P9's clean clone, ruff 0.17.6 reformatted two Markdown docs. With `ruff==0.15.5` pinned in the dev extra (and in the constraints), stage A and stage B both pass.
6. **Constraints file was uncommitted.** Stage A used a copy of `constraints.txt` placed outside the clone, so the clone itself stayed clean. A committed constraints file removes this step.
7. **Dirty clone needs `--allow-dirty` (stage B).** Expected; the overlay makes the clone dirty. In stage A (clean) the freeze runs with no flag and records `dirty=False`.
8. **`pytest` `addopts = "-q"` cancels `-v`.** Named output needs `-o addopts=""`. No effect on results.
9. **Platform.** Everything was run on Windows 11. The constraints file was generated on Windows; a Linux or macOS clone is not verified.

## Deviations from plan

- Clone source: the worktree's repository was used for `git clone`, because it shares the object store and its HEAD equals `main`. No file in the main repo directory was touched.
- Stage A constraints: copied from the worktree (see Difference 6).
- One P9 test changed outside the boss's list (Difference 3).
- `constraints.txt` is the full transitive closure of the extras (78 packages), not only the named direct and key transitive packages. It is a superset of the named list, so every named package is pinned.
- The kill helper also tears down children after a normal exit (the `finally`). This is a behaviour addition, not a change to the normal path.

## Open issues / questions for the boss

- Commit this phase, so the next clean-clone proof can clone the real commit and the constraints file is not an out-of-tree copy.
- A GPU run on the RTX laptop is still needed for the TensorRT build and the FPS target (unchanged).
- Mosquitto check still BLOCKED (`mosquitto_sub` not installed).

## BLOCKED

1. TensorRT engine build: `tensorrt` package not installed (the message above is the real output). The CUDA Toolkit 12.1 directory is on PATH, but torch is the CPU build.
2. Real Mosquitto check: `mosquitto_sub` not on PATH.
3. Camera, GPU, and laptop FPS: not run here.
4. Real final test, field run: unchanged from P9 (need the locked test split, approval, robot).
