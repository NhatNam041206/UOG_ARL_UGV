# Review 01: colab bundle (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of the worktree `leafbot-vision-colab` (branch `phase/colab`, base `b2c3d7e`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 1 major, 2 minor.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check` | clean (193 files) |
| V2 | `python -m pytest tests`, `python -m leafbot.cli smoke --level cpu` | foreground run: 343 passed, smoke 27 of 27. A second run that overlapped with other work on the machine: 342 passed, 1 failed (RV01-003) |
| V3 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty |
| V4 | my own hand-made dataset for `leafbot data eda`: 4 images (640x480, 1280x960, 320x240, 640x480 without boxes), 6 boxes, one box outside its image, one exact duplicate box | counts 4 and 6; `outside_image` 1; `duplicate_boxes` 1; `images_without_annotations` 1; 7 plots written; every number equals my hand count |
| V5 | read of the install cell | `%pip install -q -e ".[train,web]" -c constraints_colab.txt` with no fallback (RV01-001) |
| V6 | read of the sweep choice | the default is `s1_models_tier1` (6 runs, 50 epochs, 640 px) (RV01-002) |
| V7 | the implementer's side effect: the **global** Python's editable `leafbot` install pointed at a scratch copy after its first headless attempt | Claude restored it with `pip install -e . --no-deps` from the main repo; `pip show leafbot` now shows the main repo and `import leafbot` from another directory resolves to it. The notebook now uses `%pip`, which installs into the kernel's own environment |

## 3. Issues

### RV01-001 (MAJOR): the Colab install can fail on the boss's first run, with no fallback
- `constraints_colab.txt` drops torch, numpy and OpenCV but still hard-pins about 70 other packages (for example `scipy==1.17.1`, `onnxruntime==1.28.0`, `ultralytics==8.4.162`) that were resolved on Windows with Python 3.11. Colab's Python version is unknown here and may have no wheel for one of these pins; pip then aborts and the notebook stops at Step 1. The boss asked for a notebook that runs after uploading the zip, so this is the most likely way it fails.
- Fix (in package code `leafbot/data/colab.py`, called by the cell; the cell stays thin):
  1. A function `install_package(repo_dir, constraints_file)` that runs `sys.executable -m pip install -e ".[train,web]" -c <constraints>`; on a non-zero exit it prints the last lines of the pip error, then **retries once without the constraints file**, and prints a clear banner saying the install is not pinned and that results are less reproducible. It returns a small dict (`pinned: bool`, `returncode`, `retried`, resolved versions of torch, ultralytics, numpy, onnxruntime) that the notebook prints and stores in the run record.
  2. Before and after the install, record `torch.__version__` and `torch.cuda.is_available()` (via a subprocess, so the kernel's imported module is not stale). If CUDA was available before and not after (or the torch version changed), fail loudly with the message "the install replaced Colab's CUDA torch", with the pip log tail, instead of continuing on the CPU.
  3. Tests: the retry path (use a fake `pip` runner injected into the function that fails when the constraints file is given and succeeds without it), the no-retry path, and the torch-replaced detection (fake before and after values). No network needed.
- Claude verifies: reads the function, runs the new tests, re-runs the headless notebook run.

### RV01-002 (MINOR): the default sweep is too big for a first Colab run
- A first run on real data should prove the whole path in minutes, not hours. Add `configs/sweeps/s0_first_run.yaml` (YOLO26n only, 15 epochs, 640 px, same base recipe) and make it the notebook's default. `s1_models_tier1`, `s1_models_tier2`, `s2_imgsz` and `demo_tiny` stay selectable. The notebook text must say what `s0_first_run` is for and that the real comparison is S1.
- Claude verifies: the sweep expands (`leafbot train status`), the notebook test that every listed sweep exists still passes.

### RV01-003 (MINOR): a wall-clock test fails under load
- In Claude's loaded run one test failed; the implementer saw the same flake once (`tests/unit/test_p7_runtime.py::test_realtime_benchmark_counts_drops_when_source_outpaces_detector`, `RuntimeError: Only 1 timed results; increase frames or the clip.`). A test that fails when the machine is busy hides real failures.
- Fix: make that test independent of wall-clock speed (a deterministic fake detector and source schedule, or a clip long enough that the minimum number of timed results is always reached regardless of speed). Run the test 20 times in a row and under a CPU-busy second process, and paste the result. Change only that test (and the benchmark helper if it is the cause); say so in `fix-01.md`.
- Claude verifies: runs the test repeatedly while a busy loop runs.

## 5. What the fix round must not do
Fix only RV01-001 and RV01-002. No new features, no commit, push, tag or merge. Update the notebook generator and regenerate the notebook (the test that the committed notebook equals the generator output must pass). Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-colab type=DONE round=fix-01`.

## 6. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.
