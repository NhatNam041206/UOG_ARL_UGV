# Fix 01: response to review-01 (colab)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-colab`, branch `phase/colab`. Nothing committed, pushed, tagged, or merged.
Scope: RV01-001, RV01-002, RV01-003 only, as requested. No other change. The global Python install was not touched
(per the instruction, the install was restored by the reviewer; no install ran outside a venv).

## RV01-001: the Colab install has a fallback and a guard (MAJOR)

Changed:
- `leafbot/data/colab.py`: new `install_package(repo_dir, constraints_file, *, record_path, runner, probe)`, with
  `probe_python_env()` (torch, CUDA and key versions, read in a subprocess), `run_pip()` (kernel's interpreter,
  `-m pip`), and `COLAB_INSTALL_EXTRAS = ".[train,web]"`.
  - Runs `pip install -e ".[train,web]" -c <constraints>`. On failure: prints the last 25 log lines, prints
    `RETRYING WITHOUT CONSTRAINTS` and `The install is NOT pinned`, retries once without constraints, and reports
    `pinned: false, retried: true`. If the retry also fails: raises with the log tail.
  - Probes torch before and after. Refuses with `the install replaced Colab's CUDA torch` and the log tail if CUDA was
    available before and is not after, or the torch version changed (only when a torch was present before).
  - Returns and prints a summary (`pinned`, `retried`, `returncode`, `torch_before`, `torch_after`, `versions`), and
    writes it as JSON when `record_path` is given.
- `leafbot/data/colab_notebook.py`: Step 1 cell is now
  `install_package(REPO, "constraints_colab.txt", record_path=f"{CONTENT}/install_record.json")` instead of
  `%pip install`. The Step 1 text explains the fallback and the guard.
- `tests/unit/test_colab_install.py` (new, 7 tests). The pip runner and the torch probe are injected fakes. No install
  runs and no network is used.
- `tests/unit/test_colab_notebook.py`: the install check now looks for the `install_package` call.

Output of the new tests (fake runner and probe):
```
tests/unit/test_colab_install.py::test_pinned_install_succeeds_without_retry PASSED [ 14%]
tests/unit/test_colab_install.py::test_failed_pinned_install_retries_once_without_constraints PASSED [ 28%]
tests/unit/test_colab_install.py::test_install_fails_loudly_when_both_attempts_fail PASSED [ 42%]
tests/unit/test_colab_install.py::test_refuses_when_the_install_replaces_cuda_torch PASSED [ 57%]
tests/unit/test_colab_install.py::test_refuses_when_torch_version_changes_even_if_cuda_stays PASSED [ 71%]
tests/unit/test_colab_install.py::test_no_torch_before_install_is_not_a_replacement PASSED [ 85%]
tests/unit/test_colab_install.py::test_install_record_is_written_as_json PASSED [100%]
7 passed in 0.12s
```

Headless notebook run (throwaway venv, the same two switches as before), with the new Step 1:
```
EXECUTED cells: 45 errors: 0
Install: pinned to constraints. torch=2.15.0+cpu cuda=False
Versions: {'torch': '2.15.0+cpu', 'ultralytics': '8.4.162', 'numpy': '2.4.6', 'onnxruntime': '1.28.0'}
```
`install_record.json` (the real record written by the run): `"pinned": true, "retried": false, "returncode": 0`,
`torch_before` = `torch_after` = `2.15.0+cpu`, `cuda: false`. The venv's numpy and OpenCV were already present from an
earlier run; the constraints file removes them from the install line by design.

Not exercised for real: the retry path against a real pip failure (no Colab Python here). It is covered by the
fake-runner tests above, and it is the only evidence for that path.

## RV01-002: the default sweep is the first-run sweep

Changed:
- `configs/sweeps/s0_first_run.yaml` (new): one run, YOLO26n, 15 epochs, 640 px, same base recipe as S1
  (`base_config: ../train/base.yaml`, F1, P0, seed 42). Its comment says it is a first-run check and that the real
  comparison is S1.
- `leafbot/data/colab_notebook.py`: `SWEEP` default is `"s0_first_run"`; options are `s0_first_run`,
  `s1_models_tier1`, `s1_models_tier2`, `s2_imgsz`, `demo_tiny`. The Step 2 text says what `s0_first_run` is for and that
  the real comparison is S1 (50 epochs per model).
- `tests/unit/test_colab_notebook.py`: new test that the default is `s0_first_run`, that every offered sweep file
  exists (`demo_tiny` excepted: DEMO mode only), and that the Markdown names `s0_first_run` and `s1_models_tier1`.

Expansion with `leafbot train status` (scratch artifact root, one command per sweep):
```
== s0_first_run       exit=0   yolo26n_b520acb8a4da   pending  0/15
== s1_models_tier1    exit=0   3 runs at 0/50
== s1_models_tier2    exit=0   3 runs at 0/50
== s2_imgsz           exit=0   3 runs at 0/50
```

## RV01-003: the drops test is deterministic (minor)

Changed: only `tests/unit/test_p7_runtime.py::test_realtime_benchmark_counts_drops_when_source_outpaces_detector`.
The helper `leafbot/runtime/realtime_bench.py` was not changed; it was not the cause.

The old test asserted `dropped > 0` at 100 fps on a 640 px detector. How many results arrived depended on machine speed,
and with only one result the helper raised `Only 1 timed results`.

The new test fixes the schedule with events, not timing:
1. the source releases frame 0 and waits until the detector has taken it;
2. the detector, on its first call, waits until the source has queued frame 39;
3. frames 1..39 replace each other in the size-1 queue: 38 dropped;
4. the detector takes frame 39 (second call); only then does the source finish, so the end-of-stream marker finds an
   empty queue.

Exact result: 40 captured, 2 processed, 38 dropped. Uses the dummy detector and no pacing. The test asserts the exact
numbers.

Pasted output, 20 runs in a row with 4 CPU-busy Python processes running (the busy processes were stopped afterwards):
```
run 1: 1 passed in 10.32s
run 2: 1 passed in 8.87s
...
run 19: 1 passed in 8.12s
run 20: 1 passed in 8.20s
PASSED 20 FAILED 0 (of 20, machine loaded by 4 busy python processes)
```

## Final checks (this worktree, PYTHONPATH set to the worktree root)

`python -m ruff check .`
```
All checks passed!
```

`python -m ruff format --check .`
```
194 files already formatted
```

`python -m pytest -p no:cacheprovider tests -W ignore`
```
351 passed in 376.37s (0:06:16)
pytest exit=0
```

`python -m leafbot.cli smoke --level cpu`
```
[PASS] colab_demo_eda: datasets=3, eda_done=3
[PASS] colab_demo_eda_summary: summary=EDA_SUMMARY.md, warnings=2
[PASS] colab_demo_training_data: images=36, boxes=117, splits={'train': 21, 'val': 3, 'test': 12}
Smoke test (cpu) passed: 27/27 checks.
smoke exit=0
```

Protected files: `git diff` on `leafbot/core`, `CLAUDE.md`, `pyproject.toml` is empty.

## Notes

- `docs/superpowers/handoffs/2026-12-01-colab/review-01.md` was read and not changed.
- The review's section 5 mentions only 001 and 002; the instruction for this round also asked for 003, and 003 is
  done here.
- The notebook was regenerated with `python -m leafbot.data.colab_notebook`, which formats through ruff. The test that
  the committed notebook equals the generator output passes.
- The E501 noqa on the notebook's sweep form line is a Colab constraint: the `# @param` list must stay on one line.
