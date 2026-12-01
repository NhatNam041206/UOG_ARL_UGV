# Reproduce the Checks From a Clean Clone

This guide re-runs the repository checks from a fresh clone in a fresh virtual environment. It also runs the **synthetic** final dry run, which exercises the final-test code without the locked test split.

**It does not reproduce the real final result.** That needs the locked local test split, an approved freeze, and the artifact root. Those are BLOCKED until the boss approves P9.1 (see [FREEZE.md](FREEZE.md)). Nothing in this guide opens the real test split.

## 1. Clone and create an environment

Use a new directory outside any existing checkout.

```bash
git clone <repository-url> leafbot-repro
cd leafbot-repro
git checkout <branch-or-commit>

python3.11 -m venv .venv          # Windows: py -3.11 -m venv .venv
. .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]"
```

`train` is needed by the smoke test (it trains a one-epoch YOLO on CPU). `web` is needed by the web tests and smoke steps. `dev` gives pytest and ruff.

## 2. Static checks and tests

```bash
export PYTHONPATH="$(pwd)"        # PowerShell: $env:PYTHONPATH = (Get-Location).Path
ruff check .
ruff format --check .
pytest -p no:cacheprovider tests -W ignore
```

## Known differences (observed on the clean clone, Windows 11, Python 3.11)

- **ruff version:** `pyproject.toml` only sets `ruff>=0.6`. Newer ruff (0.17.x) also checks Python code blocks in `docs/*.md`, so `ruff format --check .` fails on two existing docs (`docs/ADDING_A_METHOD.md`, `docs/plans/leaf-detection-pipeline-plan.md`). The P9 worktree passed with ruff 0.15.5. Install `ruff==0.15.5` to reproduce the check exactly.
- **Dependency versions:** the `>=` ranges resolve to newer releases (for example numpy 2.x, OpenCV 5.x, ultralytics 8.4.224) than the ones recorded in older `run.json` files. Compare `library_versions` in `run.json` and `freeze.yaml` before comparing numbers.
- **`test_subprocess_hard_kill_and_resume_on_cpu` fails in a Windows venv:** the helper in `leafbot/testing/smoke.py` kills the process it started, which is the venv's launcher stub; the training process it spawned can keep the log file open, so the cleanup `unlink` fails with `WinError 32`. The same helper passed inside `leafbot smoke --level cpu` in the same venv. It passed in the base interpreter. This is a known harness issue, not a P9 change.

## 3. Synthetic end-to-end smoke

```bash
leafbot smoke --level cpu
```

The smoke test creates its own temporary artifact root and deletes it at the end. It must not touch `ARTIFACT_ROOT`.

## 4. Freeze and final dry run (synthetic)

Use a scratch directory outside the repository:

```bash
leafbot freeze --dry-run-synthetic --out /tmp/leafbot-dry/freeze.yaml --allow-dirty   # clean clone: drop --allow-dirty
leafbot freeze verify /tmp/leafbot-dry/freeze.yaml
leafbot eval final --freeze /tmp/leafbot-dry/freeze.yaml --dry-run-synthetic \
  --artifact-root /tmp/leafbot-dry/artifacts
```

Expected result: `freeze verifies`, and `reports/FINAL_dry_run_synthetic.md` is written with the synthetic banner and no PASS or MISS verdicts. The numbers in that report are about the synthetic dataset only.

## 5. Real final evaluation (BLOCKED)

These steps are for the boss, after P9.1 is approved. They are not run by this guide.

1. Freeze on the local dataset (`leafbot freeze --config ... --splits-dir ... --coco-test ... --images-root ... --negatives-dir ...`).
2. `leafbot freeze verify` must print `Freeze verifies`.
3. The boss creates `freeze.approved` containing the `freeze_id`.
4. `leafbot eval final --freeze <freeze.yaml> --artifact-root "$ARTIFACT_ROOT"` (once). Keep the resulting `final.lock`.

## What to record when you re-run

- Git SHA and whether the tree is dirty (from `run.json` and `freeze.yaml`).
- `pytest` summary line, `ruff` output, and the smoke summary line.
- The `freeze_id` printed by the dry run.

Compare numbers only from run folders (`run.json`, `metrics.json`, `bench.json`), not from the console.
