# Reproduce the Checks From a Clean Clone

This guide re-runs the repository checks from a fresh clone of a **commit**, in a fresh virtual environment, with the pinned versions from `constraints.txt`. It also runs the **synthetic** final dry run, which exercises the final-test code without the locked test split.

**It does not reproduce the real final result.** That needs the locked local test split, an approved freeze, and the artifact root. Those are BLOCKED until the boss approves P9.1 (see [FREEZE.md](FREEZE.md)). Nothing in this guide opens the real test split.

A clone only contains committed files. Work that is not committed cannot be reproduced this way; commit first (the boss decides when).

## 1. Clone and create an environment

Use a new directory outside any existing checkout.

```bash
git clone <repository-url> leafbot-repro
cd leafbot-repro
git checkout <commit-or-branch>

python3.11 -m venv .venv          # Windows: py -3.11 -m venv .venv
. .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]" -c constraints.txt
```

The `-c constraints.txt` part pins every package to the version that produced the reviewed results. Without it, pip resolves the newest versions allowed by the ranges in `pyproject.toml` (for example numpy 2.x, OpenCV 5.x, and ultralytics 8.4.224 in a fresh install), and the numbers may not match the reviewed ones.

`train` is needed by the smoke test (it trains a one-epoch YOLO on CPU). `web` is needed by the web tests and smoke steps. `dev` gives pytest and ruff (`ruff==0.15.5`, pinned in `pyproject.toml`).

## 2. Static checks and tests

```bash
export PYTHONPATH="$(pwd)"        # PowerShell: $env:PYTHONPATH = (Get-Location).Path
ruff check .
ruff format --check .
pytest -p no:cacheprovider tests -W ignore
```

## 3. Synthetic end-to-end smoke

```bash
leafbot smoke --level cpu
```

The smoke test creates its own temporary artifact root and deletes it at the end. It must not touch `ARTIFACT_ROOT`. Its training step starts a subprocess and kills that subprocess together with every child it started (on Windows, a venv's `python.exe` is a launcher that starts the real interpreter as a child).

## 4. Freeze and final dry run (synthetic)

Use a scratch directory outside the repository:

```bash
leafbot freeze --dry-run-synthetic --out /tmp/leafbot-dry/freeze.yaml
leafbot freeze verify /tmp/leafbot-dry/freeze.yaml
leafbot eval final --freeze /tmp/leafbot-dry/freeze.yaml --dry-run-synthetic \
  --artifact-root /tmp/leafbot-dry/artifacts
```

On a clean clone these commands need no flags. If the clone is dirty (for example you overlaid uncommitted changes), add `--allow-dirty` to the first command. The flag is recorded in `freeze.yaml` (`git.dirty: true`).

Expected result: `freeze verifies`, and `reports/FINAL_dry_run_synthetic.md` is written with the synthetic banner and no PASS or MISS verdicts. The numbers in that report describe the synthetic dataset only.

## 5. Real final evaluation (BLOCKED)

These steps are for the boss, after P9.1 is approved. They are not run by this guide.

1. Freeze on the local dataset (`leafbot freeze --config ... --splits-dir ... --coco-test ... --images-root ... --negatives-dir ...`), from a committed tree.
2. `leafbot freeze verify` must print `Freeze verifies`.
3. The boss creates `freeze.approved` containing the `freeze_id`.
4. `leafbot eval final --freeze <freeze.yaml> --artifact-root "$ARTIFACT_ROOT"` (once). Keep the resulting `final.lock`.

## Known differences

- **Platform:** `constraints.txt` was generated on Windows 11 with Python 3.11; Linux/WSL2 GPU installs use `scripts/constraints_linux.txt` (see [LOCAL_WSL.md](LOCAL_WSL.md)).
- **Not yet verified:** a fresh clean-clone reproduction on Linux or macOS. Only the Windows clean-clone reproduction and a WSL2 Ubuntu 22.04 in-place pytest run are recorded.
- **Real-data steps:** section 5 cannot be run from a clone without the artifact root and the approved freeze.

## What to record when you re-run

- Git SHA of the clone (`git rev-parse HEAD`) and whether the tree is dirty (`git status --porcelain`).
- The Python version and the `pip freeze` output, to compare with `constraints.txt`.
- `pytest` summary line, `ruff` output, and the smoke summary line.
- The `freeze_id` printed by the dry run.

Compare numbers only from run folders (`run.json`, `metrics.json`, `bench.json`), not from the console.
