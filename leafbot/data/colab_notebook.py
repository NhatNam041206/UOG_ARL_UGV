# ruff: noqa: E501  (the Markdown and cell text below has long lines by design)
"""Builds `notebooks/leafbot_colab_train_eda.ipynb` from the dataset cards.

The notebook is generated so that every dataset card in `datasets/*.yaml` gets an upload cell (Step 3)
and its own EDA section (Step 4). Every code cell only calls a package function or a CLI command: the
logic lives in `leafbot.data.colab`, `leafbot.data.eda`, and the rest of the package, so it is tested.

Regenerate after changing a card or the cells:
    python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb
A unit test fails if the committed notebook no longer matches the generator.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from leafbot.data.colab import dataset_table_markdown, list_card_names

NOTEBOOK_NAME = "leafbot_colab_train_eda.ipynb"


def _md(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    body = text.strip("\n")
    parts = body.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


INTRO = """
# Leafbot: Colab training, EDA, and comparison (Colab GPU + Google Drive notebook)

**Standing rule (2026-12-08):** training runs **only** when Google Drive is mounted and writable **and**
a Colab GPU (`torch.cuda.is_available()`) is attached. There is **no silent fallback** to Colab local disk
or CPU.

**Before you start (about 5 minutes):**
1. Set the runtime to a GPU: *Runtime > Change runtime type > Hardware accelerator > GPU*.
2. In the Colab file panel (folder icon on the left), upload **`leafbot-colab.zip`** to `/content`
   (or copy it from Google Drive).
3. Upload dataset archives to Google Drive at `MyDrive/leafbot/data_zips/<dataset>.zip` (or
   `/content/data_zips/<dataset>.zip`). Datasets not present are listed as missing and skipped.
4. Press *Runtime > Run all* once per session. Checkpoints, `status/runner.json`, and progress files sync
   automatically through Google Drive to your laptop tracker. Use `MyDrive/leafbot/control/PAUSE` or
   `STOP` to pause/stop cleanly at epoch end.

`OFF_COLAB` (Step 0) is `False` on Colab. Keep it `False` in Colab.
"""

STEP0_MD = """
## Step 0. Upload and unpack the bundle

The zip is `/content/leafbot-colab.zip`. It is unpacked to `/content/leafbot-vision` and its SHA-256 is
checked against `SHA256SUMS` when that file is next to the zip. The runtime is checked for a GPU: if
none is attached, the next cell prints a clear warning and training will not be practical.
"""

STEP0_CODE = """
# Step 0: unpack and check the bundle. OFF_COLAB is False on Colab (see the notes above).
import os
import shutil
import sys

OFF_COLAB = False
CONTENT = os.environ.get("LEAFBOT_CONTENT_DIR", "/content")
BUNDLE_ZIP = os.environ.get("LEAFBOT_BUNDLE_ZIP", f"{CONTENT}/leafbot-colab.zip")
REPO = f"{CONTENT}/leafbot-vision"
if not os.path.isdir(REPO):
    shutil.unpack_archive(BUNDLE_ZIP, CONTENT)
sys.path.insert(0, REPO)
os.chdir(REPO)
from leafbot.data.colab import runtime_report, verify_bundle_sha  # noqa: E402

verify_bundle_sha(BUNDLE_ZIP)
CARDS_DIR = f"{REPO}/datasets"
UPLOAD_DIR = f"{CONTENT}/data_zips"
print("Repository:", REPO)
"""

STEP0_GPU_CODE = """
# Runtime check: GPU and torch (nvidia-smi is not available off Colab; the report says so).
runtime_report(warn=True)
"""

STEP1_MD = """
## Step 1. Install

Colab already ships a CUDA build of torch and its own NumPy, so the repository constraints are not forced
on it. `make_colab_constraints` writes `constraints_colab.txt` from `constraints.txt` and removes `torch`,
`torchvision`, `numpy`, `opencv-python*`, and the Windows-only pins.

**Extras:** `[train]` is needed for training. `[web]` is needed because `leafbot smoke` (Step 6) runs its
web-API steps, which import FastAPI and httpx. `[dev]` (pytest, ruff) is not needed on Colab.

The install is pinned to `constraints_colab.txt`. If the pinned install fails, the notebook prints the
pip log, retries once without the pins, and says clearly that the install is NOT pinned. It also refuses
to continue if the install replaced Colab's CUDA torch. The result is saved to `install_record.json`.
"""

STEP1_CODE = """
from leafbot.data.colab import make_colab_constraints

make_colab_constraints("constraints.txt", "constraints_colab.txt")
"""

STEP1_PIP = """
from leafbot.data.colab import install_package  # noqa: E402

install_info = install_package(
    REPO,
    "constraints_colab.txt",
    record_path=f"{CONTENT}/install_record.json",
)
"""

STEP1_CHECK = """
runtime_report(warn=True)
"""

STEP2_MD = """
## Step 2. Settings (Google Drive + GPU gate)

Change the form fields on the right, then run the cell.

- **USE_DRIVE**: must stay `True`. `setup_artifact_root` mounts Google Drive, verifies `DRIVE_PATH` is
  mounted and writable, and verifies `torch.cuda.is_available()`. If Drive is not mounted/writable or no
  GPU is attached, this cell raises a hard error (no silent fallback to local disk).
- **SWEEP**: which training sweep to run (files in `configs/sweeps/`). The default `s0_first_run` is
  a first-run check: one model (YOLO26n) for 15 epochs, to prove the whole path on your data in
  minutes to an hour. The real model comparison is `s1_models_tier1` (50 epochs per model; it needs
  many GPU hours). `demo_tiny` is only for DEMO mode.
- **RUN_DRIVE_JOBS**: when `True`, Step 7 polls `<DRIVE_PATH>/jobs/pending/*.json` using the atomic
  Drive job worker (honoring `<DRIVE_PATH>/control/PAUSE` and `STOP` and updating
  `<DRIVE_PATH>/status/runner.json`).
- **MAX_HOURS**: the queue stops starting new runs after this many hours; re-running the cell resumes.
- **DEMO_SYNTHETIC**: generate synthetic datasets (still requires Drive + GPU on Colab).
"""

STEP2_CODE = """
# Form fields (Colab shows them as controls). Keep USE_DRIVE = True (hard Drive + GPU gate).
USE_DRIVE = True  # @param {type:"boolean"}
DRIVE_PATH = "/content/drive/MyDrive/leafbot"  # @param {type:"string"}
DATASET_VERSION = "colab_v1"  # @param {type:"string"}
SWEEP = "s0_first_run"  # @param ["s0_first_run", "s1_models_tier1", "s1_models_tier2", "s2_imgsz", "demo_tiny"]  # noqa: E501
MAX_HOURS = 1.0  # @param {type:"number"}
HEARTBEAT_SECONDS = 120.0  # @param {type:"number"}
RUN_DRIVE_JOBS = False  # @param {type:"boolean"}
SEED = 42  # @param {type:"integer"}
DEMO_SYNTHETIC = False  # @param {type:"boolean"}

from leafbot.data.colab import setup_artifact_root  # noqa: E402

ARTIFACT_ROOT = setup_artifact_root(USE_DRIVE, DRIVE_PATH, off_colab=OFF_COLAB, require_gpu=True)
LOCAL_DATA = f"{CONTENT}/data_local"
"""

STEP3_MD = """
## Step 3. Datasets (upload or locate each archive)

The table lists every dataset card in `datasets/*.yaml`: its group, task, license, whether it is a manual
download, and where to upload the archive. Each dataset has its own cell below: it looks for
`/content/data_zips/<name>.zip`, checks SHA-256 when the card pins one, extracts the archive to
`ARTIFACT_ROOT/data/raw/<name>/`, and writes `SOURCE.md` with the SHA-256.

Datasets that are not uploaded are reported as `missing` and skipped.

**A damaged or incomplete upload is reported, not extracted.** Each archive is checked against the size
published in its card (`size_mismatch`), against its MD5 or SHA-256 when the card pins one (`md5_mismatch`,
`sha_mismatch`), and by reading the zip (`bad_zip`, for example a file cut off during the upload). The cell
then prints what to do. The usual cause is an upload that did not finish, so upload the file again.

**Upload through Google Drive (recommended for large archives).** Upload each archive to Google Drive as
`MyDrive/leafbot/data_zips/<dataset>.zip` (in the Drive folder that `DRIVE_PATH` points to, plus `/data_zips`).
With `USE_DRIVE = True`, the Drive-copy cell below copies the archives to `/content/data_zips` when the local
copy is missing or has another size. Or copy one file by hand with `!cp`, as the advice in the cell shows.

"""

STEP3_DEMO_CODE = """
# DEMO mode only: generate the synthetic multi-resolution datasets (no real data).
from leafbot.data.colab import generate_demo_datasets  # noqa: E402

if DEMO_SYNTHETIC:
    generate_demo_datasets(ARTIFACT_ROOT, seed=SEED)
"""

STEP3_DRIVE_CODE = """
# Drive copy (only when USE_DRIVE is True): MyDrive/leafbot/data_zips/<dataset>.zip is copied to
# /content/data_zips when the local copy is missing or another size. Matching files are kept.
from leafbot.data.colab import copy_zips_from_drive  # noqa: E402

if USE_DRIVE:
    copy_zips_from_drive(
        cards_dir=CARDS_DIR,
        upload_dir=UPLOAD_DIR,
        drive_dir=f"{DRIVE_PATH}/data_zips",
    )
"""

STEP4_MD = """
## Step 4. Convert to canonical COCO, sanity checks, and EDA (one section per dataset)

Every dataset is converted to canonical single-class `leaf` COCO (the converter for its card format), then
`leafbot data eda` writes `eda/<dataset>/` (eda.json, EDA.md, plots, sample grid). Each section below
shows the result inline. A dataset that is missing, has no box annotations (formats `classification` and
`images_only`), or whose conversion fails is reported and skipped.

Sanity checks in every section: boxes outside the image, zero or negative area, duplicate boxes, images
without annotations, missing or corrupt image files, declared size differing from the decoded size, and
near-duplicate images (pHash).

"""

STEP4_SUMMARY_MD = """
### How to read the cross-dataset summary

- **Median size at 640x480-equivalent** is the short side of each box after scaling the image to 480 px
  height. This is the scale the robot camera sees. The P2b rule warns when two datasets differ by more than
  2x in this median.
- A warning means the same leaf looks very different in those datasets. Training on them together without
  correction teaches a wider size range than the camera produces.
- **Decision to make:** either rescale each dataset to the camera's median leaf size
  (`leafbot data export --scale-to-median-leaf-px <px>`, which is off by default until the local median is
  measured), or keep the originals and accept the spread. Write the decision into the training sweep.
- Near-duplicates inflate the apparent dataset size. If a dataset has many, they are removed from the test
  split automatically (Step 5).
"""

STEP5_MD = """
## Step 5. Prepare training data

All converted datasets are merged into one COCO with flattened file names. Then:
- **group split** 70/10/20 by plant (manifest), session, and near-duplicate group; public images, which
  have no plant identity, are their own plant but still grouped by near-duplicate;
- **leakage check** (`assert_no_split_leakage`): the run stops if any group is in two splits;
- **test split is written for the record and is never loaded in this notebook**: it is opened only once,
  in the P9 final test;
- YOLO and COCO exports, `SHA256SUMS`, a copy in `ARTIFACT_ROOT/data/training/<version>/`, and a copy on
  the Colab local disk for fast training.
"""

STEP6_MD = """
## Step 6. Smoke test (stop here if it fails)

`leafbot smoke --level colab` runs the same chain as the CPU smoke, on the GPU, with a real kill-and-resume
of training. It only runs on a Colab GPU runtime. Off Colab (`OFF_COLAB = True`) this cell is skipped.
"""

STEP6_CODE = """
from leafbot.data.colab import run_cli  # noqa: E402

run_cli(["smoke", "--level", "colab"], off_colab=OFF_COLAB)
"""

STEP7_MD = """
## Step 7. Train (resumable queue or Drive job worker)

The queue skips `done` runs, resumes `interrupted` runs from the last checkpoint, and starts `pending`
runs. Checkpoints and `status.json` heartbeats sync atomically to `ARTIFACT_ROOT` every epoch. Create
`<DRIVE_PATH>/control/PAUSE` or `STOP` from your laptop to stop cleanly at epoch end or between runs.
If `RUN_DRIVE_JOBS = True`, Colab instead polls `<DRIVE_PATH>/jobs/pending/*.json` and updates
`<DRIVE_PATH>/status/runner.json`.
"""

STEP7_CODE = """
from leafbot.data.colab import resolve_sweep, run_drive_jobs, run_training  # noqa: E402
from leafbot.train.colab_gate import enforce_training_gate  # noqa: E402

gate_info = enforce_training_gate(ARTIFACT_ROOT)
print("Training gate OK:", gate_info)
SWEEP_PATH = resolve_sweep(
    SWEEP,
    artifact_root=ARTIFACT_ROOT,
    repo_dir=REPO,
    demo=DEMO_SYNTHETIC,
    device="0",
    dataset_version=DATASET_VERSION,
)
"""

STEP7_RUN = """
train_info = (
    run_drive_jobs(ARTIFACT_ROOT, repo_root=REPO, stop_when_idle=True)
    if RUN_DRIVE_JOBS
    else run_training(
        SWEEP_PATH,
        artifact_root=ARTIFACT_ROOT,
        dataset_version=DATASET_VERSION,
        data_yaml=data_info["local_data_yaml"],
        coco_val=data_info["local_coco_val"],
        images_root=data_info["local_images"],
        max_hours=MAX_HOURS,
        heartbeat_interval_s=HEARTBEAT_SECONDS,
        check_control_files=True,
    )
)
"""

STEP8_MD = """
## Step 8. Evaluate on val only, compare, leaderboard

Every finished run is evaluated on the **val** split (never test). The leaderboard and the comparison are
written to `ARTIFACT_ROOT/reports/` and displayed.
"""

STEP8_CODE = """
from leafbot.data.colab import evaluate_and_compare  # noqa: E402

eval_info = evaluate_and_compare(
    SWEEP_PATH,
    artifact_root=ARTIFACT_ROOT,
    dataset_version=DATASET_VERSION,
    coco_val=data_info["local_coco_val"],
    images_root=data_info["local_images"],
)
"""

STEP9_MD = """
## Step 9. Register and export

Finished runs get an ONNX export and an entry in `registry/models.yaml` (the laptop loads models only from
that registry).
"""

STEP9_CODE = """
from leafbot.data.colab import register_runs  # noqa: E402

registered_ids = register_runs(SWEEP_PATH, artifact_root=ARTIFACT_ROOT, dataset_version=DATASET_VERSION)
print("Registered:", registered_ids)
"""

STEP10_MD = """
## Step 10. Download the results

The zip has the reports, leaderboard, metrics, EDA outputs, the registry, ONNX models, and calibrators. It
never contains raw data, images, or checkpoints (`.pt`).
"""

STEP10_CODE = """
from leafbot.data.colab import offer_download, results_zip  # noqa: E402

bundle = results_zip(ARTIFACT_ROOT, f"{CONTENT}/leafbot_results.zip")
print(bundle)
offer_download(bundle["zip"], off_colab=OFF_COLAB)
"""


def _eda_call(name: str, indent: str = "") -> str:
    """The notebook call for one dataset section (multi-line, so every line stays short)."""
    return (
        f"{indent}show_eda_for_dataset(\n"
        f"{indent}    {name!r},\n"
        f"{indent}    artifact_root=ARTIFACT_ROOT,\n"
        f"{indent}    cards_dir=CARDS_DIR,\n"
        f"{indent}    grid_samples=12,\n"
        f"{indent}    seed=SEED,\n"
        f"{indent})\n"
    )


def _eda_section(name: str) -> list[dict[str, Any]]:
    return [_md(f"### 4. {name}"), _code(_eda_call(name))]


def _demo_section(name: str) -> list[dict[str, Any]]:
    return [
        _md(f"### 4. DEMO: {name} (synthetic, generated in Step 3)"),
        _code("if DEMO_SYNTHETIC:\n" + _eda_call(name, indent="    ")),
    ]


DEMO_NAMES: tuple[str, ...] = ("demo_low_320x240", "demo_mid_640x480", "demo_high_1280x960")


def build_notebook(cards_dir: str | Path) -> dict[str, Any]:
    """Return the nbformat 4.5 notebook dict for the cards in `cards_dir`."""
    names = list_card_names(cards_dir)
    cells: list[dict[str, Any]] = [
        _md(INTRO),
        _md(STEP0_MD),
        _code(STEP0_CODE),
        _code(STEP0_GPU_CODE),
    ]
    cells += [_md(STEP1_MD), _code(STEP1_CODE), _code(STEP1_PIP), _code(STEP1_CHECK)]
    cells += [_md(STEP2_MD), _code(STEP2_CODE)]
    cells += [
        _md(STEP3_MD + dataset_table_markdown(cards_dir)),
        _code(STEP3_DEMO_CODE),
        _code(STEP3_DRIVE_CODE),
    ]
    for name in names:
        cells.append(
            _code(
                "from leafbot.data.colab import (  # noqa: E402\n"
                "    locate_dataset,\n"
                "    print_locate_result,\n"
                ")\n\n"
                "print_locate_result(\n"
                "    locate_dataset(\n"
                f"        {name!r},\n"
                "        upload_dir=UPLOAD_DIR,\n"
                "        artifact_root=ARTIFACT_ROOT,\n"
                "        cards_dir=CARDS_DIR,\n"
                '        drive_dir=f"{DRIVE_PATH}/data_zips",\n'
                "    )\n"
                ")\n"
            )
        )
    cells.append(_md(STEP4_MD))
    cells.append(
        _code("from leafbot.data.colab import show_eda_for_dataset, summarize_eda  # noqa: E402")
    )
    for name in names:
        cells += _eda_section(name)
    cells.append(_md("### 4. DEMO sections (synthetic datasets, shown only in DEMO mode)"))
    for name in DEMO_NAMES:
        cells += _demo_section(name)
    cells += [
        _code('summary_path = summarize_eda(ARTIFACT_ROOT)\nprint("Summary:", summary_path)\n'),
        _md(STEP4_SUMMARY_MD),
        _md(STEP5_MD),
        _code(
            """
from leafbot.data.colab import prepare_training_data, training_dataset_names  # noqa: E402

training_names = training_dataset_names(CARDS_DIR, ARTIFACT_ROOT, DEMO_SYNTHETIC)
print("Datasets used for training:", training_names)
data_info = prepare_training_data(
    ARTIFACT_ROOT,
    dataset_version=DATASET_VERSION,
    names=training_names,
    local_root=LOCAL_DATA,
    seed=SEED,
)
print({k: v for k, v in data_info.items() if k != "missing"})
print("Missing and skipped:", data_info["missing"])
"""
        ),
        _md(STEP6_MD),
        _code(STEP6_CODE),
        _md(STEP7_MD),
        _code(STEP7_CODE),
        _code(STEP7_RUN),
        _md(STEP8_MD),
        _code(STEP8_CODE),
        _md(STEP9_MD),
        _code(STEP9_CODE),
        _md(STEP10_MD),
        _code(STEP10_CODE),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": NOTEBOOK_NAME, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render_notebook_text(cards_dir: str | Path) -> str:
    """The notebook JSON as committed: the generator output formatted by `ruff format` (the same
    formatter as the rest of the repository). Without ruff the unformatted JSON is returned."""
    raw = json.dumps(build_notebook(cards_dir), indent=1, ensure_ascii=False) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--stdin-filename", NOTEBOOK_NAME, "-"],
            input=raw.encode("utf-8"),
            capture_output=True,
            check=False,
        )
    except OSError:
        return raw
    if proc.returncode != 0:
        return raw
    return proc.stdout.decode("utf-8")


def write_notebook(cards_dir: str | Path, out: str | Path) -> Path:
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_notebook_text(cards_dir), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Colab notebook from the dataset cards."
    )
    parser.add_argument(
        "--cards", type=Path, default=Path(__file__).resolve().parents[2] / "datasets"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(write_notebook(args.cards, args.out))


if __name__ == "__main__":
    main()
