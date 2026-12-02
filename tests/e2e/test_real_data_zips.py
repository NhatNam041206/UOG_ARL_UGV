"""Real-archive integration: extract the three zips to a temp artifact root, run the Colab glue.

Runs only when LEAFBOT_REAL_DATA_ZIPS points at the folder holding bracot.zip, rocole.zip
and plantdoc.zip (see conftest.py). Nothing is written inside the repository: extraction goes
to pytest's tmp_path. The expected counts are the counts this pipeline produced on the real
archives (see the phase report).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from leafbot.data import colab as colab_mod

pytestmark = pytest.mark.real_data

CARDS = Path(__file__).resolve().parents[2] / "datasets"
ZIPS_ENV = "LEAFBOT_REAL_DATA_ZIPS"


@pytest.fixture(scope="module")
def zips_dir() -> Path:
    value = os.environ.get(ZIPS_ENV)
    if not value:
        pytest.fail(f"{ZIPS_ENV} is not set; this test needs the real archives")
    path = Path(value)
    for name in ("bracot.zip", "rocole.zip", "plantdoc.zip"):
        if not (path / name).is_file():
            pytest.fail(f"missing {path / name}")
    return path


def test_real_archives_convert_with_expected_counts(zips_dir: Path, tmp_path: Path) -> None:
    art = tmp_path / "art"
    upload = zips_dir
    results: dict[str, dict] = {}
    for name in ("bracot", "rocole", "plantdoc"):
        located = colab_mod.locate_dataset(
            name, upload_dir=upload, artifact_root=art, cards_dir=CARDS
        )
        assert located["status"] in {"extracted", "already_extracted"}, located
        results[name] = colab_mod.convert_to_canonical(name, artifact_root=art, cards_dir=CARDS)

    assert results["bracot"]["status"] == "converted", results["bracot"]
    assert (results["bracot"]["images"], results["bracot"]["boxes"]) == (300, 1662)
    assert results["bracot"]["dropped_objects"] == 0

    assert results["rocole"]["status"] == "converted", results["rocole"]
    assert (results["rocole"]["images"], results["rocole"]["boxes"]) == (1560, 1560)

    assert results["plantdoc"]["status"] == "converted", results["plantdoc"]
    assert (results["plantdoc"]["images"], results["plantdoc"]["boxes"]) == (2593, 8921)
    assert results["plantdoc"]["dropped_objects"] == 0

    report = json.loads(
        (art / "data" / "canonical" / "plantdoc" / "conversion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert {p["split_folder"] for p in report["inputs"]} == {"train", "test"}
