"""Notebook tests: nbformat, thin code cells (AST), resolvable imports, real CLI and extras,
and the committed notebook equals the generator output for the dataset cards."""

from __future__ import annotations

import ast
import importlib
import json
import re
import tomllib
from pathlib import Path

from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data.colab import list_card_names
from leafbot.data.colab_notebook import (
    NOTEBOOK_NAME,
    render_notebook_text,
)

REPO = Path(__file__).resolve().parents[2]
NB_PATH = REPO / "notebooks" / NOTEBOOK_NAME
CARDS = REPO / "datasets"


def _nb() -> dict:
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def _code_sources(nb: dict) -> list[str]:
    out = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
            out.append("".join(lines))
    return out


def test_committed_notebook_equals_generator_output() -> None:
    assert NB_PATH.is_file()
    assert NB_PATH.read_text(encoding="utf-8") == render_notebook_text(CARDS), (
        "notebook is stale: run python -m leafbot.data.colab_notebook --out notebooks/"
        + NOTEBOOK_NAME
    )


def _called_with_first_arg(sources: str, func: str) -> set[str]:
    """Names passed as the first positional argument to calls of `func` (layout independent)."""
    found: set[str] = set()
    tree = ast.parse(sources)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == func
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            found.add(str(node.args[0].value))
    return found


def test_notebook_is_valid_nbformat_4() -> None:
    nb = _nb()
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 2
    assert isinstance(nb["cells"], list) and len(nb["cells"]) > 30
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert "outputs" in cell and "execution_count" in cell


def test_code_cells_have_no_loops_functions_or_classes() -> None:
    for src in _code_sources(_nb()):
        if not src.strip():
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            assert not isinstance(
                node, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ), f"logic in a notebook cell: {type(node).__name__}\n{src}"


def test_every_leafbot_import_in_a_cell_exists() -> None:
    missing = []
    for src in _code_sources(_nb()):
        if not src.strip():
            continue
        for node in ast.walk(ast.parse(src)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("leafbot")
            ):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if not hasattr(module, alias.name):
                        missing.append(f"{node.module}.{alias.name}")
    assert not missing, missing


def test_every_card_has_an_upload_cell_and_an_eda_section() -> None:
    sources = "\n".join(_code_sources(_nb()))
    md = "\n".join("".join(c["source"]) for c in _nb()["cells"] if c["cell_type"] == "markdown")
    uploads = _called_with_first_arg(sources, "locate_dataset")
    eda = _called_with_first_arg(sources, "show_eda_for_dataset")
    for name in list_card_names(CARDS):
        assert name in uploads, f"no upload cell for {name}"
        assert name in eda, f"no EDA section for {name}"
        assert f"### 4. {name}" in md
    assert "leaf_local" in list_card_names(CARDS)


def test_notebook_steps_are_present_in_order() -> None:
    md = [("".join(c["source"])) for c in _nb()["cells"] if c["cell_type"] == "markdown"]
    heads = [
        "Step 0.",
        "Step 1.",
        "Step 2.",
        "Step 3.",
        "Step 4.",
        "Step 5.",
        "Step 6.",
        "Step 7.",
        "Step 8.",
        "Step 9.",
        "Step 10.",
    ]
    positions = []
    for head in heads:
        hits = [i for i, text in enumerate(md) if f"## {head}" in text]
        assert hits, f"missing section {head}"
        positions.append(hits[0])
    assert positions == sorted(positions)


def test_settings_form_fields_and_switches_exist() -> None:
    sources = "\n".join(_code_sources(_nb()))
    for token in (
        "USE_DRIVE",
        "DRIVE_PATH",
        "DATASET_VERSION",
        "SWEEP",
        "MAX_HOURS",
        "SEED",
        "DEMO_SYNTHETIC",
        "OFF_COLAB",
        "ARTIFACT_ROOT",
    ):
        assert token in sources, token
    assert "# @param" in sources


def test_cli_commands_and_extras_used_by_the_notebook_exist() -> None:
    runner = CliRunner()
    smoke_help = runner.invoke(app, ["smoke", "--help"])
    assert smoke_help.exit_code == 0 and "--level" in smoke_help.output
    data_help = runner.invoke(app, ["data", "eda", "--help"])
    assert data_help.exit_code == 0
    code = "\n".join(_code_sources(_nb()))
    assert "install_package(" in code, "the install cell must call the package install function"
    assert '"constraints_colab.txt"' in code and "record_path=" in code
    from leafbot.data.colab import COLAB_INSTALL_EXTRAS

    extras_declared = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["optional-dependencies"]
    assert {"train", "web"} <= set(extras_declared)
    assert COLAB_INSTALL_EXTRAS == ".[train,web]"


def test_every_sweep_offered_by_the_notebook_exists_and_defaults_to_first_run() -> None:
    sweep_line = next(
        line for line in "\n".join(_code_sources(_nb())).split("\n") if line.startswith("SWEEP = ")
    )
    assert sweep_line.startswith('SWEEP = "s0_first_run"')
    names = re.findall(r'"([a-z0-9_]+)"', sweep_line.split("#", 1)[1])
    assert names[0] == "s0_first_run" and "s1_models_tier1" in names
    for name in names:
        if name == "demo_tiny":
            continue  # generated in DEMO mode only
        path = REPO / "configs" / "sweeps" / f"{name}.yaml"
        assert path.is_file(), f"sweep offered by the notebook is missing: {path}"
    markdown = "\n".join(
        "".join(c["source"]) for c in _nb()["cells"] if c["cell_type"] == "markdown"
    )
    assert "s0_first_run" in markdown and "s1_models_tier1" in markdown
