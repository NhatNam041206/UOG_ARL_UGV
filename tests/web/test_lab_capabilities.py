"""Web Lab capability registry and parameter schemas generated from Pydantic (AC-LAB-01/02)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leafbot.confidence.leafness_guard import LeafnessGuardConfig
from leafbot.core.config import ConfidenceConfig, CropsConfig, PostprocessConfig
from leafbot.web.app import create_app
from leafbot.web.services.lab_schema import build_capabilities, params_from_model


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(artifact_root=tmp_path / "artifacts", lab_root=tmp_path / "lab")
    return TestClient(app)


def _by_id(caps: dict) -> dict[str, dict]:
    return {m["id"]: m for m in caps["modules"]}


def test_capabilities_endpoint_lists_every_pipeline_stage(client: TestClient) -> None:
    resp = client.get("/api/lab/capabilities")
    assert resp.status_code == 200
    modules = _by_id(resp.json())
    for stage in (
        "level",
        "source",
        "preprocess",
        "roi",
        "detector",
        "postprocess",
        "tracker",
        "confidence",
        "guard",
        "classifier",
        "segmenter",
        "health",
        "schedule",
        "crops",
        "sinks",
    ):
        assert stage in modules, f"stage {stage} missing from capabilities"
        assert modules[stage]["status"] == "built"
    assert "onnx_species" in modules["classifier"]["choices"]
    assert "onnx_unet_box" in modules["segmenter"]["choices"]
    assert "onnx_disease" in modules["health"]["choices"]


def test_toggleable_modules_are_the_ones_with_an_enabled_flag() -> None:
    modules = _by_id(build_capabilities())
    assert modules["guard"]["toggleable"] is True
    assert modules["guard"]["enabled"] is False  # PipelineConfig default
    assert modules["tracker"]["toggleable"] is True
    for fixed in ("roi", "detector", "postprocess", "confidence", "crops"):
        assert modules[fixed]["toggleable"] is False


def test_planned_modules_are_greyed_with_a_reason() -> None:
    modules = _by_id(build_capabilities())
    for planned in ("lesion_severity",):
        assert modules[planned]["kind"] == "planned"
        assert modules[planned]["status"] == "not_built"
        assert modules[planned]["reason"]
        assert modules[planned]["toggleable"] is False
        assert modules[planned]["choosable"] is False


def test_guard_parameters_match_the_pydantic_model() -> None:
    modules = _by_id(build_capabilities())
    rows = {r["name"]: r for r in modules["guard"]["params_by_choice"]["leafness"]}
    expected = set(LeafnessGuardConfig.model_fields) - {"type", "enabled"}
    assert set(rows) == expected
    tau = rows["tau_reject"]
    assert tau["type"] == "number"
    assert tau["minimum"] == 0.0 and tau["maximum"] == 1.0
    assert tau["default"] == LeafnessGuardConfig.model_fields["tau_reject"].default
    assert rows["use_temporal"]["type"] == "boolean"
    assert rows["use_temporal"]["help"]  # help text comes from the model field description
    assert rows["min_hits"]["type"] == "integer"


@pytest.mark.parametrize(
    "model_cls",
    [PostprocessConfig, ConfidenceConfig, CropsConfig],
)
def test_fixed_stage_parameters_cover_every_field(model_cls: type) -> None:
    rows = {r["name"] for r in params_from_model(model_cls)}
    assert rows == set(model_cls.model_fields)


def test_capabilities_schema_has_no_hard_coded_parameter_list() -> None:
    """Adding a field to a Pydantic model must show up without touching the Lab code."""
    rows = params_from_model(PostprocessConfig)
    assert all(row["name"] in PostprocessConfig.model_fields for row in rows)
