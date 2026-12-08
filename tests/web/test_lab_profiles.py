"""Profile CRUD, trash/undo, import/export, diff and invalid configs (AC-LAB-03/04/05)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from leafbot.core.config import PipelineConfig, config_hash
from leafbot.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_STEMS = sorted(p.stem for p in (REPO_ROOT / "configs" / "pipeline").glob("*.yaml"))


def load_yaml_dict(config: dict[str, Any]) -> dict[str, Any]:
    """Re-validate a stored config dump and return its canonical dump again."""
    return PipelineConfig.model_validate(config).model_dump(mode="json")


def _sample_config() -> dict[str, Any]:
    return {
        "source": {"type": "camera", "device": 0},
        "detector": {"type": "classical_exg"},
        "tracker": {"type": "bytetrack", "enabled": True},
        "guard": {
            "type": "leafness",
            "enabled": True,
            "tau_reject": 0.2,
            "tau_accept": 0.5,
            "min_hits": 3,
        },
        "confidence": {"accept_threshold": 0.6},
        "mode": "realtime",
    }


@pytest.fixture()
def env(tmp_path: Path):  # type: ignore[no-untyped-def]
    app = create_app(artifact_root=tmp_path / "artifacts", lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        yield client, tmp_path / "lab"


def _create(client: TestClient, name: str = "Field A", config: dict | None = None) -> dict:
    resp = client.post(
        "/api/lab/profiles",
        json={"name": name, "notes": "n", "tags": ["field"], "config": config or _sample_config()},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_builtin_profiles_are_listed_read_only(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    rows = client.get("/api/lab/profiles").json()["profiles"]
    builtin = [r for r in rows if r["builtin"]]
    assert sorted(r["id"] for r in builtin) == [f"builtin:{s}" for s in BUILTIN_STEMS]
    for row in builtin:
        assert (
            client.put(
                f"/api/lab/profiles/{row['id']}", json={"base_version": row["version"], "name": "x"}
            ).status_code
            == 403
        )
        assert client.delete(f"/api/lab/profiles/{row['id']}?confirm=true").status_code == 403


@pytest.mark.parametrize("stem", BUILTIN_STEMS)
def test_builtin_round_trip_is_lossless_through_a_user_profile(env, stem: str) -> None:  # type: ignore[no-untyped-def]
    """AC-LAB-03: copy a built-in config into a user profile and read it back unchanged."""
    client, _ = env
    builtin = client.get(f"/api/lab/profiles/builtin:{stem}").json()
    if not builtin["valid"]:
        pytest.skip(f"built-in {stem} does not validate: {builtin['error']}")
    created = _create(client, name=f"copy {stem}", config=builtin["config"])
    loaded = client.get(f"/api/lab/profiles/{created['id']}").json()
    assert config_hash(loaded["config"]) == config_hash(builtin["config"])
    # The stored dump must also be a fixed point: validating it again changes nothing.
    assert config_hash(load_yaml_dict(loaded["config"])) == config_hash(loaded["config"])


def test_create_read_update_with_version_check(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    created = _create(client)
    pid = created["id"]
    assert pid == "field-a"
    assert created["config"]["guard"]["tau_reject"] == 0.2

    version = created["version"]
    resp = client.put(
        f"/api/lab/profiles/{pid}",
        json={"base_version": "stale", "notes": "x"},
    )
    assert resp.status_code == 409

    resp = client.put(
        f"/api/lab/profiles/{pid}",
        json={"base_version": version, "name": "Field A renamed", "notes": "updated"},
    )
    assert resp.status_code == 200, resp.text
    updated = resp.json()
    assert updated["name"] == "Field A renamed"
    assert updated["notes"] == "updated"
    assert updated["version"] != version
    assert updated["id"] == pid  # rename does not change the id


def test_invalid_config_is_rejected_with_validator_message(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    created = _create(client)
    bad_threshold = copy.deepcopy(_sample_config())
    bad_threshold["guard"]["tau_reject"] = 0.9
    bad_threshold["guard"]["tau_accept"] = 0.1
    resp = client.put(
        f"/api/lab/profiles/{created['id']}",
        json={"base_version": created["version"], "config": bad_threshold},
    )
    assert resp.status_code == 422
    assert "tau_reject" in resp.json()["detail"]

    unknown_key = copy.deepcopy(_sample_config())
    unknown_key["guard"]["tau_rejct"] = 0.2
    resp = client.post("/api/lab/profiles", json={"name": "typo", "config": unknown_key})
    assert resp.status_code == 422
    assert "tau_rejct" in resp.json()["detail"]

    unknown_plugin = copy.deepcopy(_sample_config())
    unknown_plugin["detector"] = {"type": "no_such_detector"}
    resp = client.post("/api/lab/profiles", json={"name": "bad", "config": unknown_plugin})
    assert resp.status_code == 422
    assert "no_such_detector" in resp.json()["detail"]

    not_a_mapping = client.post("/api/lab/profiles", json={"name": "bad", "config": []})
    assert not_a_mapping.status_code == 422


def test_delete_needs_confirm_then_trash_and_undo_is_byte_identical(env) -> None:  # type: ignore[no-untyped-def]
    client, lab_root = env
    created = _create(client, name="To delete")
    pid = created["id"]
    path = lab_root / "profiles" / f"{pid}.yaml"
    before = path.read_bytes()

    assert client.delete(f"/api/lab/profiles/{pid}").status_code == 400
    assert path.is_file()

    resp = client.delete(f"/api/lab/profiles/{pid}?confirm=true")
    assert resp.status_code == 200
    trash_id = resp.json()["trash_id"]
    assert not path.exists()
    assert client.get(f"/api/lab/profiles/{pid}").status_code == 404
    assert [t["trash_id"] for t in client.get("/api/lab/profiles/trash").json()["trash"]] == [
        trash_id
    ]

    restored = client.post(f"/api/lab/profiles/trash/{trash_id}/restore")
    assert restored.status_code == 200, restored.text
    assert path.read_bytes() == before


def test_export_then_import_is_lossless(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    created = _create(client, name="Exportable")
    exported = client.get(f"/api/lab/profiles/{created['id']}/export")
    assert exported.status_code == 200
    assert "attachment" in exported.headers["content-disposition"]
    assert yaml.safe_load(exported.text)["config"] == created["config"]

    imported = client.post(
        "/api/lab/profiles/import",
        files={"file": ("exportable.yaml", exported.content, "application/x-yaml")},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["id"] != created["id"]  # id is made unique
    assert config_hash(imported.json()["config"]) == config_hash(created["config"])


def test_import_refuses_invalid_and_oversize_files(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    bad_yaml = client.post(
        "/api/lab/profiles/import",
        files={"file": ("bad.yaml", b"guard: [unclosed", "application/x-yaml")},
    )
    assert bad_yaml.status_code == 422

    invalid_cfg = client.post(
        "/api/lab/profiles/import",
        files={
            "file": (
                "invalid.yaml",
                b"config:\n  detector:\n    type: no_such_detector\n",
                "application/x-yaml",
            )
        },
    )
    assert invalid_cfg.status_code == 422

    oversize = client.post(
        "/api/lab/profiles/import",
        files={"file": ("big.yaml", b"# " + b"x" * (300 * 1024), "application/x-yaml")},
    )
    assert oversize.status_code == 413

    bomb = client.post(
        "/api/lab/profiles/import",
        files={"file": ("bomb.yaml", b"a: &x [1]\nb: " + b"*x " * 80, "application/x-yaml")},
    )
    assert bomb.status_code == 422


def test_diff_reports_changed_paths(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    first = _create(client, name="Diff A")
    other = copy.deepcopy(_sample_config())
    other["guard"]["min_hits"] = 5
    other["confidence"]["accept_threshold"] = 0.7
    second = _create(client, name="Diff B", config=other)
    resp = client.get(f"/api/lab/profiles/diff?a={first['id']}&b={second['id']}")
    assert resp.status_code == 200
    paths = {row["path"]: row for row in resp.json()["changes"]}
    assert paths["guard.min_hits"]["a"] == 3 and paths["guard.min_hits"]["b"] == 5
    assert "confidence.accept_threshold" in paths
    assert resp.json()["identical"] is False

    same = client.get(f"/api/lab/profiles/diff?a={first['id']}&b={first['id']}").json()
    assert same["identical"] is True


def test_duplicate_and_startup_default(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    created = _create(client, name="Base")
    dup = client.post(f"/api/lab/profiles/{created['id']}/duplicate")
    assert dup.status_code == 200
    assert dup.json()["parent"] == created["id"]
    assert dup.json()["config"] == created["config"]

    assert client.get("/api/lab/profiles").json()["default_id"] is None
    assert client.post("/api/lab/profiles/default", json={"id": created["id"]}).status_code == 200
    assert client.get("/api/lab/profiles").json()["default_id"] == created["id"]
    assert client.post("/api/lab/profiles/default", json={"id": "missing"}).status_code == 404


def test_search_filters_by_name_and_tag(env) -> None:  # type: ignore[no-untyped-def]
    client, _ = env
    _create(client, name="Orchard morning")
    rows = client.get("/api/lab/profiles?q=orchard").json()["profiles"]
    assert [r["name"] for r in rows if not r["builtin"]] == ["Orchard morning"]
    rows_tag = client.get("/api/lab/profiles?q=field").json()["profiles"]
    assert any(r["name"] == "Orchard morning" for r in rows_tag)
