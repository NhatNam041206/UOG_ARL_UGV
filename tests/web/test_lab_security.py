"""Web Lab security: path traversal, upload limits, file names, same-origin (AC-LAB-09/10).

Attack strings are sent through the real API; the assertions check both the HTTP status and
that nothing was written outside the Lab root.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leafbot.web import app as web_app
from leafbot.web.api import lab_routes
from leafbot.web.app import create_app

VALID_CONFIG = {"detector": {"type": "dummy"}, "mode": "realtime"}
TRAVERSAL_IDS = [
    "..%2F..%2Fetc",
    "..%5C..%5Cwindows",
    "%2e%2e",
    "a%00b",
    "C%3A%5Cx",
    "UPPER",
    "-leading",
]


@pytest.fixture()
def client(tmp_path: Path):  # type: ignore[no-untyped-def]
    app = create_app(artifact_root=tmp_path / "artifacts", lab_root=tmp_path / "lab")
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("bad", TRAVERSAL_IDS)
def test_path_like_profile_ids_are_refused(client: TestClient, bad: str) -> None:
    resp = client.get(f"/api/lab/profiles/{bad}")
    assert resp.status_code in {400, 404}
    assert resp.status_code != 200
    put = client.put(f"/api/lab/profiles/{bad}", json={"base_version": "x", "notes": "n"})
    assert put.status_code in {400, 404}


@pytest.mark.parametrize("bad", TRAVERSAL_IDS)
def test_path_like_clip_ids_are_refused(client: TestClient, bad: str) -> None:
    assert client.get(f"/api/lab/clips/{bad}").status_code in {400, 404}
    assert client.get(f"/api/lab/clips/{bad}/download").status_code in {400, 404}
    assert client.post(f"/api/lab/clips/{bad}/negatives/export").status_code in {400, 404}


def test_trash_id_and_default_profile_id_cannot_escape(client: TestClient, tmp_path: Path) -> None:
    profile_trash = client.post("/api/lab/profiles/trash/..%2F..%2Fsecret--20260101T000000/restore")
    clip_trash = client.post("/api/lab/clips/trash/..%2Fsecret--20260101T000000/restore")
    assert profile_trash.status_code in {400, 404}
    assert clip_trash.status_code in {400, 404}
    assert client.post("/api/lab/profiles/default", json={"id": "../../x"}).status_code == 400
    assert not (tmp_path / "secret.yaml").exists()


def test_run_artifact_names_are_whitelisted(client: TestClient) -> None:
    resp = client.get("/api/lab/clips/whatever/runs/run-x/secret.txt")
    assert resp.status_code == 404


def test_profile_import_uses_name_only_and_never_the_path(
    client: TestClient, tmp_path: Path
) -> None:
    body = b"detector:\n  type: dummy\nmode: realtime\n"
    resp = client.post(
        "/api/lab/profiles/import",
        files={"file": ("../../escape.yaml", body, "application/x-yaml")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["id"] == "escape"
    assert not (tmp_path / "escape.yaml").exists()
    written = sorted(p.name for p in (tmp_path / "lab" / "profiles").iterdir())
    assert written == ["escape.yaml"]


def test_upload_with_unsupported_type_is_refused(client: TestClient, tmp_path: Path) -> None:
    resp = client.post(
        "/api/lab/clips/upload",
        files={"file": ("../evil.exe", b"MZ....", "application/octet-stream")},
    )
    assert resp.status_code == 415
    assert not (tmp_path / "evil.exe").exists()
    assert not any((tmp_path / "lab" / "clips").glob("*.part"))


def test_upload_that_is_not_a_video_is_refused_and_cleaned_up(
    client: TestClient, tmp_path: Path
) -> None:
    resp = client.post(
        "/api/lab/clips/upload",
        files={"file": ("fake.mp4", b"not really a video" * 10, "video/mp4")},
    )
    assert resp.status_code == 415
    clips_dir = tmp_path / "lab" / "clips"
    assert [p.name for p in (clips_dir / ".incoming").glob("*")] == []
    assert not any(p.is_dir() and p.name != ".incoming" for p in clips_dir.iterdir())


def test_upload_size_limit_returns_413(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab_routes, "MAX_UPLOAD_BYTES", 1024)
    resp = client.post(
        "/api/lab/clips/upload",
        files={"file": ("big.mp4", b"0" * 4096, "video/mp4")},
    )
    assert resp.status_code == 413


def test_clip_names_are_validated(client: TestClient) -> None:
    resp = client.post("/api/lab/profiles", json={"name": "bad\x07name", "config": VALID_CONFIG})
    assert resp.status_code == 422
    assert (
        client.post("/api/lab/profiles", json={"name": "", "config": VALID_CONFIG}).status_code
        == 422
    )


def test_state_change_from_another_origin_is_refused(client: TestClient) -> None:
    """AC-LAB-10: a foreign Origin or cross-site fetch is refused for Lab state changes."""
    body = {"name": "Origin test", "config": VALID_CONFIG}
    foreign = client.post("/api/lab/profiles", json=body, headers={"Origin": "http://evil.example"})
    assert foreign.status_code == 403
    cross_site = client.post(
        "/api/lab/profiles", json=body, headers={"Sec-Fetch-Site": "cross-site"}
    )
    assert cross_site.status_code == 403
    same = client.post("/api/lab/profiles", json=body, headers={"Origin": "http://testserver"})
    assert same.status_code == 200
    # Reads are not state changes and stay open.
    assert (
        client.get("/api/lab/profiles", headers={"Origin": "http://evil.example"}).status_code
        == 200
    )


def test_existing_api_is_not_affected_by_the_lab_origin_check(client: TestClient) -> None:
    """Default behaviour unchanged (AC-LAB-07): only /api/lab/* carries the new check."""
    resp = client.post("/api/live/stop", headers={"Origin": "http://evil.example"})
    assert resp.status_code == 200


def test_app_module_exposes_lab_page() -> None:
    assert "lab" in web_app.PAGES
