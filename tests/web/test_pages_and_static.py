"""Tests verifying all 6 HTML pages, static asset resolution, and JS syntax via Node (P8.2)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from leafbot.web.app import PAGES, STATIC_DIR, create_app

_ASSET_RE = re.compile(r'(?:src|href)="(/static/[^"]+)"')


def test_all_pages_render_and_static_assets_resolve(tmp_path: Path) -> None:
    """Every web page serves HTML (200) and every referenced /static/* asset resolves (200)."""
    app = create_app(artifact_root=tmp_path / "artifacts")
    with TestClient(app) as client:
        # Root redirects to /live
        root_r = client.get("/", follow_redirects=False)
        assert root_r.status_code == 307
        assert root_r.headers["location"] == "/live"

        referenced_assets: set[str] = set()
        for page in PAGES:
            resp = client.get(f"/{page}")
            assert resp.status_code == 200, f"Page /{page} returned {resp.status_code}"
            assert "text/html" in resp.headers["content-type"]
            assert "<html" in resp.text.lower()
            for asset in _ASSET_RE.findall(resp.text):
                referenced_assets.add(asset)

        assert referenced_assets, "Expected pages to reference /static/* CSS and JS assets"
        for asset_url in sorted(referenced_assets):
            asset_r = client.get(asset_url)
            assert asset_r.status_code == 200, (
                f"Static asset {asset_url} failed: {asset_r.status_code}"
            )
            assert len(asset_r.content) > 0


def test_all_javascript_files_have_valid_syntax() -> None:
    """Verify every JS file under leafbot/web/static/ passes `node --check`."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js expected on PATH to syntax-check frontend JS files."
    js_files = sorted(STATIC_DIR.glob("*.js"))
    assert len(js_files) >= 7
    for js_file in js_files:
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"JS syntax error in {js_file.name}: {proc.stderr}"
