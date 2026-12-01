"""Unit tests for P2.1 dataset cards and resumable downloader (local file:// & temp HTTP)."""

from __future__ import annotations

import functools
import http.server
import threading
import zipfile
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data._io import sha256_file, verify_sha256sums
from leafbot.data.download import (
    download_dataset,
    list_dataset_cards,
    load_dataset_card,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


class _RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal local HTTP handler supporting `Range: bytes=<start>-` (206 Partial Content)."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        range_header = self.headers.get("Range")
        if not range_header or not range_header.startswith("bytes="):
            super().do_GET()
            return

        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "Not Found")
            return

        data = path.read_bytes()
        start_str = range_header.replace("bytes=", "").split("-", 1)[0]
        start = int(start_str)
        if start >= len(data):
            self.send_error(416, "Requested Range Not Satisfiable")
            return

        chunk = data[start:]
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


def _make_sample_zip(path: Path, payload: bytes) -> str:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("readme.txt", payload)
    return sha256_file(path)


def test_all_repo_dataset_cards_valid() -> None:
    """Every YAML dataset card in `datasets/` must validate strictly and cover groups A-D."""
    cards = list_dataset_cards(REPO_ROOT / "datasets")
    names = {c.name for c in cards}
    expected = {
        "fieldplant",
        "plantdoc",
        "rocole",
        "bracot",
        "phenobench",
        "growliflower",
        "releaf",
        "cvppp_lsc",
        "komatsuna",
        "openimages_negatives",
        "acer_nigrum",
        "bracol",
    }
    assert expected <= names
    groups = {c.group for c in cards}
    assert {"A", "B", "C", "D"} <= groups


def test_no_repo_card_has_unverified_non_null_url() -> None:
    """RV01-001: No dataset card in `datasets/` may carry a non-null URL unless status=verified."""
    cards = list_dataset_cards(REPO_ROOT / "datasets")
    assert cards
    for card in cards:
        for spec in card.files:
            if spec.url is not None:
                assert spec.url_status == "verified", (
                    f"Card {card.name!r} file {spec.filename!r} has non-null URL "
                    f"with url_status={spec.url_status!r}"
                )
        if card.manual_download:
            assert card.manual_instructions.strip(), (
                f"Manual card {card.name!r} must include manual_instructions"
            )


def test_download_refuses_unverified_url_unless_allowed(tmp_path: Path) -> None:
    """RV01-001: `download_dataset` refuses unverified URLs unless `--allow-unverified` is set."""
    src_zip = tmp_path / "upstream" / "unverified.zip"
    src_zip.parent.mkdir(parents=True)
    expected_sha = _make_sample_zip(src_zip, b"unverified-fixture" * 50)

    card_path = tmp_path / "unverified_card.yaml"
    card_path.write_text(
        yaml.safe_dump(
            {
                "name": "unverified_leaf",
                "group": "A",
                "task": "T1",
                "format": "coco",
                "license": "CC BY 4.0",
                "version": "1.0",
                "homepage": None,
                "files": [
                    {
                        "filename": "unverified.zip",
                        "url": src_zip.resolve().as_uri(),
                        "url_status": "unverified",
                        "sha256": expected_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    drive_dir = tmp_path / "drive"
    with pytest.raises(ValueError, match="unverified"):
        download_dataset(card_path, artifact_root=drive_dir)

    # CLI also refuses without --allow-unverified
    res_denied = runner.invoke(
        app,
        ["data", "download", str(card_path), "--artifact-root", str(drive_dir)],
    )
    assert res_denied.exit_code != 0
    assert "unverified" in res_denied.output.lower()

    # CLI succeeds when --allow-unverified is explicitly passed
    res_allowed = runner.invoke(
        app,
        [
            "data",
            "download",
            str(card_path),
            "--artifact-root",
            str(drive_dir),
            "--allow-unverified",
        ],
    )
    assert res_allowed.exit_code == 0, res_allowed.output
    assert (drive_dir / "data" / "raw" / "unverified_leaf" / "unverified.zip").is_file()


def test_download_file_url_and_skip_when_present(tmp_path: Path) -> None:
    """Downloading from a local `file://` URL records SHA-256, writes SOURCE.md, and skips rerun."""
    src_zip = tmp_path / "upstream" / "mini.zip"
    src_zip.parent.mkdir(parents=True)
    expected_sha = _make_sample_zip(src_zip, b"synthetic-leaf-archive-v1" * 100)

    card_path = tmp_path / "mini.yaml"
    card_path.write_text(
        yaml.safe_dump(
            {
                "name": "mini_leaf",
                "group": "A",
                "task": "T1",
                "format": "voc",
                "license": "CC BY 4.0",
                "version": "1.0",
                "homepage": "https://example.invalid/mini",
                "files": [
                    {
                        "filename": "mini.zip",
                        "url": src_zip.resolve().as_uri(),
                        "url_status": "verified",
                        "sha256": expected_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    artifact_root = tmp_path / "drive"
    res1 = download_dataset(card_path, artifact_root=artifact_root)
    assert len(res1.archives) == 1
    assert not res1.archives[0].skipped
    assert res1.archives[0].sha256 == expected_sha
    assert res1.source_md.is_file()
    source_text = res1.source_md.read_text(encoding="utf-8")
    assert "CC BY 4.0" in source_text
    assert expected_sha in source_text

    ok, errors = verify_sha256sums(res1.sha256sums, base_dir=res1.raw_dir)
    assert ok, errors

    # Second run skips download because valid archive already exists
    res2 = download_dataset(card_path, artifact_root=artifact_root)
    assert res2.archives[0].skipped is True
    assert res2.archives[0].sha256 == expected_sha


def test_download_local_http_with_range_resume_and_checksum_failure(tmp_path: Path) -> None:
    """Downloader supports HTTP Range resume against a local fixture and rejects bad SHA-256."""
    serve_dir = tmp_path / "http_root"
    serve_dir.mkdir()
    archive_path = serve_dir / "dataset.zip"
    expected_sha = _make_sample_zip(archive_path, b"leaf-bytes-" * 5000)
    full_bytes = archive_path.read_bytes()

    handler_cls = functools.partial(_RangeHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        url = f"http://127.0.0.1:{port}/dataset.zip"
        card_path = tmp_path / "http_ds.yaml"
        card_path.write_text(
            yaml.safe_dump(
                {
                    "name": "http_leaf",
                    "group": "A",
                    "task": "T1",
                    "format": "coco",
                    "license": "CC BY 4.0",
                    "version": "1.0",
                    "homepage": url,
                    "files": [
                        {
                            "filename": "dataset.zip",
                            "url": url,
                            "url_status": "verified",
                            "sha256": expected_sha,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Pre-seed a truncated `.part` file in local_dir to verify HTTP 206 resume
        local_dir = tmp_path / "local_staging"
        local_dir.mkdir()
        partial = local_dir / "dataset.zip.part"
        partial.write_bytes(full_bytes[:128])

        artifact_root = tmp_path / "drive"
        res = download_dataset(card_path, artifact_root=artifact_root, local_dir=local_dir)
        assert res.archives[0].resumed is True
        assert res.archives[0].skipped is False
        assert res.archives[0].sha256 == expected_sha
        assert res.archives[0].dest_path.read_bytes() == full_bytes

        # Bad SHA-256 must raise ValueError and clean up `.part`
        bad_card = tmp_path / "bad_sha.yaml"
        bad_card.write_text(
            yaml.safe_dump(
                {
                    "name": "bad_leaf",
                    "group": "A",
                    "task": "T1",
                    "format": "coco",
                    "license": "CC BY 4.0",
                    "version": "1.0",
                    "homepage": url,
                    "files": [
                        {
                            "filename": "dataset.zip",
                            "url": url,
                            "url_status": "verified",
                            "sha256": "0" * 64,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            download_dataset(bad_card, artifact_root=artifact_root, local_dir=local_dir)
        assert not (local_dir / "dataset.zip.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_manual_download_card_raises_clear_error(tmp_path: Path) -> None:
    """Cards marked manual_download with no files raise an informative error."""
    card = load_dataset_card("cvppp_lsc", cards_dir=REPO_ROOT / "datasets")
    assert card.manual_download is True
    with pytest.raises(RuntimeError, match="manual download"):
        download_dataset("cvppp_lsc", artifact_root=tmp_path, cards_dir=REPO_ROOT / "datasets")
