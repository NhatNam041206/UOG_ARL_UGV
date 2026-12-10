#!/usr/bin/env python
"""Install trained v2 L2-L4 ONNX models into `LEAFBOT_V2_MODELS_DIR` (outside `models/`).

Copies `i2/model.onnx`, `i3/model.onnx`, `i4/model.onnx` (+ `metrics.json` and `sha256.json`)
from either a training runs directory (`~/leafbot-run/artifacts/runs/train_v2`) or a Drive pull
folder into a target directory (default `$LEAFBOT_V2_MODELS_DIR` or `../weights_ext/v2_models`),
verifying SHA-256 checksums and writing `SHA256SUMS.txt` + `manifest.json`.

Refuses to write inside `<repo>/models/` unless `--allow-repo-models` is explicitly passed
because `models/**` is not git-ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = Path.home() / "leafbot-run" / "artifacts" / "runs" / "train_v2"
DEFAULT_DEST_DIR = REPO_ROOT.parent / "weights_ext" / "v2_models"

DEFAULT_RUN_MAP: dict[str, str] = {
    "i2": "mnv4_s42",
    "i3": "unet_r18_s42",
    "i4": "cnatto_s42",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_stage_src(src_root: Path, stage: str, run_id: str) -> Path:
    """Support both training layout `<root>/<stage>/<run_id>/` and Drive pull `<root>/<stage>/`."""
    if not src_root.is_dir():
        raise FileNotFoundError(
            f"Source folder not found: '{src_root}'. "
            "Pass --src <unzipped>/v2_models pointing to the folder containing i2/, i3/, i4/."
        )
    nested = src_root / stage / run_id
    if (nested / "model.onnx").is_file():
        return nested
    flat = src_root / stage
    if (flat / "model.onnx").is_file():
        return flat
    raise FileNotFoundError(
        f"Missing '{stage}/model.onnx' under '{src_root}'. "
        "Pass --src <unzipped>/v2_models pointing to the unzipped v2_models folder."
    )


def install_v2_models(
    src_root: Path,
    dest_root: Path,
    *,
    run_map: dict[str, str] | None = None,
    allow_repo_models: bool = False,
) -> dict[str, Any]:
    """Copy I2/I3/I4 ONNX models + metadata to `dest_root`, verifying SHA-256 checksums."""
    dest_resolved = dest_root.expanduser().resolve()
    repo_models = (REPO_ROOT / "models").resolve()
    if not allow_repo_models and (
        dest_resolved == repo_models or repo_models in dest_resolved.parents
    ):
        raise ValueError(
            f"Refusing to install into '{dest_resolved}' because 'models/**' is not git-ignored. "
            "Use LEAFBOT_V2_MODELS_DIR outside the repo (e.g. ../weights_ext/v2_models)."
        )

    runs = dict(DEFAULT_RUN_MAP)
    if run_map:
        runs.update(run_map)

    dest_resolved.mkdir(parents=True, exist_ok=True)
    sha_lines: list[str] = []
    manifest: dict[str, Any] = {
        "source_root": str(src_root),
        "dest_root": str(dest_resolved),
        "stages": {},
    }

    for stage in ("i2", "i3", "i4"):
        stage_src = _resolve_stage_src(src_root, stage, runs[stage])
        expected_sha: dict[str, str] = {}
        sha_json = stage_src / "sha256.json"
        if sha_json.is_file():
            raw_sha = json.loads(sha_json.read_text(encoding="utf-8"))
            if isinstance(raw_sha, dict):
                expected_sha = {str(k): str(v) for k, v in raw_sha.items()}

        stage_dst = dest_resolved / stage
        stage_dst.mkdir(parents=True, exist_ok=True)
        copied: dict[str, dict[str, Any]] = {}
        for fname in ("model.onnx", "metrics.json", "config.json", "sha256.json"):
            src_file = stage_src / fname
            if not src_file.is_file():
                if fname == "model.onnx":
                    raise FileNotFoundError(f"Missing required file: {src_file}")
                continue
            dst_file = stage_dst / fname
            shutil.copy2(src_file, dst_file)
            digest = sha256_file(dst_file)
            if fname in expected_sha and expected_sha[fname] != digest:
                raise RuntimeError(
                    f"SHA-256 mismatch for {stage}/{fname}: "
                    f"expected {expected_sha[fname]}, got {digest}"
                )
            rel = f"{stage}/{fname}"
            sha_lines.append(f"{digest}  {rel}")
            copied[fname] = {
                "size_bytes": dst_file.stat().st_size,
                "sha256": digest,
                "verified_against_sha256_json": fname in expected_sha,
            }
        manifest["stages"][stage] = {
            "source_dir": str(stage_src),
            "files": copied,
        }

    (dest_resolved / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (dest_resolved / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install trained I2/I3/I4 ONNX models into LEAFBOT_V2_MODELS_DIR."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Training runs root or Drive pull folder containing i2/, i3/, i4/.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("LEAFBOT_V2_MODELS_DIR") or str(DEFAULT_DEST_DIR)),
        help="Destination directory (default: $LEAFBOT_V2_MODELS_DIR or ../weights_ext/v2_models).",
    )
    parser.add_argument("--i2-run", default=DEFAULT_RUN_MAP["i2"])
    parser.add_argument("--i3-run", default=DEFAULT_RUN_MAP["i3"])
    parser.add_argument("--i4-run", default=DEFAULT_RUN_MAP["i4"])
    parser.add_argument("--allow-repo-models", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest = install_v2_models(
            args.src,
            args.dest,
            run_map={"i2": args.i2_run, "i3": args.i3_run, "i4": args.i4_run},
            allow_repo_models=args.allow_repo_models,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
