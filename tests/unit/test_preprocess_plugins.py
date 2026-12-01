"""Unit tests for P5.1 preprocessing plugins (P0-P7) and training/inference parity helper."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import PREPROCESSORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.preprocess.dataset_transform import build_image_transform, prerender_dataset_copy
from leafbot.testing.synth import (
    generate_soil_background,
    generate_synthetic_dataset,
    generate_synthetic_frame,
)

ALL_PREPROCESS_CONFIGS: list[dict[str, Any]] = [
    {"method": "none"},
    {"method": "clahe_lab", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
    {"method": "grayworld", "max_gain": 4.0},
    {"method": "auto_gamma", "target_brightness": 128.0},
    {"method": "msrcr", "sigmas": [15.0, 80.0, 250.0]},
    {"method": "bilateral", "mode": "bilateral", "d": 7},
    {"method": "bilateral", "mode": "nlmeans", "h": 5.0, "h_color": 5.0},
    {"method": "exg_mask", "darken_factor": 0.25},
    {
        "method": "compose",
        "steps": [
            {"method": "grayworld"},
            {"method": "clahe_lab", "clip_limit": 2.0},
        ],
    },
]


def _make_synth_frame(seed: int = 42, width: int = 640, height: int = 480) -> Frame:
    rng = np.random.default_rng(seed)
    img, _ = generate_synthetic_frame(rng, width=width, height=height, num_leaves=4)
    return Frame(image=img, frame_id=1, timestamp=0.1, session_id="s01", camera_id="cam0")


@pytest.mark.parametrize("cfg", ALL_PREPROCESS_CONFIGS, ids=lambda c: c["method"])
def test_preprocess_plugin_shape_dtype_determinism_and_no_mutation(cfg: dict[str, Any]) -> None:
    """Every preprocess plugin preserves shape/dtype, is deterministic, and sets quality stats."""
    register_builtin_plugins()
    method = cfg["method"]
    assert method in PREPROCESSORS

    # Use smaller size for nlmeans to keep unit tests snappy while still verifying full behavior
    width, height = (160, 120) if cfg.get("mode") == "nlmeans" else (640, 480)
    frame1 = _make_synth_frame(seed=10, width=width, height=height)
    frame2 = _make_synth_frame(seed=10, width=width, height=height)
    orig_snapshot = frame1.image.copy()

    plugin = PREPROCESSORS.create(method, cfg)
    out1 = plugin.process(frame1)
    out2 = plugin.process(frame2)

    assert out1.image.shape == (height, width, 3)
    assert out1.image.dtype == np.uint8
    assert np.array_equal(out1.image, out2.image)
    assert np.array_equal(frame1.image, orig_snapshot)
    assert "quality" in out1.meta
    assert set(out1.meta["quality"]) == {
        "mean_brightness",
        "overexposed_frac",
        "blur_laplacian",
        "exg_frac",
    }


@pytest.mark.parametrize(
    "method",
    ["none", "clahe_lab", "grayworld", "auto_gamma", "msrcr", "bilateral", "exg_mask", "compose"],
)
def test_preprocess_strict_config_rejects_unknown_keys(method: str) -> None:
    """Every registered preprocessing plugin strictly forbids unknown config keys."""
    register_builtin_plugins()
    bad_cfg: dict[str, Any] = {"method": method, "nonexistent_param": 123}
    if method == "compose":
        bad_cfg["steps"] = [{"method": "grayworld"}]
    with pytest.raises(ValidationError):
        PREPROCESSORS.validate_config(method, bad_cfg)


def test_preprocess_behavioral_properties() -> None:
    """Verify domain behavior of auto_gamma, grayworld, exg_mask, and compose."""
    register_builtin_plugins()
    rng = np.random.default_rng(7)
    base_img, _ = generate_synthetic_frame(rng, width=160, height=120, num_leaves=2)

    # Auto-gamma brightens a dark image and darkens an overbright image
    dark = np.clip(base_img.astype(np.float32) * 0.3, 0, 255).astype(np.uint8)
    bright = np.clip(base_img.astype(np.float32) * 1.8 + 70, 0, 255).astype(np.uint8)
    gamma_proc = PREPROCESSORS.create("auto_gamma", {"method": "auto_gamma"})
    assert float(gamma_proc.transform_image(dark).mean()) > float(dark.mean())
    assert float(gamma_proc.transform_image(bright).mean()) < float(bright.mean())

    # Gray-world reduces strong red channel cast
    red_cast = base_img.copy()
    red_cast[:, :, 2] = np.clip(red_cast[:, :, 2].astype(np.int32) + 80, 0, 255).astype(np.uint8)
    gw_proc = PREPROCESSORS.create("grayworld", {"method": "grayworld"})
    gw_out = gw_proc.transform_image(red_cast)
    before_gap = abs(float(red_cast[:, :, 2].mean()) - float(red_cast[:, :, 0].mean()))
    after_gap = abs(float(gw_out[:, :, 2].mean()) - float(gw_out[:, :, 0].mean()))
    assert after_gap < before_gap

    # ExG mask darkens pure brown soil frames strongly
    soil = generate_soil_background(np.random.default_rng(3), width=160, height=120)
    exg_proc = PREPROCESSORS.create("exg_mask", {"method": "exg_mask", "darken_factor": 0.2})
    soil_out = exg_proc.transform_image(soil)
    assert float(soil_out.mean()) < float(soil.mean()) * 0.4

    # Compose equals manual sequential execution
    c_proc = PREPROCESSORS.create(
        "compose",
        {
            "method": "compose",
            "steps": [{"method": "grayworld"}, {"method": "clahe_lab"}],
        },
    )
    clahe_proc = PREPROCESSORS.create("clahe_lab", {"method": "clahe_lab"})
    expected = clahe_proc.transform_image(gw_proc.transform_image(base_img))
    assert np.array_equal(c_proc.transform_image(base_img), expected)


def test_dataset_transform_parity_and_prerender_copy(tmp_path: Path) -> None:
    """Training dataset transform and pre-rendered copy apply identical inference preprocessing."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth",
        seed=15,
        num_train=3,
        num_val=2,
        num_negatives=1,
        video_seconds=0.2,
    )
    # Also add a lossless PNG to verify exact bit-for-bit equality after pre-rendering
    rng = np.random.default_rng(19)
    png_img, _ = generate_synthetic_frame(rng, width=160, height=120, num_leaves=2)
    src_png = synth.root / "images" / "val" / "exact_check.png"
    cv2.imwrite(str(src_png), png_img)

    pre_cfg = {"method": "clahe_lab", "clip_limit": 2.5, "tile_grid_size": [8, 8]}
    transform_fn = build_image_transform(pre_cfg)
    plugin = PREPROCESSORS.create("clahe_lab", pre_cfg)

    # Online transform equals inference plugin bit-for-bit
    frame = Frame(image=png_img.copy(), frame_id=0, timestamp=0.0, session_id="t", camera_id="c")
    assert np.array_equal(transform_fn(png_img), plugin.process(frame).image)

    # Pre-rendered dataset copy
    dst_dir = tmp_path / "synth_clahe"
    res = prerender_dataset_copy(synth.root, dst_dir, pre_cfg)
    assert res.preprocess_method == "clahe_lab"
    assert res.images_transformed == 7  # 3 train + 2 val + 1 neg + 1 png
    assert res.meta_path.is_file()

    # Lossless PNG pre-rendered copy matches inference transform bit-for-bit
    dst_png = dst_dir / "images" / "val" / "exact_check.png"
    reloaded = cv2.imread(str(dst_png), cv2.IMREAD_COLOR)
    assert reloaded is not None
    assert np.array_equal(reloaded, transform_fn(png_img))

    # Labels, annotations, and updated dataset.yaml path exist intact
    assert (dst_dir / "annotations" / "coco_train.json").read_text(encoding="utf-8") == (
        synth.coco_train.read_text(encoding="utf-8")
    )
    yaml_data = yaml.safe_load((dst_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert Path(yaml_data["path"]).resolve() == dst_dir.resolve()

    meta = json.loads(res.meta_path.read_text(encoding="utf-8"))
    assert meta["preprocess_config_hash"] == res.preprocess_config_hash
    assert meta["images_transformed"] == 7


def test_pipeline_runs_with_registered_preprocess_plugin(tmp_path: Path) -> None:
    """Pipeline selects any registered preprocess plugin via PipelineConfig cleanly."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth",
        seed=5,
        num_train=1,
        num_val=1,
        num_negatives=0,
        video_seconds=0.2,
    )
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "image", "path": str(synth.sample_image)},
            "preprocess": {"method": "grayworld", "max_gain": 3.0},
            "detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "sinks": [],
        }
    )
    results = Pipeline(cfg).run()
    assert len(results) == 1
    assert results[0].frame.meta["preprocess"] == "grayworld"
    assert "preprocess" in results[0].timings_ms


def test_bench_preprocess_script_runs_cheap_plugins() -> None:
    """RV01-001: `scripts/bench_preprocess.py` runs cleanly for 2 cheap plugins with 3 iters."""
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "bench_preprocess.py"
    assert script_path.is_file()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--plugins",
            "none,grayworld",
            "--roi-plugins",
            "skip",
            "--iters",
            "3",
            "--warmup",
            "1",
            "--json",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["shape"] == [480, 640, 3]
    assert [row["key"] for row in payload["preprocess"]] == ["none", "grayworld"]
    assert all(row["iters"] == 3 and row["xform_p50_ms"] >= 0.0 for row in payload["preprocess"])
    assert payload["roi"] == []
