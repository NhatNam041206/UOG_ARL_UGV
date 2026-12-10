"""Unit tests for v2 L2-L4 ONNX plugins (`onnx_species`, `onnx_unet_box`, `onnx_disease`).

Uses tiny deterministic synthetic ONNX graphs exported on the fly (always runs offline without
external weights), plus real-weights smoke tests when the installed v2 ONNX models are present.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from leafbot.classifiers.onnx_species import OnnxSpeciesClassifier, OnnxSpeciesConfig
from leafbot.core.config import PipelineConfig, load_config
from leafbot.core.pipeline import Pipeline
from leafbot.health.onnx_disease import (
    BRACOL_SEVERITY_SCALE,
    DEFAULT_DISEASE_CLASSES,
    DEFAULT_SEVERITY_CUT_POINTS_PCT,
    OnnxDiseaseAssessor,
    OnnxDiseaseConfig,
    grade_from_lesion_pct,
)
from leafbot.runtime.v2_models import V2_MODELS_DIR_ENV, resolve_v2_weights_path
from leafbot.segmenters.onnx_unet_box import OnnxUnetBoxConfig, OnnxUnetBoxSegmenter
from leafbot.sinks.jsonl import OUTPUT_SCHEMA_V2, frame_result_to_record
from leafbot.sinks.overlay import render_overlay

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from install_v2_models import install_v2_models  # noqa: E402
from install_v2_models import main as install_v2_main  # noqa: E402


class _ConstLinearNet(torch.nn.Module):
    """Tiny ONNX-exportable classifier emitting constant logits regardless of input."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("bias", torch.tensor(logits, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depend on x * 0 so dynamic batch axis is preserved cleanly in ONNX export.
        zero = x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1) * 0.0
        return zero + self.bias.unsqueeze(0)


class _BoxEchoUnet(torch.nn.Module):
    """Tiny ONNX-exportable 4-ch segmenter echoing channel 3 (box prompt) as high logits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        box_ch = x[:, 3:4, :, :]
        return box_ch * 6.0 - 3.0


def _export_tiny_onnx(mod: torch.nn.Module, example: torch.Tensor, path: Path) -> Path:
    mod.eval()
    torch.onnx.export(
        mod,
        example,
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return path


def _make_leaf_frame() -> tuple[np.ndarray, tuple[float, float, float, float]]:
    rng = np.random.default_rng(19)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :, 0] = rng.integers(85, 115, size=(240, 320), dtype=np.uint8)
    img[:, :, 1] = rng.integers(95, 125, size=(240, 320), dtype=np.uint8)
    img[:, :, 2] = rng.integers(125, 160, size=(240, 320), dtype=np.uint8)
    cv2.ellipse(img, (160, 120), (55, 32), 0, 0, 360, (35, 160, 45), -1)
    return img, (95.0, 80.0, 225.0, 160.0)


def test_v2_configs_load_and_validate() -> None:
    c2 = load_config(REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_l2.yaml")
    assert c2.level == "L2"
    assert c2.classifier.type == "onnx_species"
    assert c2.segmenter.type == "none"
    assert c2.health.type == "none"

    c3 = load_config(REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_l3.yaml")
    assert c3.level == "L3"
    assert c3.classifier.type == "onnx_species"
    assert c3.segmenter.type == "onnx_unet_box"
    assert c3.health.type == "none"

    c4 = load_config(REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_l4.yaml")
    assert c4.level == "L4"
    assert c4.classifier.type == "onnx_species"
    assert c4.segmenter.type == "onnx_unet_box"
    assert c4.health.type == "onnx_disease"
    assert c4.schedule.every_n_frames == 15
    assert c4.schedule.on_new_track is True


def test_resolve_v2_weights_path_and_installer_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2_dir = tmp_path / "ext_v2"
    (v2_dir / "i2").mkdir(parents=True)
    p = v2_dir / "i2" / "model.onnx"
    p.write_bytes(b"fake-onnx")
    monkeypatch.setenv(V2_MODELS_DIR_ENV, str(v2_dir))

    assert resolve_v2_weights_path("i2/model.onnx", repo_root=tmp_path) == p
    # Explicit absolute missing path is never overridden by LEAFBOT_V2_MODELS_DIR
    missing_abs = tmp_path / "does_not_exist.onnx"
    assert resolve_v2_weights_path(str(missing_abs), repo_root=tmp_path) == missing_abs

    # Installer refuses <repo>/models/
    src = tmp_path / "runs"
    for stage in ("i2", "i3", "i4"):
        d = src / stage
        d.mkdir(parents=True)
        (d / "model.onnx").write_bytes(f"onnx-{stage}".encode())
        (d / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="models/\\*\\*"):
        install_v2_models(src, REPO_ROOT / "models" / "v2_bad")

    dest = tmp_path / "installed_v2"
    manifest = install_v2_models(src, dest)
    assert set(manifest["stages"]) == {"i2", "i3", "i4"}
    assert (dest / "SHA256SUMS.txt").is_file()
    assert (dest / "i2" / "model.onnx").is_file()


def test_install_v2_models_missing_src_emits_clear_cli_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_src = tmp_path / "nonexistent_runs"
    dest = tmp_path / "dest_v2"
    rc = install_v2_main(["--src", str(missing_src), "--dest", str(dest)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "--src <unzipped>/v2_models" in captured.err
    assert "Traceback" not in captured.err


def test_onnx_species_ood_gate_bands(tmp_path: Path) -> None:
    crop = np.full((64, 64, 3), 120, dtype=np.uint8)
    ex = torch.zeros((1, 3, 64, 64), dtype=torch.float32)

    # High logit -> sigmoid ~0.95 >= 0.818 -> coffee
    p_hi = _export_tiny_onnx(_ConstLinearNet([3.0]), ex, tmp_path / "hi.onnx")
    c_hi = OnnxSpeciesClassifier(
        OnnxSpeciesConfig(weights=str(p_hi), imgsz=64, threshold=0.818, uncertain_low=0.5)
    )
    r_hi = c_hi.classify([crop])[0]
    assert r_hi.species == "coffee"
    assert r_hi.status == "accepted"
    assert r_hi.demo is False
    assert r_hi.species_conf is not None and r_hi.species_conf > 0.9

    # Mid logit -> sigmoid ~0.65 in [0.5, 0.818) -> uncertain
    p_mid = _export_tiny_onnx(_ConstLinearNet([0.62]), ex, tmp_path / "mid.onnx")
    c_mid = OnnxSpeciesClassifier(
        OnnxSpeciesConfig(weights=str(p_mid), imgsz=64, threshold=0.818, uncertain_low=0.5)
    )
    r_mid = c_mid.classify([crop])[0]
    assert r_mid.species == "uncertain"
    assert r_mid.status == "uncertain"
    assert r_mid.reason == "SPECIES_UNCERTAIN"
    assert r_mid.demo is False

    # Low logit -> sigmoid ~0.05 < 0.5 -> other
    p_lo = _export_tiny_onnx(_ConstLinearNet([-3.0]), ex, tmp_path / "lo.onnx")
    c_lo = OnnxSpeciesClassifier(
        OnnxSpeciesConfig(weights=str(p_lo), imgsz=64, threshold=0.818, uncertain_low=0.5)
    )
    r_lo = c_lo.classify([crop])[0]
    assert r_lo.species == "other"
    assert r_lo.status == "rejected"
    assert r_lo.reason == "NON_COFFEE"
    assert r_lo.demo is False


def test_onnx_unet_box_full_frame_mask_and_quality(tmp_path: Path) -> None:
    frame, box = _make_leaf_frame()
    ex = torch.zeros((1, 4, 64, 64), dtype=torch.float32)
    unet_onnx = _export_tiny_onnx(_BoxEchoUnet(), ex, tmp_path / "unet.onnx")

    seg = OnnxUnetBoxSegmenter(
        OnnxUnetBoxConfig(weights=str(unet_onnx), imgsz=64, pad_frac=0.15, min_mask_quality=0.5)
    )
    seg.load({})
    seg.warmup(1)
    res = seg.segment(frame, [box])[0]
    assert res.mask.shape == frame.shape[:2]
    assert res.mask.dtype == np.bool_
    assert res.status == "accepted"
    assert res.leaf_area_px > 200
    assert res.mask_quality > 0.85  # sigmoid(3.0) ~= 0.9526
    assert res.rle is not None


def test_onnx_disease_thresholds_and_bracol_0_4_severity(tmp_path: Path) -> None:
    # Exact BRACOL 0-4 cut-point checks (searchsorted side="right": cuts[i-1] <= x < cuts[i])
    cuts = DEFAULT_SEVERITY_CUT_POINTS_PCT
    assert grade_from_lesion_pct(0.0, cuts) == 0
    assert grade_from_lesion_pct(0.37, cuts) == 0
    assert grade_from_lesion_pct(0.38, cuts) == 1
    assert grade_from_lesion_pct(4.56, cuts) == 1
    assert grade_from_lesion_pct(4.57, cuts) == 2
    assert grade_from_lesion_pct(9.97, cuts) == 2
    assert grade_from_lesion_pct(9.98, cuts) == 3
    assert grade_from_lesion_pct(14.13, cuts) == 3
    assert grade_from_lesion_pct(14.14, cuts) == 4
    assert grade_from_lesion_pct(95.0, cuts) == 4

    frame, box = _make_leaf_frame()
    ex = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    # Logits: healthy=-2.0 (p=0.12 >= 0.049), rust=+3.0 (p=0.95 >= 0.865), others=-4.0
    # Pathogen priority suppresses "healthy" when "rust" is active.
    dis_onnx = _export_tiny_onnx(
        _ConstLinearNet([-2.0, 3.0, -4.0, -4.0, -4.0, -4.0]), ex, tmp_path / "dis.onnx"
    )
    assessor = OnnxDiseaseAssessor(OnnxDiseaseConfig(weights=str(dis_onnx), imgsz=64))
    assessor.load({})

    # 1. Binary mask -> severity honestly reported unavailable
    bin_mask = np.zeros(frame.shape[:2], dtype=bool)
    bin_mask[90:150, 110:210] = True
    h_bin = assessor.assess(frame, [box], [bin_mask])[0]
    assert h_bin.disease.diseases == ["rust"]
    assert set(h_bin.disease.scores) == set(DEFAULT_DISEASE_CLASSES)
    assert h_bin.severity.severity_pct is None
    assert h_bin.severity.severity_grade is None
    assert h_bin.severity.severity_scale == BRACOL_SEVERITY_SCALE
    assert h_bin.severity.reason == "SEVERITY_UNAVAILABLE_NO_LESION_MASK"

    # 2. 3-class symptom mask (1=leaf, 2=lesion: 10% lesion -> BRACOL grade 3)
    sym_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    sym_mask[90:150, 110:210] = 1  # 6000 px total
    sym_mask[90:100, 110:170] = 2  # 600 px lesion -> 10.0% -> grade 3 (9.98 < 10.0 <= 14.14)
    h_sym = assessor.assess(frame, [box], [sym_mask])[0]
    assert h_sym.severity.severity_pct == pytest.approx(10.0, abs=0.01)
    assert h_sym.severity.severity_grade == 3
    assert h_sym.severity.status == "accepted"
    assert h_sym.severity.reason is None


def test_end_to_end_l4_pipeline_schema2_no_demo_tag(tmp_path: Path) -> None:
    frame, box = _make_leaf_frame()
    img_path = tmp_path / "leaf.png"
    cv2.imwrite(str(img_path), frame)
    out_jsonl = tmp_path / "l4.jsonl"

    ex3 = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    ex4 = torch.zeros((1, 4, 64, 64), dtype=torch.float32)
    i2_onnx = _export_tiny_onnx(_ConstLinearNet([3.5]), ex3, tmp_path / "i2.onnx")
    i3_onnx = _export_tiny_onnx(_BoxEchoUnet(), ex4, tmp_path / "i3.onnx")
    i4_onnx = _export_tiny_onnx(
        _ConstLinearNet([2.0, -4.0, -4.0, -4.0, -4.0, -4.0]), ex3, tmp_path / "i4.onnx"
    )

    cfg = PipelineConfig.model_validate(
        {
            "level": "L4",
            "source": {"type": "image", "path": str(img_path)},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": {"type": "dummy", "boxes": [box], "scores": [0.95], "conf": 0.1},
            "tracker": {"type": "iou", "enabled": True},
            "confidence": {"accept_threshold": 0.5},
            "classifier": {"type": "onnx_species", "weights": str(i2_onnx), "imgsz": 64},
            "segmenter": {"type": "onnx_unet_box", "weights": str(i3_onnx), "imgsz": 64},
            "health": {"type": "onnx_disease", "weights": str(i4_onnx), "imgsz": 64},
            "sinks": [{"type": "jsonl", "path": str(out_jsonl)}],
            "mode": "sync",
        }
    )
    pipe = Pipeline(cfg, warmup_frames=0)
    res = pipe.run()[0]
    rec = frame_result_to_record(res)
    assert rec["schema"] == OUTPUT_SCHEMA_V2 == 2
    assert rec["level"] == "L4"
    assert rec["classifier"] == "onnx_species"
    assert rec["segmenter"] == "onnx_unet_box"
    assert rec["health"] == "onnx_disease"
    assert {"classifier", "segmenter", "health"}.issubset(rec["timings_ms"])
    leaf = rec["leaves"][0]
    assert leaf["species"] == "coffee"
    assert "species_demo" not in leaf
    assert leaf["species_conf"] > 0.9
    assert leaf["leaf_area_px"] > 200
    assert leaf["disease"] == ["healthy"]
    assert leaf["severity_grade"] is None
    assert leaf["severity_scale"] == BRACOL_SEVERITY_SCALE
    assert leaf["severity_reason"] == "SEVERITY_UNAVAILABLE_NO_LESION_MASK"

    # Overlay renders cleanly without crashing
    ov = render_overlay(res, show_masks=True, show_labels=True)
    assert ov.shape == frame.shape
    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["schema"] == 2


def _find_installed_v2_dir() -> Path | None:
    env_dir = os.environ.get(V2_MODELS_DIR_ENV, "").strip()
    cands = [Path(env_dir)] if env_dir else []
    cands.append(REPO_ROOT.parent / "weights_ext" / "v2_models")
    for c in cands:
        if (
            (c / "i2" / "model.onnx").is_file()
            and (c / "i3" / "model.onnx").is_file()
            and (c / "i4" / "model.onnx").is_file()
        ):
            return c
    return None


def test_real_v2_onnx_models_smoke() -> None:
    v2_dir = _find_installed_v2_dir()
    if v2_dir is None:
        pytest.skip("Installed v2 ONNX models (i2/i3/i4) not present locally.")
    frame, box = _make_leaf_frame()

    cls = OnnxSpeciesClassifier(OnnxSpeciesConfig(weights=str(v2_dir / "i2" / "model.onnx")))
    cls.load({})
    sp = cls.classify([frame[80:160, 95:225]])[0]
    assert sp.species in {"coffee", "uncertain", "other"}
    assert sp.demo is False
    assert sp.species_conf is not None and 0.0 <= sp.species_conf <= 1.0

    seg = OnnxUnetBoxSegmenter(OnnxUnetBoxConfig(weights=str(v2_dir / "i3" / "model.onnx")))
    seg.load({})
    mr = seg.segment(frame, [box])[0]
    assert mr.mask.shape == frame.shape[:2]
    assert mr.leaf_area_px > 0
    assert 0.0 <= mr.mask_quality <= 1.0

    hlt = OnnxDiseaseAssessor(OnnxDiseaseConfig(weights=str(v2_dir / "i4" / "model.onnx")))
    hlt.load({})
    hr = hlt.assess(frame, [box], [mr.mask])[0]
    assert set(hr.disease.scores) == set(DEFAULT_DISEASE_CLASSES)
    assert hr.severity.severity_grade is None
    assert hr.severity.severity_scale == BRACOL_SEVERITY_SCALE
