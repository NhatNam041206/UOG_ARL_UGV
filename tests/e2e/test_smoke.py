"""End-to-end synthetic smoke tests (P1.6)."""

from __future__ import annotations

from pathlib import Path

from leafbot.testing.smoke import run_smoke
from leafbot.testing.synth import generate_synthetic_dataset


def test_synthetic_dataset_is_deterministic(tmp_path: Path) -> None:
    """Generating twice with the same seed yields identical COCO annotations and YOLO labels."""
    ds_a = generate_synthetic_dataset(
        tmp_path / "a", seed=42, num_train=3, num_val=2, num_negatives=2, video_seconds=1.0
    )
    ds_b = generate_synthetic_dataset(
        tmp_path / "b", seed=42, num_train=3, num_val=2, num_negatives=2, video_seconds=1.0
    )

    assert ds_a.coco_train.read_text(encoding="utf-8") == ds_b.coco_train.read_text(
        encoding="utf-8"
    )
    assert ds_a.coco_val.read_text(encoding="utf-8") == ds_b.coco_val.read_text(encoding="utf-8")
    # Negatives must have empty YOLO label files
    for neg_img in ds_a.negative_images:
        lbl = ds_a.root / "labels" / "negatives" / f"{neg_img.stem}.txt"
        assert lbl.is_file()
        assert lbl.read_text(encoding="utf-8") == ""


def test_smoke_cpu_passes() -> None:
    """`run_smoke('cpu')` exercises P1 pipeline, P3 C0+eval, P4 train+ONNX+registry, and P8 web."""
    steps = run_smoke(level="cpu")
    assert len(steps) >= 17  # 11 P1-P4 steps + 3 P6 steps + 3 web steps
    assert all(step.passed for step in steps)
