"""Synthetic multi-resolution datasets for the Colab DEMO mode (no real data needed).

Each demo dataset is a canonical single-class `leaf` COCO file with real images on disk, a
manifest (plant and session per image), and group split files. Leaves keep the same pixel size
in every dataset, so the three datasets have different leaf sizes at 640x480 equivalent scale
(the P2b scale-mismatch warning fires between them). The 320x240 dataset also carries side labels
and an original-class attribute, so every EDA section has something to show.

Generated with `leafbot.testing.synth.generate_synthetic_frame` (the synthetic generator is not
modified). Everything is seeded and deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data.coco_utils import empty_coco
from leafbot.data.manifest import ManifestRow, save_manifest
from leafbot.data.splits import make_splits
from leafbot.testing.synth import generate_synthetic_frame

DEMO_NAME_PREFIX = "demo_"


@dataclass(frozen=True)
class DemoSpec:
    name: str
    width: int
    height: int
    num_images: int
    side_labels: bool


DEMO_SPECS: tuple[DemoSpec, ...] = (
    DemoSpec("demo_low_320x240", 320, 240, 12, True),
    DemoSpec("demo_mid_640x480", 640, 480, 12, False),
    DemoSpec("demo_high_1280x960", 1280, 960, 12, False),
)


@dataclass(frozen=True)
class DemoDataset:
    name: str
    coco_path: Path
    images_dir: Path
    manifest_path: Path
    splits_dir: Path


def _coco_box(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]


def build_demo_dataset(spec: DemoSpec, root: Path, *, seed: int) -> DemoDataset:
    """Write one demo dataset under `root/<spec.name>/` and return its paths."""
    rng = np.random.default_rng(seed)
    base = root / spec.name
    images_dir = base / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = base / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    coco: dict[str, Any] = empty_coco(f"Synthetic demo dataset {spec.name} (not real data)")
    rows: list[ManifestRow] = []
    ann_id = 1
    species = ("lettuce", "basil")
    sides = ("adaxial", "abaxial")
    for idx in range(spec.num_images):
        num_leaves = int(rng.integers(2, 6))
        image, boxes = generate_synthetic_frame(
            rng, width=spec.width, height=spec.height, num_leaves=num_leaves
        )
        file_name = f"img_{idx:03d}.jpg"
        if not cv2.imwrite(str(images_dir / file_name), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise OSError(f"Could not write demo image {images_dir / file_name}")
        image_id = idx + 1
        coco["images"].append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": spec.width,
                "height": spec.height,
            }
        )
        for x1, y1, x2, y2 in boxes:
            bbox = _coco_box(x1, y1, x2, y2)
            attrs: dict[str, Any] = {"original_class": species[idx % len(species)]}
            if spec.side_labels:
                attrs["side"] = sides[int(rng.integers(0, len(sides)))]
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "ignore": 0,
                    "truncated": False,
                    "attributes": attrs,
                }
            )
            ann_id += 1
        rows.append(
            ManifestRow(
                image=file_name,
                plant_id=f"{spec.name}_plant{idx // 2:02d}",
                session_id=f"{spec.name}_session{idx % 3}",
                lighting=("sun", "shade", "overcast")[idx % 3],
                background="soil",
            )
        )

    coco_path = ann_dir / "coco.json"
    coco_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")

    manifest_path = save_manifest(rows, base / "manifest.csv")

    splits_dir = base / "splits"
    make_splits(rows, seed=seed, out_dir=splits_dir)
    return DemoDataset(
        name=spec.name,
        coco_path=coco_path,
        images_dir=images_dir,
        manifest_path=manifest_path,
        splits_dir=splits_dir,
    )


def build_demo_datasets(root: str | Path, *, seed: int = 42) -> list[DemoDataset]:
    """Generate every demo dataset under `root` (deterministic for a given seed)."""
    out_root = Path(root)
    out_root.mkdir(parents=True, exist_ok=True)
    return [
        build_demo_dataset(spec, out_root, seed=seed + offset)
        for offset, spec in enumerate(DEMO_SPECS)
    ]
