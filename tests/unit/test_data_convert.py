"""Unit tests for P2.2 format converters (VOC, Labelbox, VIA, COCO, PNG masks) & visualizer."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from leafbot.data.coco_utils import validate_canonical_coco
from leafbot.data.convert import (
    convert_coco_to_canonical,
    convert_dataset,
    convert_labelbox_to_coco,
    convert_via_to_coco,
    convert_voc_to_coco,
    render_data_check,
    render_labeling_guide_examples,
)
from leafbot.testing.synth import generate_synthetic_frame


def _save_two_synth_images(img_dir: Path) -> list[Path]:
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    paths: list[Path] = []
    for idx in range(2):
        img, _ = generate_synthetic_frame(rng, width=320, height=240, num_leaves=2)
        p = img_dir / f"sample_{idx}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def test_convert_voc_two_samples(tmp_path: Path) -> None:
    """Pascal VOC XML converter merges classes to `leaf` and preserves original_class & flags."""
    img_dir = tmp_path / "images"
    ann_dir = tmp_path / "xmls"
    ann_dir.mkdir()
    _save_two_synth_images(img_dir)

    xml_0 = """<annotation>
      <filename>sample_0.jpg</filename>
      <size><width>320</width><height>240</height><depth>3</depth></size>
      <object>
        <name>Tomato_Early_blight</name>
        <truncated>1</truncated>
        <difficult>0</difficult>
        <bndbox><xmin>0</xmin><ymin>20</ymin><xmax>90</xmax><ymax>100</ymax></bndbox>
      </object>
      <object>
        <name>Corn_Leaf_blight</name>
        <truncated>0</truncated>
        <difficult>1</difficult>
        <bndbox><xmin>120</xmin><ymin>60</ymin><xmax>210</xmax><ymax>150</ymax></bndbox>
      </object>
    </annotation>"""
    xml_1 = """<annotation>
      <filename>sample_1.jpg</filename>
      <size><width>320</width><height>240</height><depth>3</depth></size>
      <object>
        <name>Apple_Scab_Leaf</name>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <bndbox><xmin>40</xmin><ymin>50</ymin><xmax>140</xmax><ymax>130</ymax></bndbox>
      </object>
    </annotation>"""
    (ann_dir / "sample_0.xml").write_text(xml_0, encoding="utf-8")
    (ann_dir / "sample_1.xml").write_text(xml_1, encoding="utf-8")

    out_json = tmp_path / "voc_coco.json"
    coco = convert_voc_to_coco(ann_dir, img_dir, output_path=out_json)
    assert out_json.is_file()
    assert validate_canonical_coco(coco) == []
    assert len(coco["images"]) == 2
    assert len(coco["annotations"]) == 3
    orig_classes = [a["attributes"]["original_class"] for a in coco["annotations"]]
    assert orig_classes == ["Tomato_Early_blight", "Corn_Leaf_blight", "Apple_Scab_Leaf"]
    assert coco["annotations"][0]["truncated"] is True
    assert coco["annotations"][1]["ignore"] == 1


def test_convert_labelbox_two_samples(tmp_path: Path) -> None:
    """Labelbox JSON converter handles v1 polygons + side metadata and v2 bounding boxes."""
    img_dir = tmp_path / "images"
    _save_two_synth_images(img_dir)

    payload = [
        {
            "External ID": "sample_0.jpg",
            "Label": {
                "objects": [
                    {
                        "title": "healthy_coffee_leaf",
                        "polygon": [
                            {"x": 30, "y": 40},
                            {"x": 110, "y": 40},
                            {"x": 110, "y": 100},
                            {"x": 30, "y": 100},
                        ],
                    }
                ],
                "classifications": [
                    {"value": "leaf_side", "answer": {"value": "abaxial"}},
                ],
            },
        },
        {
            "data_row": {"external_id": "sample_1.jpg"},
            "projects": {
                "p1": {
                    "labels": [
                        {
                            "annotations": {
                                "objects": [
                                    {
                                        "name": "rust_leaf",
                                        "bounding_box": {
                                            "left": 50,
                                            "top": 60,
                                            "width": 80,
                                            "height": 70,
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            },
        },
    ]
    lb_path = tmp_path / "rocole.json"
    lb_path.write_text(json.dumps(payload), encoding="utf-8")

    coco = convert_labelbox_to_coco(lb_path, img_dir)
    assert validate_canonical_coco(coco) == []
    assert len(coco["images"]) == 2
    assert len(coco["annotations"]) == 2
    ann0 = coco["annotations"][0]
    assert ann0["bbox"] == [30.0, 40.0, 80.0, 60.0]
    assert "segmentation" in ann0
    assert ann0["attributes"]["original_class"] == "healthy_coffee_leaf"
    assert ann0["attributes"]["leaf_side"] == "abaxial"
    ann1 = coco["annotations"][1]
    assert ann1["bbox"] == [50.0, 60.0, 80.0, 70.0]
    assert ann1["attributes"]["original_class"] == "rust_leaf"


def test_convert_via_two_samples(tmp_path: Path) -> None:
    """VIA JSON converter handles polygons, rects, and `_via_img_metadata` wrapper."""
    img_dir = tmp_path / "images"
    _save_two_synth_images(img_dir)

    via_payload = {
        "_via_img_metadata": {
            "sample_0.jpg123": {
                "filename": "sample_0.jpg",
                "regions": [
                    {
                        "shape_attributes": {
                            "name": "polygon",
                            "all_points_x": [20, 100, 90, 25],
                            "all_points_y": [30, 35, 110, 105],
                        },
                        "region_attributes": {"class": "arabica_leaf"},
                    }
                ],
            },
            "sample_1.jpg456": {
                "filename": "sample_1.jpg",
                "regions": {
                    "0": {
                        "shape_attributes": {
                            "name": "rect",
                            "x": 60,
                            "y": 50,
                            "width": 75,
                            "height": 55,
                        },
                        "region_attributes": {"label": "canopy_leaf"},
                    }
                },
            },
        }
    }
    via_path = tmp_path / "bracot.json"
    via_path.write_text(json.dumps(via_payload), encoding="utf-8")

    coco = convert_via_to_coco(via_path, img_dir)
    assert validate_canonical_coco(coco) == []
    assert len(coco["images"]) == 2
    assert len(coco["annotations"]) == 2
    assert "segmentation" in coco["annotations"][0]
    assert coco["annotations"][0]["attributes"]["original_class"] == "arabica_leaf"
    assert coco["annotations"][1]["bbox"] == [60.0, 50.0, 75.0, 55.0]
    assert coco["annotations"][1]["attributes"]["original_class"] == "canopy_leaf"


def test_convert_coco_normalizer_two_samples(tmp_path: Path) -> None:
    """COCO normalizer merges multi-class leaves into `leaf` and drops background."""
    img_dir = tmp_path / "images"
    _save_two_synth_images(img_dir)

    src_coco = {
        "images": [
            {"id": 10, "file_name": "sample_0.jpg", "width": 320, "height": 240},
            {"id": 20, "file_name": "sample_1.jpg", "width": 320, "height": 240},
        ],
        "annotations": [
            {
                "id": 100,
                "image_id": 10,
                "category_id": 5,
                "bbox": [10, 20, 60, 40],
                "area": 2400,
                "segmentation": [[10, 20, 70, 20, 70, 60, 10, 60]],
            },
            {
                "id": 101,
                "image_id": 10,
                "category_id": 9,
                "bbox": [100, 100, 50, 50],
                "area": 2500,
            },
            {
                "id": 102,
                "image_id": 20,
                "category_id": 7,
                "bbox": [50, 60, 80, 70],
                "area": 5600,
            },
        ],
        "categories": [
            {"id": 5, "name": "sugar_beet_leaf"},
            {"id": 7, "name": "cauliflower_leaf"},
            {"id": 9, "name": "weed"},
        ],
    }
    src_path = tmp_path / "src_coco.json"
    src_path.write_text(json.dumps(src_coco), encoding="utf-8")

    coco = convert_coco_to_canonical(src_path, img_dir)
    assert validate_canonical_coco(coco) == []
    assert len(coco["images"]) == 2
    assert len(coco["annotations"]) == 2  # weed excluded
    assert [a["attributes"]["original_class"] for a in coco["annotations"]] == [
        "sugar_beet_leaf",
        "cauliflower_leaf",
    ]
    assert "segmentation" in coco["annotations"][0]


def test_convert_png_masks_int16_and_rgb_and_visualize(tmp_path: Path) -> None:
    """PNG instance masks (16-bit integer IDs & RGB color-coded) convert with polygons & render."""
    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    _save_two_synth_images(img_dir)

    # Sample 0: 16-bit integer instance mask with 2 leaves
    mask0 = np.zeros((240, 320), dtype=np.uint16)
    cv2.ellipse(mask0, (90, 90), (35, 20), 0, 0, 360, 1, -1)
    cv2.ellipse(mask0, (210, 150), (40, 22), 25, 0, 360, 2, -1)
    cv2.imwrite(str(mask_dir / "sample_0.png"), mask0)

    # Sample 1: RGB color-coded instance mask (CVPPP LSC style) with 2 leaves
    mask1 = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.ellipse(mask1, (100, 110), (30, 18), -15, 0, 360, (255, 0, 0), -1)
    cv2.ellipse(mask1, (220, 120), (32, 20), 10, 0, 360, (0, 255, 128), -1)
    cv2.imwrite(str(mask_dir / "sample_1_label.png"), mask1)

    out_json = tmp_path / "masks_coco.json"
    coco = convert_dataset("png_masks", mask_dir, img_dir, output_path=out_json)
    assert validate_canonical_coco(coco) == []
    assert len(coco["images"]) == 2
    assert len(coco["annotations"]) == 4
    assert all(
        "segmentation" in ann and len(ann["segmentation"]) >= 1 for ann in coco["annotations"]
    )

    # Visual check rendering (P2.2)
    check_dir = tmp_path / "runs" / "data_check" / "synth_masks"
    rendered = render_data_check(out_json, img_dir, check_dir, num_samples=20, seed=42)
    assert len(rendered) == 2
    assert all(p.is_file() and p.stat().st_size > 0 for p in rendered)

    # Labeling guide synthetic examples (P2.9)
    guide_dir = tmp_path / "guide_examples"
    guide_imgs = render_labeling_guide_examples(guide_dir)
    assert len(guide_imgs) == 3
    assert all(p.is_file() and p.stat().st_size > 0 for p in guide_imgs)
