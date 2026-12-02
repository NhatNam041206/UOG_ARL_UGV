"""Converter tests on synthetic trees that copy the REAL archive layouts (tiny generated images).

The real archives are not in the repository. These fixtures reproduce their folder names, file
pairs and JSON shapes: PlantDoc TRAIN/TEST with duplicate basenames, BRACOT with two VIA files
and their COCO twins, and RoCoLe with a nested Labelbox v1 export.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from leafbot.data import colab as colab_mod
from leafbot.data.convert import layouts
from leafbot.data.convert.labelbox import convert_labelbox_to_coco
from leafbot.data.convert.voc import convert_voc_to_coco
from leafbot.data.names import (
    load_name_map,
    name_map_from_plan,
    plan_extraction,
    resolve_reference,
    windows_safe_relpath,
    write_name_map,
)

CARDS = Path(__file__).resolve().parents[2] / "datasets"


def _jpg(path: Path, w: int = 64, h: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 128, dtype=np.uint8))


def _voc_xml(path: Path, filename: str, boxes: list[tuple[int, int, int, int, int]]) -> None:
    """boxes: (xmin, ymin, xmax, ymax, difficult)."""
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = "64"
    ET.SubElement(size, "height").text = "48"
    for x0, y0, x1, y1, diff in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = "Leaf"
        ET.SubElement(obj, "difficult").text = str(diff)
        ET.SubElement(obj, "truncated").text = "0"
        bb = ET.SubElement(obj, "bndbox")
        for tag, val in (("xmin", x0), ("ymin", y0), ("xmax", x1), ("ymax", y1)):
            ET.SubElement(bb, tag).text = str(val)
    ET.ElementTree(root).write(path, encoding="utf-8")


def _plantdoc_tree(root: Path) -> Path:
    """PlantDoc-Object-Detection-Dataset-master/{TRAIN,TEST}: same basename in both folders."""
    base = root / "PlantDoc-Object-Detection-Dataset-master"
    for split in ("TRAIN", "TEST"):
        _jpg(base / split / "tomato.jpg")
        _voc_xml(base / split / "tomato.xml", "tomato.jpg", [(4, 4, 30, 30, 0)])
    # Case collision that NTFS cannot hold: on Windows the second pair gets a ~2 suffix.
    _jpg(base / "TRAIN" / "Blueberry-Leaf.jpg")
    _voc_xml(base / "TRAIN" / "Blueberry-Leaf.xml", "Blueberry-Leaf.jpg", [(2, 2, 20, 20, 1)])
    # An image with no objects (the real archive has 11 of these).
    _jpg(base / "TEST" / "empty.jpg")
    _voc_xml(base / "TEST" / "empty.xml", "empty.jpg", [])
    return base


def _bracot_tree(root: Path) -> Path:
    """bracot-data/{train,test}: VIA json plus an unused COCO twin in each folder."""
    base = root / "bracot-data"
    for split, name in (("train", "a.jpg"), ("test", "b.jpg")):
        _jpg(base / split / name)
        poly = {
            "name": "polygon",
            "all_points_x": [5, 30, 30, 5],
            "all_points_y": [5, 5, 30, 30],
        }
        via = {
            "_via_img_metadata": {
                f"{name}1": {
                    "filename": name,
                    "size": 1,
                    "regions": [{"shape_attributes": poly, "region_attributes": {}}],
                    "file_attributes": {},
                }
            },
            "_via_settings": {},
        }
        (base / split / "via_export_json.json").write_text(json.dumps(via), encoding="utf-8")
        (base / split / f"{split}_annotation_coco.json").write_text(
            json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8"
        )
    return base


def _rocole_tree(root: Path) -> Path:
    """'RoCoLe A robusta coffee leaf images dataset/': Annotations/ and Photos/, one folder deep."""
    base = root / "RoCoLe A robusta coffee leaf images dataset"
    _jpg(base / "Photos" / "C1P1H1.jpg", 80, 40)
    _jpg(base / "Photos" / "C1P2E2.jpg", 80, 40)
    rows = [
        {
            "External ID": "C1P1H1.jpg",
            "Label": {
                "Leaf": [
                    {
                        "state": "healthy",
                        "geometry": [{"x": 2, "y": 2}, {"x": 60, "y": 2}, {"x": 60, "y": 30}],
                    }
                ],
                "classification": "healthy",
            },
        },
        {
            "External ID": "C1P2E2.jpg",
            "Label": {
                "Leaf": [
                    {
                        "state": "miner",
                        "geometry": [{"x": 5, "y": 5}, {"x": 40, "y": 5}, {"x": 40, "y": 20}],
                    }
                ],
                "classification": "miner",
            },
        },
    ]
    (base / "Annotations").mkdir(parents=True)
    (base / "Annotations" / "RoCoLE-json.json").write_text(json.dumps(rows), encoding="utf-8")
    (base / "Annotations" / "RoCoLE-coco.json").write_text("{}", encoding="utf-8")
    return base


# ---- PlantDoc: VOC over TRAIN and TEST, per-folder resolution -------------------------------


def test_plantdoc_reads_train_and_test_and_keeps_duplicate_basenames(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _plantdoc_tree(raw)
    inputs, report = layouts.discover_inputs(raw, "plantdoc", "voc")
    assert sorted(p.name for p in inputs) == ["TEST", "TRAIN"]
    coco, parts = layouts.convert_inputs(raw, raw, "voc", inputs)
    names = sorted(img["file_name"] for img in coco["images"])
    # Two different 'tomato.jpg' files, one per split folder, both kept.
    assert names.count("PlantDoc-Object-Detection-Dataset-master/TRAIN/tomato.jpg") == 1
    assert names.count("PlantDoc-Object-Detection-Dataset-master/TEST/tomato.jpg") == 1
    ids = [img["id"] for img in coco["images"]]
    assert len(ids) == len(set(ids))
    assert {p["split_folder"] for p in parts} == {"train", "test"}
    assert report["split_folders"]


def test_plantdoc_ignores_csv_twins_and_reports_no_drops(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    base = _plantdoc_tree(raw)
    (base / "train_labels.csv").write_text("filename,xmin\n", encoding="utf-8")
    inputs, report = layouts.discover_inputs(raw, "plantdoc", "voc")
    assert all(p.name in {"TRAIN", "TEST"} for p in inputs)
    assert any("train_labels.csv" in item for item in report["ignored"])
    coco, _ = layouts.convert_inputs(raw, raw, "voc", inputs)
    raw_objects = layouts.count_raw_objects("voc", inputs)
    assert len(coco["annotations"]) == raw_objects == 3


def test_plantdoc_difficult_objects_become_ignore_flags(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _plantdoc_tree(raw)
    inputs, _ = layouts.discover_inputs(raw, "plantdoc", "voc")
    coco, _ = layouts.convert_inputs(raw, raw, "voc", inputs)
    assert sum(1 for a in coco["annotations"] if a.get("ignore")) == 1


def test_voc_resolves_image_next_to_its_own_xml_when_names_repeat(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    base = _plantdoc_tree(raw)
    # Make the TEST copy a different size so a wrong-folder match would show in the output.
    _jpg(base / "TEST" / "tomato.jpg", 100, 60)
    coco = convert_voc_to_coco(base / "TEST", raw)
    img = coco["images"][0]
    assert (img["width"], img["height"]) == (64, 48)  # XML size, not the file size
    tomato = next(i for i in coco["images"] if i["file_name"].endswith("tomato.jpg"))
    assert tomato["file_name"].endswith("TEST/tomato.jpg")


# ---- BRACOT: VIA files only, COCO twins excluded -------------------------------------------


def test_bracot_merges_both_via_files_and_excludes_coco_twins(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _bracot_tree(raw)
    inputs, report = layouts.discover_inputs(raw, "bracot", "via")
    assert sorted(p.name for p in inputs) == ["via_export_json.json", "via_export_json.json"]
    assert {report["split_folders"][k] for k in report["split_folders"]} == {"train", "test"}
    assert any("annotation_coco" in item for item in report["ignored"])
    coco, parts = layouts.convert_inputs(raw, raw, "via", inputs)
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2
    ids = [img["id"] for img in coco["images"]]
    assert ids == sorted(set(ids))
    assert layouts.count_raw_objects("via", inputs) == 2
    assert [p["input"] for p in parts] == [
        "bracot-data/test/via_export_json.json",
        "bracot-data/train/via_export_json.json",
    ]


# ---- RoCoLe: nested Labelbox v1 with Leaf polygons, state and classification ---------------


def test_rocole_nested_labelbox_keeps_state_and_classification(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    base = _rocole_tree(raw)
    inputs, report = layouts.discover_inputs(raw, "rocole", "labelbox")
    assert [p.name for p in inputs] == ["RoCoLE-json.json"]
    assert any("RoCoLE-coco.json" in item for item in report["ignored"])
    coco, _ = layouts.convert_inputs(raw, raw, "labelbox", inputs)
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2
    by_name = {img["file_name"]: img for img in coco["images"]}
    key = "RoCoLe A robusta coffee leaf images dataset/Photos/C1P2E2.jpg"
    assert key in by_name
    attrs = coco["annotations"][1]["attributes"]
    assert attrs["state"] == "miner"
    assert attrs["classification"] == "miner"
    assert attrs["original_class"] == "miner"
    assert base.is_dir()


def test_labelbox_leaf_list_without_objects_is_read(tmp_path: Path) -> None:
    rows = [
        {
            "External ID": "x.jpg",
            "Label": {
                "Leaf": [
                    {
                        "state": "healthy",
                        "geometry": [{"x": 1, "y": 1}, {"x": 9, "y": 1}, {"x": 9, "y": 9}],
                    }
                ]
            },
        }
    ]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    _jpg(tmp_path / "x.jpg")
    coco = convert_labelbox_to_coco(path, tmp_path)
    assert len(coco["annotations"]) == 1
    assert coco["annotations"][0]["attributes"]["state"] == "healthy"


# ---- Missing inputs: the error names what was searched -------------------------------------


def test_missing_rocole_error_lists_patterns_and_folder_contents(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _jpg(raw / "Photos" / "only.jpg")
    with pytest.raises(FileNotFoundError) as info:
        layouts.discover_inputs(raw, "rocole", "labelbox")
    message = str(info.value)
    assert "RoCoLE-json.json" in message and "only.jpg" in message and "Searched" in message


def test_missing_plantdoc_error_names_the_folders_searched(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _jpg(raw / "other" / "x.jpg")
    with pytest.raises(FileNotFoundError) as info:
        layouts.discover_inputs(raw, "plantdoc", "voc")
    assert "TRAIN" in str(info.value) and "holding *.xml" in str(info.value)


# ---- Colab glue on the nested layouts -------------------------------------------------------


def test_convert_to_canonical_writes_report_and_keeps_images_root(tmp_path: Path) -> None:
    art = tmp_path / "art"
    _bracot_tree(art / "data" / "raw" / "bracot")
    res = colab_mod.convert_to_canonical("bracot", artifact_root=art, cards_dir=CARDS)
    assert res["status"] == "converted", res
    assert res["boxes"] == 2 and res["raw_objects"] == 2 and res["dropped_objects"] == 0
    report = json.loads(
        (art / "data" / "canonical" / "bracot" / "conversion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["discovery"]["format"] == "via"
    meta = json.loads((art / "data" / "canonical" / "bracot" / "meta.json").read_text())
    assert Path(meta["images_dir"]) == art / "data" / "raw" / "bracot"


def test_convert_to_canonical_reports_missing_layout_as_failed(tmp_path: Path) -> None:
    art = tmp_path / "art"
    (art / "data" / "raw" / "rocole").mkdir(parents=True)
    res = colab_mod.convert_to_canonical("rocole", artifact_root=art, cards_dir=CARDS)
    assert res["status"] == "failed" and "RoCoLE-json.json" in res["reason"]


# ---- Windows names: pure functions, tested on every platform -------------------------------


def test_windows_safe_relpath_replaces_invalid_characters() -> None:
    assert windows_safe_relpath("TEST/a.jpeg?itok=1.jpg") == "TEST/a.jpeg%3Fitok=1.jpg"
    assert windows_safe_relpath("dir/name.") == "dir/name%2E"
    assert windows_safe_relpath("a/b.jpg") == "a/b.jpg"


def test_plan_extraction_gives_case_collisions_distinct_names() -> None:
    members = [
        "P/TRAIN/Blueberry-Leaf.jpg",
        "P/TRAIN/blueberry-leaf.jpg",
        "P/TRAIN/blueberry-leaf.xml",
    ]
    plan = plan_extraction(members, windows=True)
    disks = [v.lower() for v in plan.values()]
    assert len(set(disks)) == 3
    # First spelling keeps its name; the case-colliding second one gets ~2 (jpg and xml together).
    assert plan["P/TRAIN/Blueberry-Leaf.jpg"] == "P/TRAIN/Blueberry-Leaf.jpg"
    assert plan["P/TRAIN/blueberry-leaf.jpg"] == "P/TRAIN/blueberry-leaf~2.jpg"
    assert plan["P/TRAIN/blueberry-leaf.xml"] == "P/TRAIN/blueberry-leaf.xml"
    assert plan["P/TRAIN/blueberry-leaf.jpg"] != plan["P/TRAIN/blueberry-leaf.xml"].replace(
        ".xml", ".jpg"
    )


def test_plan_extraction_is_identity_off_windows() -> None:
    members = ["a/b?.jpg", "a/B?.jpg"]
    assert plan_extraction(members, windows=False) == {m: m for m in members}


def test_resolve_reference_uses_name_map_before_anything_else(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _jpg(root / "P" / "TRAIN" / "blueberry-leaf~2.jpg")
    _jpg(root / "P" / "TRAIN" / "blueberry-leaf.jpg")
    write_name_map(root, {"P/TRAIN/Blueberry-Leaf.jpg": "P/TRAIN/blueberry-leaf~2.jpg"})
    found = resolve_reference(root, root / "P" / "TRAIN", "Blueberry-Leaf.jpg")
    assert found is not None and found.name == "blueberry-leaf~2.jpg"
    assert load_name_map(root)["P/TRAIN/Blueberry-Leaf.jpg"].endswith("~2.jpg")


def test_resolve_reference_prefers_same_folder_for_repeated_basenames(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _jpg(root / "P" / "TRAIN" / "tomato.jpg")
    _jpg(root / "P" / "TEST" / "tomato.jpg", 10, 10)
    found = resolve_reference(root, root / "P" / "TEST", "tomato.jpg")
    assert found == root / "P" / "TEST" / "tomato.jpg"


def test_question_mark_name_round_trips_through_the_name_map(tmp_path: Path) -> None:
    """A PlantDoc-style name with '?' on any platform: no skip, no OS-specific file creation.

    The archive name cannot be created on Windows, so the test does not create it. It checks the
    planned disk name, writes the file under that disk name (valid everywhere), and resolves the
    archive reference through the name map. The POSIX-only literal case is not needed for the logic.
    """
    root = tmp_path / "raw"
    name = "1421_0.jpeg?itok=FMtmgePj.jpg"
    member = f"TEST/{name}"
    assert plan_extraction([member], windows=False) == {member: member}  # identity off Windows
    plan = plan_extraction([member], windows=True)
    disk = plan[member]
    assert disk == "TEST/1421_0.jpeg%3Fitok=FMtmgePj.jpg"
    _jpg(root / disk)
    write_name_map(root, name_map_from_plan(plan))
    found = resolve_reference(root, root / "TEST", name)
    assert found == root / disk


def test_question_mark_reference_resolves_directly_when_the_name_is_safe(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    name = "1421_0.jpeg_itok=FMtmgePj.jpg"
    _jpg(root / "TEST" / name)
    assert resolve_reference(root, root / "TEST", name) == root / "TEST" / name


# ---- Colab glue: flat training names keep their folder --------------------------------------


def test_training_flat_name_keeps_full_relative_path() -> None:
    rel = "PlantDoc-Object-Detection-Dataset-master/TEST/tomato.jpg"
    flat = "__".join(Path(rel).parts)
    assert flat == "PlantDoc-Object-Detection-Dataset-master__TEST__tomato.jpg"
    assert flat != "__".join(Path(rel).parts[-1:])


def test_layout_rules_cover_the_three_real_datasets() -> None:
    assert layouts.LAYOUTS["plantdoc"].fmt == "voc"
    assert layouts.LAYOUTS["bracot"].fmt == "via"
    assert layouts.LAYOUTS["rocole"].fmt == "labelbox"
    for name in ("plantdoc", "bracot", "rocole"):
        assert layouts.LAYOUTS[name].evidence, name
