"""Black gram and SoyCotton converters, RLE masks, and damaged-archive handling (synthetic only).

The fixtures copy the real folder names and file shapes (blackgram: `Dataset/Dataset/` with
`Images`, `Annotations/VOC XML format`, `Annotations/YOLO format`,
`Annotations/Single CSV file`; SoyCotton: `annotations/coco.json` with RLE masks). No real
archive is read here: the real run is the `real_data` test in
tests/e2e/test_real_data_zips.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from pycocotools import mask as mask_utils

from leafbot.data import colab as colab_mod
from leafbot.data.coco_utils import validate_canonical_coco
from leafbot.data.convert import layouts
from leafbot.data.convert.rle import decode_compressed_counts, rle_to_mask, rle_to_polygons
from leafbot.data.convert.voc import convert_voc_to_coco
from leafbot.data.download import load_dataset_card

CARDS = Path(__file__).resolve().parents[2] / "datasets"


# ---------------------------------------------------------------- helpers


def _image(path: Path, w: int = 64, h: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 180, dtype=np.uint8))


def _xml(path: Path, filename: str, w: int, h: int, objects: list[tuple]) -> None:
    parts = [
        "<annotation>",
        f"<filename>{filename}</filename>",
        f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>",
    ]
    for name, xmin, ymin, xmax, ymax in objects:
        parts.append(
            f"<object><name>{name}</name><truncated>0</truncated><difficult>0</difficult>"
            f"<bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax>"
            f"<ymax>{ymax}</ymax></bndbox></object>"
        )
    parts.append("</annotation>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _blackgram_raw(art: Path) -> Path:
    """A synthetic copy of the real black gram folder layout, already extracted."""
    base = art / "data" / "raw" / "blackgram" / "Dataset" / "Dataset"
    for stem in ("BG0001", "BG0002", "BG0003"):
        _image(base / "Images" / f"{stem}.jpg")
    xml_dir = base / "Annotations" / "VOC XML format"
    _xml(
        xml_dir / "BG0001.xml", "BG0001.jpg", 64, 48, [("LA", 2, 3, 20, 30), ("LB", 30, 10, 60, 40)]
    )
    # Stale <filename>: this XML is BG0002's own annotation, but it names BG0003.jpg.
    _xml(xml_dir / "BG0002.xml", "BG0003.jpg", 64, 48, [("LC", 5, 5, 25, 20)])
    _xml(xml_dir / "BG0003.xml", "BG0003.jpg", 64, 48, [("LA", 1, 1, 10, 10)])
    # Distractors: the YOLO and CSV copies must not be read as well (they would add rows).
    yolo = base / "Annotations" / "YOLO format"
    yolo.mkdir(parents=True, exist_ok=True)
    (yolo / "BG0001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (yolo / "Labels.txt").write_text("LA\nLB\nLC\n", encoding="utf-8")
    csv_dir = base / "Annotations" / "Single CSV file"
    csv_dir.mkdir(parents=True, exist_ok=True)
    (csv_dir / "labels.csv").write_text(
        "label_name,bbox_x,bbox_y,bbox_width,bbox_height,image_name,image_width,image_height\n"
        "LA,0,0,5,5,BG0001.jpg,64,48\n",
        encoding="utf-8",
    )
    return art / "data" / "raw" / "blackgram"


def _rect_mask() -> np.ndarray:
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[5:20, 10:30] = 1
    mask[30:40, 40:60] = 1
    return mask


def _uncompressed(mask: np.ndarray) -> dict:
    """COCO uncompressed RLE: run lengths of a column-major mask, starting with background."""
    flat = mask.flatten(order="F")
    runs: list[int] = []
    value = 0
    count = 0
    for px in flat:
        if int(px) == value:
            count += 1
        else:
            runs.append(count)
            value = int(px)
            count = 1
    runs.append(count)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": runs}


def _encode(mask: np.ndarray) -> dict:
    """Compressed COCO RLE (pycocotools), as JSON-safe text."""
    rle = mask_utils.encode(np.asfortranarray(mask))
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": rle["counts"].decode("ascii"),
    }


def _write_card(cards: Path, name: str, **extra: object) -> None:
    card = {
        "name": name,
        "group": "A",
        "task": "T1",
        "format": "voc",
        "license": "CC BY 4.0",
        "version": "1",
        "manual_download": True,
        "manual_instructions": "upload it",
        **extra,
    }
    cards.mkdir(parents=True, exist_ok=True)
    (cards / f"{name}.yaml").write_text(yaml.safe_dump(card), encoding="utf-8")


def _zip_bytes(path: Path, payload: str = "x") -> Path:
    import zipfile

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Dataset/Dataset/readme.txt", payload * 2000)
    return path


# ---------------------------------------------------------------- black gram: layout and binding


def test_blackgram_reads_only_the_voc_xml_and_binds_stale_filenames(tmp_path: Path) -> None:
    art = tmp_path / "art"
    _blackgram_raw(art)
    result = colab_mod.convert_to_canonical("blackgram", artifact_root=art, cards_dir=CARDS)
    assert result["status"] == "converted", result
    assert result["inputs"] == ["Dataset/Dataset/Annotations/VOC XML format"]
    assert (result["images"], result["boxes"]) == (3, 4)  # 2 + 1 + 1; the CSV row is not read
    assert result["dropped_objects"] == 0

    coco = json.loads((art / "data/canonical/blackgram/coco.json").read_text(encoding="utf-8"))
    assert validate_canonical_coco(coco) == []
    by_name = {img["file_name"]: img for img in coco["images"]}
    bg2 = by_name["Dataset/Dataset/Images/BG0002.jpg"]
    assert bg2["attributes"]["xml_filename"] == "BG0003.jpg"
    boxes = [a for a in coco["annotations"] if a["image_id"] == bg2["id"]]
    assert [(a["attributes"]["original_class"], a["bbox"]) for a in boxes] == [
        ("LC", [5, 5, 20, 15])
    ]

    report = json.loads(
        (art / "data/canonical/blackgram/conversion_report.json").read_text("utf-8")
    )
    assert report["stale_xml_filename_images"] == [
        {"file_name": "Dataset/Dataset/Images/BG0002.jpg", "xml_filename": "BG0003.jpg"}
    ]


def test_default_voc_binding_would_put_a_stale_xml_on_the_wrong_image(tmp_path: Path) -> None:
    """Why `bind_by_stem` exists: the default reads <filename> and mixes up the two images."""
    art = tmp_path / "art"
    raw = _blackgram_raw(art)
    xml_dir = raw / "Dataset" / "Dataset" / "Annotations" / "VOC XML format"
    images_root = raw
    coco = convert_voc_to_coco(xml_dir, images_root)
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    lc = [a for a in coco["annotations"] if a["attributes"]["original_class"] == "LC"]
    assert names[lc[0]["image_id"]] == "Dataset/Dataset/Images/BG0003.jpg"  # wrong image


def test_bind_by_stem_is_a_per_dataset_layout_rule() -> None:
    assert layouts.bind_by_stem_for("blackgram") is True
    assert layouts.bind_by_stem_for("plantdoc") is False
    assert layouts.bind_by_stem_for("unknown_name") is False
    assert layouts.LAYOUTS["blackgram"].fmt == "voc"


# ---------------------------------------------------------------- RLE masks


def test_rle_decoder_matches_pycocotools_for_compressed_and_uncompressed() -> None:
    rng = np.random.default_rng(7)
    masks = [
        _rect_mask(),
        (rng.random((48, 64)) > 0.7).astype(np.uint8),
        np.zeros((9, 5), np.uint8),
    ]
    for mask in masks:
        compressed = _encode(mask)
        assert np.array_equal(rle_to_mask(compressed), mask)
        assert np.array_equal(rle_to_mask(_uncompressed(mask)), mask)
        assert decode_compressed_counts(compressed["counts"]) == _uncompressed(mask)["counts"]


def test_rle_to_polygons_gives_tight_box_area_and_one_polygon_per_blob() -> None:
    polygons, box, area = rle_to_polygons(_encode(_rect_mask()))
    assert box == (10.0, 5.0, 50.0, 35.0)
    assert area == 500.0
    assert len(polygons) == 2
    assert all(len(p) >= 6 for p in polygons)


def test_rle_rejects_runs_that_do_not_cover_the_size() -> None:
    with pytest.raises(ValueError, match="cover"):
        rle_to_mask({"size": [4, 4], "counts": [3, 2]})


# ---------------------------------------------------------------- SoyCotton: COCO with RLE masks


def _soycotton_raw(art: Path) -> Path:
    base = art / "data" / "raw" / "soycotton" / "SoyCotton"
    (base / "annotations").mkdir(parents=True, exist_ok=True)
    _image(base / "images" / "S001.png", 64, 48)
    _image(base / "images" / "S002.png", 64, 48)
    m1 = _rect_mask()
    m2 = np.zeros((48, 64), dtype=np.uint8)
    m2[0:8, 0:8] = 1
    m3 = np.zeros((48, 64), dtype=np.uint8)
    m3[20:30, 30:50] = 1
    coco = {
        "images": [
            {
                "id": 1,
                "file_name": "S001.png",
                "width": 64,
                "height": 48,
            },  # name only: found by search
            {"id": 2, "file_name": "images/S002.png", "width": 64, "height": 48},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": _encode(m1),
                "bbox": [10, 5, 50, 35],
                "area": 500,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "segmentation": _encode(m2),
                "bbox": [0, 0, 8, 8],
                "area": 64,
                "iscrowd": 0,
            },
            # No box in the JSON: the box comes from the mask.
            {"id": 3, "image_id": 2, "category_id": 2, "segmentation": _encode(m3), "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "soybean"}, {"id": 2, "name": "cotton"}],
    }
    (base / "annotations" / "coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return art / "data" / "raw" / "soycotton"


def test_soycotton_converts_rle_masks_to_polygons_and_keeps_the_species(tmp_path: Path) -> None:
    art = tmp_path / "art"
    _soycotton_raw(art)
    result = colab_mod.convert_to_canonical("soycotton", artifact_root=art, cards_dir=CARDS)
    assert result["status"] == "converted", result
    assert result["inputs"] == ["SoyCotton/annotations/coco.json"]
    assert (result["images"], result["boxes"]) == (2, 3)
    coco = json.loads((art / "data/canonical/soycotton/coco.json").read_text(encoding="utf-8"))
    assert validate_canonical_coco(coco) == []
    files = sorted(img["file_name"] for img in coco["images"])
    assert files == ["SoyCotton/images/S001.png", "SoyCotton/images/S002.png"]
    anns = {a["id"]: a for a in coco["annotations"]}
    assert {a["attributes"]["original_class"] for a in anns.values()} == {"soybean", "cotton"}
    for ann in anns.values():
        assert isinstance(ann["segmentation"], list) and ann["segmentation"]
        assert ann["attributes"]["segmentation_source"] == "rle"
    assert anns[3]["bbox"] == [30.0, 20.0, 20.0, 10.0]  # from the mask, not from the JSON
    assert anns[1]["bbox"] == [10.0, 5.0, 50.0, 35.0]


def test_coco_layout_reads_soycotton_annotation_under_any_folder(tmp_path: Path) -> None:
    art = tmp_path / "art"
    _soycotton_raw(art)
    report = colab_mod.convert_to_canonical("soycotton", artifact_root=art, cards_dir=CARDS)
    discovery = json.loads(
        (art / "data/canonical/soycotton/conversion_report.json").read_text(encoding="utf-8")
    )["discovery"]
    assert discovery["inputs"] == ["SoyCotton/annotations/coco.json"]
    assert report["status"] == "converted"


# ---------------------------------------------------------------- cards


def test_cards_pin_the_expected_archive_sizes_and_checksums() -> None:
    expected_sizes = {
        "plantdoc": 994774747,
        "rocole": 2245588288,
        "bracot": 1232829574,
        "blackgram": 73637452,
        "soycotton": 271333076,
    }
    for name, size in expected_sizes.items():
        assert load_dataset_card(name, cards_dir=CARDS).expected_zip_bytes == size, name
    blackgram = load_dataset_card("blackgram", cards_dir=CARDS)
    assert blackgram.files[0].filename == "blackgram.zip"
    assert blackgram.files[0].sha256 == (
        "a92cc6fe1753f365471e0834708d261c53328bb5cbfa9d4e4b86279192afd3a8"
    )
    soy = load_dataset_card("soycotton", cards_dir=CARDS)
    assert soy.manual_download is True
    assert soy.files[0].filename == "soycotton.zip"
    assert soy.files[0].md5 == "843740e2c003d395dd42cd7dbb68c90b"
    assert soy.homepage == "https://doi.org/10.6084/m9.figshare.28466636"
    assert soy.format == "coco" and soy.license == "CC BY 4.0"
    assert blackgram.expected_images == 587 and blackgram.expected_annotations == 4771


# ---------------------------------------------------------------- damaged archives


def test_locate_reports_size_mismatch_with_advice_and_extracts_nothing(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    _write_card(cards, "sized", expected_zip_bytes=999_999)
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    zip_path = _zip_bytes(uploads / "sized.zip")
    art = tmp_path / "art"
    result = colab_mod.locate_dataset(
        "sized", upload_dir=uploads, artifact_root=art, cards_dir=cards
    )
    assert result["status"] == "size_mismatch"
    assert result["file_bytes"] == zip_path.stat().st_size
    assert result["expected_bytes"] == 999_999
    assert "!cp" in result["advice"]
    assert "data_zips/sized.zip" in result["advice"]
    assert not (art / "data" / "raw" / "sized").exists()


def test_truncated_zip_without_a_pinned_size_is_bad_zip_and_leaves_no_folder(
    tmp_path: Path,
) -> None:
    cards = tmp_path / "cards"
    _write_card(cards, "cut")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    full = _zip_bytes(uploads / "cut.zip")
    data = full.read_bytes()
    full.write_bytes(data[: len(data) // 2])  # the end-of-archive record is gone
    art = tmp_path / "art"
    result = colab_mod.locate_dataset("cut", upload_dir=uploads, artifact_root=art, cards_dir=cards)
    assert result["status"] == "bad_zip"
    assert "BadZipFile" in result["reason"]
    assert result["file_bytes"] == len(data) // 2
    assert result["expected_bytes"] is None
    assert not (art / "data" / "raw" / "cut").exists()
    assert not (art / "data" / "raw" / "cut.partial").exists()


def test_same_size_garbage_is_bad_zip_when_the_card_pins_that_size(tmp_path: Path) -> None:
    payload = b"not a zip archive" * 50
    cards = tmp_path / "cards"
    _write_card(cards, "junk", expected_zip_bytes=len(payload))
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "junk.zip").write_bytes(payload)
    art = tmp_path / "art"
    result = colab_mod.locate_dataset(
        "junk", upload_dir=uploads, artifact_root=art, cards_dir=cards
    )
    assert result["status"] == "bad_zip"
    assert result["file_bytes"] == result["expected_bytes"] == len(payload)
    assert not (art / "data" / "raw" / "junk").exists()


def test_interrupted_extraction_is_retried_not_trusted(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    _write_card(cards, "again")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _zip_bytes(uploads / "again.zip")
    art = tmp_path / "art"
    stale = art / "data" / "raw" / "again.partial"
    stale.mkdir(parents=True)
    (stale / "half_written.txt").write_text("from a killed run", encoding="utf-8")
    result = colab_mod.locate_dataset(
        "again", upload_dir=uploads, artifact_root=art, cards_dir=cards
    )
    assert result["status"] == "extracted"
    assert not (art / "data" / "raw" / "again" / "half_written.txt").exists()
    assert (art / "data" / "raw" / "again" / "SOURCE.md").is_file()
    assert not stale.exists()


def test_md5_pin_is_checked_and_recorded(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    zip_path = _zip_bytes(uploads / "pinned_md5.zip")
    real_md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    cards = tmp_path / "cards"
    _write_card(cards, "pinned_md5", files=[{"filename": "pinned_md5.zip", "md5": "0" * 32}])
    art = tmp_path / "art"
    bad = colab_mod.locate_dataset(
        "pinned_md5", upload_dir=uploads, artifact_root=art, cards_dir=cards
    )
    assert bad["status"] == "md5_mismatch"
    assert bad["actual"] == real_md5
    assert not (art / "data" / "raw" / "pinned_md5").exists()

    _write_card(cards, "pinned_md5", files=[{"filename": "pinned_md5.zip", "md5": real_md5}])
    good = colab_mod.locate_dataset(
        "pinned_md5", upload_dir=uploads, artifact_root=art, cards_dir=cards
    )
    assert good["status"] == "extracted"
    assert "MD5 verified against the card" in good["sha_note"]


def test_print_locate_result_prints_the_drive_advice(capsys: pytest.CaptureFixture[str]) -> None:
    colab_mod.print_locate_result(
        {
            "name": "rocole",
            "status": "size_mismatch",
            "file": "/content/data_zips/rocole.zip",
            "file_bytes": 10,
            "expected_bytes": 2245588288,
            "advice": colab_mod.upload_advice(
                "rocole", drive_dir="/content/drive/MyDrive/leafbot/data_zips"
            ),
        }
    )
    out = capsys.readouterr().out
    assert "SIZE MISMATCH" in out and "2245588288" in out
    assert (
        '!cp "/content/drive/MyDrive/leafbot/data_zips/rocole.zip" "/content/data_zips/rocole.zip"'
        in out
    )
    assert "Nothing was extracted" in out


def test_copy_zips_from_drive_copies_only_what_is_missing_or_different(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    for name in ("alpha", "beta", "gamma", "delta"):
        _write_card(cards, name)
    drive = tmp_path / "drive"
    upload = tmp_path / "upload"
    drive.mkdir()
    upload.mkdir()
    (drive / "alpha.zip").write_bytes(b"A" * 30)  # missing locally -> copied
    (drive / "beta.zip").write_bytes(b"B" * 40)  # local copy is truncated -> copied again
    (upload / "beta.zip").write_bytes(b"B" * 10)
    (drive / "delta.zip").write_bytes(b"D" * 5)  # identical locally -> left alone
    (upload / "delta.zip").write_bytes(b"D" * 5)
    # gamma is not on Drive at all
    results = colab_mod.copy_zips_from_drive(cards_dir=cards, upload_dir=upload, drive_dir=drive)
    status = {r["name"]: r["status"] for r in results}
    assert {k: status[k] for k in ("alpha", "beta", "delta", "gamma")} == {
        "alpha": "copied",
        "beta": "copied",
        "delta": "up_to_date",
        "gamma": "not_on_drive",
    }
    assert status["leaf_local"] == "not_on_drive"  # the local-captures name is listed too
    assert (upload / "alpha.zip").read_bytes() == b"A" * 30
    assert (upload / "beta.zip").read_bytes() == b"B" * 40
    assert not (upload / "gamma.zip").exists()
