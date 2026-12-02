"""Where each real dataset keeps its annotations, and how the pieces are merged into one canonical
COCO.

The archives are not flat. Each layout below was read from the real zip (evidence in the comment),
and
every rule states which files it uses and which it deliberately ignores. A dataset that is not in
`LAYOUTS` falls back to the default pattern for its card format. Nothing is found by guessing: when
the
searched patterns match nothing, `FileNotFoundError` lists what was searched and what the folder
holds.

Image file names inside every canonical COCO are relative to the dataset's images root, which is the
extraction folder (`data/raw/<name>`), or `<root>/<images_subdir>` when a layout sets it. Each image
keeps its original annotation file and split folder in `attributes` (`source_annotation`,
`source_split`),
so the dataset's own train/val/test folders are kept as information, not as our split.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from leafbot.data.coco_utils import empty_coco, load_coco, validate_canonical_coco
from leafbot.data.convert.coco import convert_coco_to_canonical
from leafbot.data.convert.labelbox import convert_labelbox_to_coco
from leafbot.data.convert.via import convert_via_to_coco
from leafbot.data.convert.voc import convert_voc_to_coco

SPLIT_FOLDER_NAMES: tuple[str, ...] = ("train", "val", "valid", "test", "trainval")


@dataclass(frozen=True)
class Layout:
    """How to find the annotation inputs of one dataset under its extraction root."""

    fmt: str
    # One discovery rule per input kind. The keys depend on `fmt`:
    #   voc: `dir_names` (case-insensitive folder names that hold XML files)
    # via / labelbox / coco: `file_names` (exact base names, case-insensitive, searched recursively)
    dir_names: tuple[str, ...] = ()
    file_names: tuple[str, ...] = ()
    images_subdir: str | None = None
    evidence: str = ""
    ignored: tuple[str, ...] = field(default=())
    # VOC only: bind each XML to the image with the same file name (stem) when its <filename>
    # names another file. Used where the archive has stale <filename> elements (see blackgram).
    bind_by_stem: bool = False


LAYOUTS: dict[str, Layout] = {
    # PlantDoc GitHub master zip: PlantDoc-Object-Detection-Dataset-master/{TRAIN,TEST}/*.jpg|*.xml
    # (Pascal VOC, the XML <filename> names the JPG next to it). train_labels.csv and
    # test_labels.csv
    # repeat the same boxes; the XML is read because it is the source they were written from.
    "plantdoc": Layout(
        fmt="voc",
        dir_names=("TRAIN", "TEST"),
        evidence="PlantDoc zip: TRAIN/ 2,356 xml + 2,364 jpg, TEST/ 237 xml + 239 jpg",
        ignored=("train_labels.csv", "test_labels.csv (same boxes as the XML)"),
    ),
    # BRACOT Mendeley zip: bracot-data/{train,test}/via_export_json.json (VIA, polygons). The two
    # *_annotation_coco.json files in the same folders describe the same objects (checked: identical
    # image names and boxes within 1 px for all 300 images), so they are not read twice.
    "bracot": Layout(
        fmt="via",
        file_names=("via_export_json.json",),
        evidence="BRACOT zip: train 240 images / 1,318 polygons, test 60 / 344",
        ignored=("train_annotation_coco.json", "test_annotation_coco.json (same objects as VIA)"),
    ),
    # RoCoLe zip: "RoCoLe A robusta coffee leaf images dataset/Annotations/RoCoLE-json.json" is the
    # Labelbox v1 export with one leaf polygon per row, its disease state and the classification,
    # and
    # External ID = the JPG name in Photos/. RoCoLE-coco.json uses storage URLs as file names and
    # string
    # image ids, so the COCO converter cannot read it as is; the VOC tar and the CSV hold the same
    # 1,560
    # objects (VOC tar: 1,560 objects in 1,560 XML files).
    "rocole": Layout(
        fmt="labelbox",
        file_names=("RoCoLE-json.json",),
        evidence="RoCoLe zip: 1,560 Labelbox rows, 1 Leaf polygon each, Photos/ holds 1,560 jpg",
        ignored=(
            "RoCoLE-coco.json (URL file names, string ids)",
            "RoCoLE-csv.csv and RoCoLe-voc.tar.gz (same 1,560 objects)",
            "RoCoLe-classes.xlsx (class table)",
        ),
    ),
    # Black gram Mendeley zip: Dataset/Dataset/Images (587 JPG, 1024x1024) and three annotation
    # copies of the same 4,771 boxes: VOC XML (integer corners, object names LA/LB/LC), YOLO txt
    # (normalised, Labels.txt holds the class names) and one labels.csv. The XML is read because it
    # has integer corners and names every object. Checked on the archive: the YOLO boxes equal the
    # XML boxes exactly (0 px, same 4,771 objects); the CSV is 1 px off on 539 images (48 exact).
    # Seven XML files (BG0581 to BG0587) name a different JPG in <filename> (the next number), so
    # each XML is bound to the image with its own file name (bind_by_stem).
    "blackgram": Layout(
        fmt="voc",
        dir_names=("VOC XML format",),
        bind_by_stem=True,
        evidence=(
            "blackgram zip: Dataset/Dataset/Annotations/VOC XML format/*.xml, 587 files, 4,771 "
            "objects; Images/ holds 587 JPG"
        ),
        ignored=(
            "YOLO format/*.txt (same boxes, normalised; Labels.txt holds the class names)",
            "Single CSV file/labels.csv (same boxes, 4,771 rows, 1 px rounding)",
        ),
    ),
    # SoyCotton figshare zip (published layout, not yet checked against the archive; the zip was
    # not on disk when this was written): annotations/coco.json with RLE masks, 640 PNG 1600x1200,
    # classes soybean and cotton leaves. The COCO converter turns each mask into a polygon.
    "soycotton": Layout(
        fmt="coco",
        file_names=("coco.json",),
        evidence=(
            "published layout (figshare 28466636 v3): annotations/coco.json with RLE masks, "
            "7,221 soybean and 5,190 cotton leaf masks; not verified against the archive"
        ),
    ),
    # Local captures: no real leaf_local archive has been inspected yet, so no layout details are
    # claimed here. Discovery uses coco.json anywhere under the extraction folder; images are
    # resolved from the extraction root (see docs/DATA.md).
    "leaf_local": Layout(
        fmt="coco",
        file_names=("coco.json",),
        evidence="not verified against a real archive",
    ),
}

# Patterns used when a card has no explicit layout (kept small on purpose: a new dataset gets an
# explicit `LAYOUTS` entry once its real zip has been inspected).
DEFAULT_RULES: dict[str, tuple[str, ...]] = {
    "voc": ("dir:xml",),
    "via": ("file:*via*.json",),
    "labelbox": ("file:*labelbox*.json",),
    "coco": ("file:coco.json", "file:*annotation*.json"),
}


def _iter_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def _split_of(path: Path, root: Path) -> str | None:
    """The dataset's own split folder for an annotation file (train, val, test), if there is one."""
    # A folder input (VOC) is its own split folder; a file input is judged by its parent folders.
    is_folder = path.is_dir()
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    parts = rel_parts if is_folder else rel_parts[:-1]
    for part in reversed(parts):
        if part.lower() in SPLIT_FOLDER_NAMES:
            return part.lower()
    return None


def discover_inputs(
    raw_root: str | Path, dataset: str, fmt: str
) -> tuple[list[Path], dict[str, Any]]:
    """Find the annotation inputs for `dataset` under `raw_root`. Returns (inputs, discovery
    report).

    For `voc` the inputs are folders holding XML files; for the other formats they are files.
    Raises FileNotFoundError, with the searched patterns, when nothing matches.
    """
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"[{dataset}] extraction folder not found: {root}")
    layout = LAYOUTS.get(dataset)
    searched: list[str] = []
    inputs: list[Path] = []
    excluded: list[str] = list(layout.ignored) if layout else []
    if fmt == "voc":
        wanted = {d.lower() for d in layout.dir_names} if layout and layout.dir_names else None
        shown = sorted(layout.dir_names) if layout and layout.dir_names else "any folder"
        searched.append(f"dirs named {shown} holding *.xml")
        xml_dirs = sorted({p.parent for p in root.rglob("*.xml") if p.is_file()})
        inputs = [d for d in xml_dirs if wanted is None or d.name.lower() in wanted]
    else:
        names = {n.lower() for n in layout.file_names} if layout and layout.file_names else None
        if names is None:
            rules = DEFAULT_RULES.get(fmt, ())
            searched.append(f"default rules for {fmt}: {', '.join(rules) or 'none'}")
            for rule in rules:
                kind, _, pattern = rule.partition(":")
                if kind == "file":
                    for path in _iter_files(root):
                        if path.name.lower() and _matches(path.name.lower(), pattern.lower()):
                            inputs.append(path)
                    if inputs:
                        break
        else:
            shown_files = (
                sorted(layout.file_names) if layout and layout.file_names else sorted(names or [])
            )
            searched.append(f"files named {shown_files} anywhere under the folder")
            inputs = [p for p in _iter_files(root) if p.name.lower() in names]
    inputs = sorted(set(inputs))
    if not inputs:
        present = sorted({p.name for p in _iter_files(root)})[:25]
        raise FileNotFoundError(
            f"[{dataset}] no {fmt} annotation input found under {root}. Searched: "
            f"{'; '.join(searched)}. The folder contains (first 25 names): {present}"
        )
    report = {
        "dataset": dataset,
        "format": fmt,
        "inputs": [str(p.relative_to(root)).replace("\\", "/") for p in inputs],
        "split_folders": {
            str(p.relative_to(root)).replace("\\", "/"): _split_of(p, root) for p in inputs
        },
        "searched": searched,
        "ignored": excluded,
    }
    return inputs, report


def _matches(name: str, pattern: str) -> bool:
    regex = "^" + re.escape(pattern).replace("\\*", ".*") + "$"
    return re.match(regex, name) is not None


def count_raw_objects(fmt: str, inputs: list[Path]) -> int:
    """Objects in the source files, before conversion (to reconcile the canonical box count)."""
    total = 0
    if fmt == "voc":
        import xml.etree.ElementTree as ET

        for folder in inputs:
            for xml_path in folder.rglob("*.xml"):
                total += len(ET.parse(xml_path).getroot().findall("object"))
        return total
    for path in inputs:
        if fmt == "via":
            raw = json.loads(path.read_text(encoding="utf-8"))
            meta = raw.get("_via_img_metadata", raw) if isinstance(raw, dict) else {}
            for entry in meta.values() if isinstance(meta, dict) else []:
                regions = entry.get("regions") if isinstance(entry, dict) else None
                regions = list(regions.values()) if isinstance(regions, dict) else (regions or [])
                total += len(regions)
        elif fmt == "labelbox":
            rows = json.loads(path.read_text(encoding="utf-8"))
            for row in rows if isinstance(rows, list) else [rows]:
                label = row.get("Label") if isinstance(row, dict) else None
                if isinstance(label, dict):
                    total += len(label.get("objects") or []) + len(label.get("Leaf") or [])
        elif fmt == "coco":
            total += len(load_coco(path).get("annotations", []))
    return total


_CONVERTERS: dict[str, Callable[..., dict[str, Any]]] = {
    "voc": lambda src, root: convert_voc_to_coco(src, root),
    "via": lambda src, root: convert_via_to_coco(src, root),
    "labelbox": lambda src, root: convert_labelbox_to_coco(src, root),
    "coco": lambda src, root: convert_coco_to_canonical(src, root),
}


def convert_inputs(
    raw_root: str | Path,
    images_root: str | Path,
    fmt: str,
    inputs: list[Path],
    *,
    bind_by_stem: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert each input and merge into one canonical COCO with unique ids.

    `raw_root` is the extraction folder (used for the reported input paths), `images_root` is what
    canonical `file_name` values are relative to. `bind_by_stem` is passed to the VOC converter
    (see `Layout.bind_by_stem`). Returns (merged COCO, per-input summaries).
    """
    root = Path(raw_root)
    img_root = Path(images_root)
    if fmt not in _CONVERTERS:
        raise ValueError(f"No converter for format {fmt!r}")
    convert_one: Callable[[Path, Path], dict[str, Any]]
    if fmt == "voc":
        convert_one = partial(convert_voc_to_coco, bind_by_stem=bind_by_stem)
    else:
        convert_one = _CONVERTERS[fmt]
    merged = empty_coco("Merged real-archive annotations (canonical single-class leaf)")
    summaries: list[dict[str, Any]] = []
    image_offset = 0
    ann_offset = 0
    for src in inputs:
        part = convert_one(src, img_root)
        rel_src = str(src.relative_to(root)).replace("\\", "/")
        split = _split_of(src, root)
        id_map: dict[int, int] = {}
        for img in part.get("images", []):
            image_offset += 1
            id_map[int(img["id"])] = image_offset
            attrs = dict(img.get("attributes") or {})
            attrs["source_annotation"] = rel_src
            if split:
                attrs["source_split"] = split
            merged["images"].append({**img, "id": image_offset, "attributes": attrs})
        for ann in part.get("annotations", []):
            ann_offset += 1
            merged["annotations"].append(
                {**ann, "id": ann_offset, "image_id": id_map.get(int(ann["image_id"]), -1)}
            )
        summaries.append(
            {
                "input": rel_src,
                "split_folder": split,
                "images": len(part.get("images", [])),
                "boxes": len(part.get("annotations", [])),
            }
        )
    problems = validate_canonical_coco(merged)
    if problems:
        raise ValueError(f"merged canonical COCO is invalid: {problems[:3]}")
    return merged, summaries


def bind_by_stem_for(dataset: str) -> bool:
    """Whether the dataset's layout binds VOC XML files to images by file name (see `Layout`)."""
    layout = LAYOUTS.get(dataset)
    return bool(layout and layout.bind_by_stem)


def images_root_for(raw_root: str | Path, dataset: str) -> Path:
    """Folder that canonical file names are relative to (the extraction root, or its images
    subfolder)."""
    layout = LAYOUTS.get(dataset)
    base = Path(raw_root)
    if layout and layout.images_subdir:
        return base / layout.images_subdir
    return base
