"""COCO -> RF-DETR & MMDetection exporters, round-trip importer, and Drive push (P2.6)."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import yaml

from leafbot.data._io import (
    atomic_copy,
    atomic_write_text,
    resolve_artifact_root,
    verify_sha256sums,
    write_sha256sums,
)
from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    empty_coco,
    load_coco,
    save_coco,
)


@dataclass(frozen=True)
class CocoExportResult:
    """Summary of an RF-DETR or MMDetection export."""

    fmt: Literal["rfdetr", "mmdet"]
    out_dir: Path
    split_name: str
    annotations_json: Path
    num_images: int
    num_negatives: int
    num_boxes: int


@dataclass(frozen=True)
class PushResult:
    """Result of `leafbot data push` packaging exports with `SHA256SUMS`."""

    dataset_version: str
    export_root: Path
    archives: list[Path]
    sha256sums: Path
    verified: bool


def _unique_flat_name(file_name: str) -> str:
    parts = [p for p in Path(file_name).parts if p not in {".", "..", "/", "\\"}]
    return "__".join(parts)


def _copy_or_resize(
    src_path: Path,
    dst_path: Path,
    *,
    max_long_side: int | None,
) -> tuple[int, int, int, int]:
    """Copy or resize image; return `(orig_w, orig_h, out_w, out_h)`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {src_path}")
    orig_h, orig_w = img.shape[:2]
    long_side = max(orig_w, orig_h)
    if max_long_side is None or long_side <= max_long_side:
        shutil.copy2(src_path, dst_path)
        return int(orig_w), int(orig_h), int(orig_w), int(orig_h)

    scale = float(max_long_side) / float(long_side)
    out_w = max(1, int(round(orig_w * scale)))
    out_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(dst_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise RuntimeError(f"Failed to write resized image: {dst_path}")
    return int(orig_w), int(orig_h), out_w, out_h


def _scale_segmentation(seg: Any, sx: float, sy: float) -> Any:
    if not isinstance(seg, list):
        return seg
    scaled: list[list[float]] = []
    for poly in seg:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        pts: list[float] = []
        for idx in range(0, len(poly), 2):
            pts.append(round(float(poly[idx]) * sx, 2))
            pts.append(round(float(poly[idx + 1]) * sy, 2))
        scaled.append(pts)
    return scaled


def _build_scaled_coco_export(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    img_out_dir: Path,
    *,
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
    description: str = "Leafbot COCO export",
) -> tuple[dict[str, Any], int, int, int]:
    coco = load_coco(coco_or_path) if not isinstance(coco_or_path, dict) else coco_or_path
    img_root = Path(images_dir)
    img_out_dir.mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if int(ann.get("ignore", 0)) != 0:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    out_coco = empty_coco(description)
    next_img_id = 1
    next_ann_id = 1
    written_names: set[str] = set()

    for img_meta in coco.get("images", []):
        rel_name = str(img_meta["file_name"])
        src_img = img_root / rel_name
        if not src_img.is_file():
            alt = img_root / Path(rel_name).name
            if alt.is_file():
                src_img = alt
            else:
                raise FileNotFoundError(f"COCO image not found: {src_img}")

        flat_name = _unique_flat_name(rel_name)
        dst_img = img_out_dir / flat_name
        orig_w, orig_h, out_w, out_h = _copy_or_resize(
            src_img,
            dst_img,
            max_long_side=max_long_side,
        )
        written_names.add(flat_name)
        meta_w = float(img_meta.get("width") or orig_w)
        meta_h = float(img_meta.get("height") or orig_h)
        sx = out_w / meta_w if meta_w > 0 else 1.0
        sy = out_h / meta_h if meta_h > 0 else 1.0

        out_coco["images"].append(
            {
                "id": next_img_id,
                "file_name": flat_name,
                "width": out_w,
                "height": out_h,
            }
        )

        for ann in anns_by_img.get(int(img_meta["id"]), []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            nbx = round(bx * sx, 2)
            nby = round(by * sy, 2)
            nbw = round(bw * sx, 2)
            nbh = round(bh * sy, 2)
            if nbw <= 0.0 or nbh <= 0.0:
                continue
            new_ann: dict[str, Any] = {
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": LEAF_CATEGORY_ID,
                "bbox": [nbx, nby, nbw, nbh],
                "area": round(float(ann.get("area") or (bw * bh)) * sx * sy, 2),
                "iscrowd": int(ann.get("iscrowd", 0)),
            }
            if ann.get("segmentation"):
                new_ann["segmentation"] = _scale_segmentation(ann["segmentation"], sx, sy)
            if ann.get("attributes"):
                new_ann["attributes"] = dict(ann["attributes"])
            out_coco["annotations"].append(new_ann)
            next_ann_id += 1

        next_img_id += 1

    num_negatives = 0
    for neg_item in negative_images or []:
        neg_path = Path(neg_item)
        if not neg_path.is_file():
            raise FileNotFoundError(f"Negative image not found: {neg_path}")
        flat_name = f"neg__{neg_path.name}"
        if flat_name in written_names:
            flat_name = f"neg_{num_negatives:04d}__{neg_path.name}"
        dst_img = img_out_dir / flat_name
        _, _, out_w, out_h = _copy_or_resize(neg_path, dst_img, max_long_side=max_long_side)
        out_coco["images"].append(
            {
                "id": next_img_id,
                "file_name": flat_name,
                "width": out_w,
                "height": out_h,
            }
        )
        written_names.add(flat_name)
        next_img_id += 1
        num_negatives += 1

    num_pos_images = len(coco.get("images", []))
    return out_coco, num_pos_images, num_negatives, len(out_coco["annotations"])


def export_coco_to_rfdetr(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    split_name: str = "train",
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
) -> CocoExportResult:
    """Export canonical COCO JSON into RF-DETR (Roboflow COCO) directory layout.

    Layout: `<out_dir>/<split>/_annotations.coco.json` + images in `<out_dir>/<split>/`.
    Note: RF-DETR uses `valid` for validation by default; `val` is mapped to `valid`.
    """
    rfdetr_split = "valid" if split_name == "val" else split_name
    dest = Path(out_dir)
    split_dir = dest / rfdetr_split

    out_coco, num_imgs, num_negs, num_boxes = _build_scaled_coco_export(
        coco_or_path,
        images_dir,
        split_dir,
        negative_images=negative_images,
        max_long_side=max_long_side,
        description=f"RF-DETR COCO export ({rfdetr_split})",
    )
    ann_path = save_coco(out_coco, split_dir / "_annotations.coco.json")
    return CocoExportResult(
        fmt="rfdetr",
        out_dir=dest,
        split_name=rfdetr_split,
        annotations_json=ann_path,
        num_images=num_imgs,
        num_negatives=num_negs,
        num_boxes=num_boxes,
    )


def export_coco_to_mmdet(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    split_name: str = "train",
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
) -> CocoExportResult:
    """Export canonical COCO JSON into MMDetection CocoDataset directory layout.

    Layout: `<out_dir>/images/<split>/` + `<out_dir>/annotations/instances_<split>.json`
    + `mmdet_metainfo.yaml`.
    """
    dest = Path(out_dir)
    img_split_dir = dest / "images" / split_name
    out_coco, num_imgs, num_negs, num_boxes = _build_scaled_coco_export(
        coco_or_path,
        images_dir,
        img_split_dir,
        negative_images=negative_images,
        max_long_side=max_long_side,
        description=f"MMDetection COCO export ({split_name})",
    )
    ann_path = save_coco(out_coco, dest / "annotations" / f"instances_{split_name}.json")
    meta_path = dest / "mmdet_metainfo.yaml"
    atomic_write_text(
        meta_path,
        yaml.safe_dump(
            {
                "dataset_type": "CocoDataset",
                "metainfo": {"classes": ["leaf"]},
                "data_root": str(dest.resolve()),
            },
            sort_keys=False,
        ),
    )
    return CocoExportResult(
        fmt="mmdet",
        out_dir=dest,
        split_name=split_name,
        annotations_json=ann_path,
        num_images=num_imgs,
        num_negatives=num_negs,
        num_boxes=num_boxes,
    )


def import_coco_export(
    export_dir: str | Path,
    *,
    fmt: Literal["rfdetr", "mmdet"],
    split_name: str = "train",
) -> dict[str, Any]:
    """Re-import an RF-DETR or MMDetection export into canonical COCO JSON."""
    root = Path(export_dir)
    if fmt == "rfdetr":
        rf_split = "valid" if split_name == "val" else split_name
        ann_path = root / rf_split / "_annotations.coco.json"
    elif fmt == "mmdet":
        ann_path = root / "annotations" / f"instances_{split_name}.json"
    else:
        raise ValueError(f"Unsupported COCO export format: {fmt!r}")
    return load_coco(ann_path)


def _zip_directory(src_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(src_dir).as_posix()
                zf.write(file_path, arcname=arcname)
    return zip_path


def push_dataset_export(
    src_dir: str | Path,
    dataset_version: str,
    *,
    artifact_root: str | Path | None = None,
) -> PushResult:
    """Zip dataset export(s) and atomically push to `$ARTIFACT_ROOT/data/exports/<version>/`.

    If `src_dir` contains format subdirectories (`coco`, `yolo`, `rfdetr`, `mmdet`), each is
    zipped as `<dataset_version>_<fmt>.zip`; otherwise `src_dir` is zipped as
    `<dataset_version>.zip`. Writes and verifies `SHA256SUMS`.
    """
    src = Path(src_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Export source directory not found: {src}")

    root = resolve_artifact_root(artifact_root)
    export_root = root / "data" / "exports" / dataset_version
    export_root.mkdir(parents=True, exist_ok=True)

    known_subdirs = [name for name in ("coco", "yolo", "rfdetr", "mmdet") if (src / name).is_dir()]
    targets: list[tuple[str, Path]] = (
        [(f"{dataset_version}_{name}.zip", src / name) for name in known_subdirs]
        if known_subdirs
        else [(f"{dataset_version}.zip", src)]
    )

    archives: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="leafbot_push_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for zip_name, folder in targets:
            local_zip = _zip_directory(folder, tmp_dir / zip_name)
            dest_zip = atomic_copy(local_zip, export_root / zip_name)
            archives.append(dest_zip)

    sums_path = write_sha256sums(archives, export_root / "SHA256SUMS", base_dir=export_root)
    verified, errors = verify_sha256sums(sums_path, base_dir=export_root)
    if not verified:
        raise RuntimeError(f"Export SHA256SUMS verification failed: {errors}")

    return PushResult(
        dataset_version=dataset_version,
        export_root=export_root,
        archives=archives,
        sha256sums=sums_path,
        verified=verified,
    )
