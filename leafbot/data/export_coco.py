"""COCO -> RF-DETR & MMDetection exporters, round-trip importer, and Drive push (P2.6 + P2b)."""

from __future__ import annotations

import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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
from leafbot.data.export_scale import (
    ScalePlan,
    compute_dataset_scale_plan,
    copy_or_scale_image,
    scale_coco_segmentation,
    write_scale_factors_json,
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
    scale_factor: float = 1.0
    scale_factors_json: Path | None = None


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


def _build_scaled_coco_export(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    img_out_dir: Path,
    *,
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
    scale_to_median_leaf_px: float | None = None,
    description: str = "Leafbot COCO export",
) -> tuple[
    dict[str, Any],
    int,
    int,
    int,
    ScalePlan,
    Counter[str],
    Counter[str],
    list[float],
    int,
]:
    coco = load_coco(coco_or_path) if not isinstance(coco_or_path, dict) else coco_or_path
    img_root = Path(images_dir)
    img_out_dir.mkdir(parents=True, exist_ok=True)

    plan = compute_dataset_scale_plan(coco, scale_to_median_leaf_px=scale_to_median_leaf_px)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if int(ann.get("ignore", 0)) != 0:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    out_coco = empty_coco(description)
    next_img_id = 1
    next_ann_id = 1
    written_names: set[str] = set()
    source_res: Counter[str] = Counter()
    output_res: Counter[str] = Counter()
    resulting_short_sides: list[float] = []
    capped_images = 0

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
        orig_w, orig_h, out_w, out_h, capped = copy_or_scale_image(
            src_img,
            dst_img,
            scale_factor=plan.factor,
            max_long_side=max_long_side,
        )
        source_res[f"{orig_w}x{orig_h}"] += 1
        output_res[f"{out_w}x{out_h}"] += 1
        if capped:
            capped_images += 1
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
            resulting_short_sides.append(min(nbw, nbh))
            new_ann: dict[str, Any] = {
                "id": next_ann_id,
                "image_id": next_img_id,
                "category_id": LEAF_CATEGORY_ID,
                "bbox": [nbx, nby, nbw, nbh],
                "area": round(float(ann.get("area") or (bw * bh)) * sx * sy, 2),
                "iscrowd": int(ann.get("iscrowd", 0)),
            }
            if ann.get("segmentation"):
                new_ann["segmentation"] = scale_coco_segmentation(
                    ann["segmentation"],
                    sx,
                    sy,
                    out_w,
                    out_h,
                )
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
        _, _, out_w, out_h, _ = copy_or_scale_image(
            neg_path,
            dst_img,
            scale_factor=plan.factor,
            max_long_side=max_long_side,
        )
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
    return (
        out_coco,
        num_pos_images,
        num_negatives,
        len(out_coco["annotations"]),
        plan,
        source_res,
        output_res,
        resulting_short_sides,
        capped_images,
    )


def export_coco_to_rfdetr(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    split_name: str = "train",
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
    scale_to_median_leaf_px: float | None = None,
    dataset_name: str | None = None,
) -> CocoExportResult:
    """Export canonical COCO JSON into RF-DETR (Roboflow COCO) directory layout.

    Layout: `<out_dir>/<split>/_annotations.coco.json` + images in `<out_dir>/<split>/`.
    Note: RF-DETR uses `valid` for validation by default; `val` is mapped to `valid`.
    """
    rfdetr_split = "valid" if split_name == "val" else split_name
    ds_label = dataset_name or (
        Path(coco_or_path).stem if not isinstance(coco_or_path, dict) else rfdetr_split
    )
    dest = Path(out_dir)
    split_dir = dest / rfdetr_split

    (
        out_coco,
        num_imgs,
        num_negs,
        num_boxes,
        plan,
        source_res,
        output_res,
        resulting_short_sides,
        capped_images,
    ) = _build_scaled_coco_export(
        coco_or_path,
        images_dir,
        split_dir,
        negative_images=negative_images,
        max_long_side=max_long_side,
        scale_to_median_leaf_px=scale_to_median_leaf_px,
        description=f"RF-DETR COCO export ({rfdetr_split})",
    )
    ann_path = save_coco(out_coco, split_dir / "_annotations.coco.json")
    scale_json: Path | None = None
    if scale_to_median_leaf_px is not None:
        scale_json = write_scale_factors_json(
            dest / "scale_factors.json",
            dataset_name=ds_label,
            split_name=rfdetr_split,
            plan=plan,
            source_resolutions=source_res,
            output_resolutions=output_res,
            resulting_short_sides=resulting_short_sides,
            max_long_side=max_long_side,
            capped_images=capped_images,
        )
    return CocoExportResult(
        fmt="rfdetr",
        out_dir=dest,
        split_name=rfdetr_split,
        annotations_json=ann_path,
        num_images=num_imgs,
        num_negatives=num_negs,
        num_boxes=num_boxes,
        scale_factor=plan.factor,
        scale_factors_json=scale_json,
    )


def export_coco_to_mmdet(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    split_name: str = "train",
    negative_images: Sequence[str | Path] | None = None,
    max_long_side: int | None = None,
    scale_to_median_leaf_px: float | None = None,
    dataset_name: str | None = None,
) -> CocoExportResult:
    """Export canonical COCO JSON into MMDetection CocoDataset directory layout.

    Layout: `<out_dir>/images/<split>/` + `<out_dir>/annotations/instances_<split>.json`
    + `mmdet_metainfo.yaml`.
    """
    ds_label = dataset_name or (
        Path(coco_or_path).stem if not isinstance(coco_or_path, dict) else split_name
    )
    dest = Path(out_dir)
    img_split_dir = dest / "images" / split_name
    (
        out_coco,
        num_imgs,
        num_negs,
        num_boxes,
        plan,
        source_res,
        output_res,
        resulting_short_sides,
        capped_images,
    ) = _build_scaled_coco_export(
        coco_or_path,
        images_dir,
        img_split_dir,
        negative_images=negative_images,
        max_long_side=max_long_side,
        scale_to_median_leaf_px=scale_to_median_leaf_px,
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
    scale_json: Path | None = None
    if scale_to_median_leaf_px is not None:
        scale_json = write_scale_factors_json(
            dest / "scale_factors.json",
            dataset_name=ds_label,
            split_name=split_name,
            plan=plan,
            source_resolutions=source_res,
            output_resolutions=output_res,
            resulting_short_sides=resulting_short_sides,
            max_long_side=max_long_side,
            capped_images=capped_images,
        )
    return CocoExportResult(
        fmt="mmdet",
        out_dir=dest,
        split_name=split_name,
        annotations_json=ann_path,
        num_images=num_imgs,
        num_negatives=num_negs,
        num_boxes=num_boxes,
        scale_factor=plan.factor,
        scale_factors_json=scale_json,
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
