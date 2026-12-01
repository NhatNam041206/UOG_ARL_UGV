"""End-to-end local field capture flow under `$ARTIFACT_ROOT` (P2.8)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from leafbot.data._io import iter_images, resolve_artifact_root
from leafbot.data.convert.coco import convert_coco_to_canonical
from leafbot.data.dedup import DedupResult, group_near_duplicates, load_dedup_groups_csv
from leafbot.data.export_coco import (
    PushResult,
    export_coco_to_mmdet,
    export_coco_to_rfdetr,
    push_dataset_export,
)
from leafbot.data.export_yolo import export_coco_to_yolo
from leafbot.data.manifest import ManifestRow, load_manifest, save_manifest, validate_manifest
from leafbot.data.prelabel import PrelabelResult, prelabel_images
from leafbot.data.sample_frames import (
    SampleResult,
    sample_recording_frames,
    sample_video_frames,
)
from leafbot.data.splits import (
    SplitResult,
    filter_coco_by_images,
    make_splits,
)
from leafbot.data.stats import write_inventory


@dataclass(frozen=True)
class LocalPrepareResult:
    """Artifacts produced when preparing a recorded session for labeling."""

    session_id: str
    dataset_name: str
    staging_root: Path
    sampled: SampleResult
    dedup: DedupResult
    kept_dir: Path
    prelabel: PrelabelResult
    manifest_template: Path


@dataclass(frozen=True)
class LocalFinalizeResult:
    """Artifacts produced when finalizing a labeled local dataset into Drive exports."""

    dataset_name: str
    dataset_version: str
    processed_root: Path
    canonical_coco: Path
    splits: SplitResult
    inventory_md: Path
    push: PushResult


def prepare_local_session(
    session_id: str,
    dataset_name: str,
    *,
    artifact_root: str | Path | None = None,
    recording_dir: str | Path | None = None,
    video_path: str | Path | None = None,
    target_fps: float = 2.0,
    max_hamming: int = 6,
    detector_name: str = "dummy",
    conf: float = 0.25,
    refine: Literal["none", "exg", "sam"] = "none",
) -> LocalPrepareResult:
    """Prepare a field recording for CVAT/Label Studio labeling strictly under `$ARTIFACT_ROOT`.

    Steps:
    1. Read `$ARTIFACT_ROOT/recordings/<session_id>/` (or explicit recording/video path).
    2. Sample frames at `target_fps`.
    3. Group near-duplicates with 64-bit pHash (Hamming <= `max_hamming`) and copy
       representatives into `kept/`.
    4. Generate CVAT COCO + Label Studio pre-labels on `kept/`.
    5. Write a starter `manifest_template.csv` pre-populated with `session_id` and `dedup_group`.
    """
    root = resolve_artifact_root(artifact_root)
    staging_root = root / "data" / "staging" / dataset_name / session_id
    sampled_dir = staging_root / "sampled"
    kept_dir = staging_root / "kept"
    prelabel_dir = staging_root / "prelabels"

    if video_path is not None:
        sampled = sample_video_frames(
            video_path,
            sampled_dir,
            target_fps=target_fps,
            session_id=session_id,
        )
    else:
        rec_dir = (
            Path(recording_dir) if recording_dir is not None else root / "recordings" / session_id
        )
        sampled = sample_recording_frames(
            rec_dir,
            sampled_dir,
            target_fps=target_fps,
            session_id=session_id,
        )

    dedup = group_near_duplicates(
        sampled_dir,
        max_hamming=max_hamming,
        keep="sharpest",
        base_dir=sampled_dir,
        out_csv=staging_root / "dedup_groups.csv",
        out_json=staging_root / "dedup_summary.json",
    )

    kept_dir.mkdir(parents=True, exist_ok=True)
    kept_set = set(dedup.kept)
    manifest_rows: list[ManifestRow] = []
    for item in dedup.items:
        if item.image not in kept_set:
            continue
        dst = kept_dir / Path(item.image).name
        shutil.copy2(item.path, dst)
        manifest_rows.append(
            ManifestRow(
                image=dst.name,
                plant_id=f"{session_id}_plant_TBD",
                session_id=session_id,
                lighting="unknown",
                occlusion="unknown",
                background="soil",
                labeler="TBD",
                label_version="v1",
                dedup_group=item.dedup_group,
                is_negative=False,
            )
        )

    manifest_template = save_manifest(manifest_rows, staging_root / "manifest_template.csv")
    prelabel = prelabel_images(
        kept_dir,
        prelabel_dir,
        backend="detector",
        detector_name=detector_name,
        conf=conf,
        refine=refine,
        output_format="both",
    )

    return LocalPrepareResult(
        session_id=session_id,
        dataset_name=dataset_name,
        staging_root=staging_root,
        sampled=sampled,
        dedup=dedup,
        kept_dir=kept_dir,
        prelabel=prelabel,
        manifest_template=manifest_template,
    )


def finalize_local_dataset(
    dataset_name: str,
    dataset_version: str,
    coco_json: str | Path,
    manifest_csv: str | Path,
    images_dir: str | Path,
    *,
    artifact_root: str | Path | None = None,
    dedup_csv: str | Path | None = None,
    negatives_dir: str | Path | None = None,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    max_long_side: int | None = 1280,
) -> LocalFinalizeResult:
    """Normalize a labeled local export, split with leakage check, export, and push to Drive."""
    root = resolve_artifact_root(artifact_root)
    processed_root = root / "data" / "processed" / dataset_version
    processed_root.mkdir(parents=True, exist_ok=True)

    canonical_coco_path = processed_root / "coco" / "annotations" / "coco_all.json"
    canonical = convert_coco_to_canonical(
        coco_json,
        images_dir,
        output_path=canonical_coco_path,
    )

    rows = load_manifest(manifest_csv)
    manifest_errors = validate_manifest(rows, images_dir=images_dir)
    if manifest_errors:
        raise ValueError("Manifest validation failed:\n- " + "\n- ".join(manifest_errors))

    dedup_map = load_dedup_groups_csv(dedup_csv) if dedup_csv is not None else None
    splits_dir = processed_root / "splits"
    split_res = make_splits(
        rows,
        ratios=ratios,
        seed=seed,
        dedup_groups=dedup_map,
        out_dir=splits_dir,
    )

    neg_paths: list[Path] = []
    if negatives_dir is not None and Path(negatives_dir).is_dir():
        neg_paths = iter_images(negatives_dir, recursive=True)
    elif split_res.negatives:
        neg_paths = [
            Path(images_dir) / rel
            for rel in split_res.negatives
            if (Path(images_dir) / rel).is_file()
        ]

    # Export train, val, and test splits into YOLO, RF-DETR, and MMDet packages
    export_bundle = processed_root / "export_staging"
    for split_name, split_images in (
        ("train", split_res.train),
        ("val", split_res.val),
        ("test", split_res.test),
    ):
        if not split_images:
            continue
        sub_coco = filter_coco_by_images(canonical, split_images)
        # Include training negatives only in train export; never contaminate val/test positives
        split_negs = neg_paths if split_name == "train" else None
        export_coco_to_yolo(
            sub_coco,
            images_dir,
            export_bundle / "yolo",
            split_name=split_name,
            negative_images=split_negs,
            max_long_side=max_long_side,
        )
        export_coco_to_rfdetr(
            sub_coco,
            images_dir,
            export_bundle / "rfdetr",
            split_name=split_name,
            negative_images=split_negs,
            max_long_side=max_long_side,
        )
        export_coco_to_mmdet(
            sub_coco,
            images_dir,
            export_bundle / "mmdet",
            split_name=split_name,
            negative_images=split_negs,
            max_long_side=max_long_side,
        )

    # Copy canonical COCO + splits into the coco bundle folder for archival
    coco_bundle = export_bundle / "coco"
    shutil.copytree(processed_root / "coco", coco_bundle, dirs_exist_ok=True)
    shutil.copytree(splits_dir, coco_bundle / "splits", dirs_exist_ok=True)
    shutil.copy2(manifest_csv, coco_bundle / "manifest.csv")

    _, inventory_md = write_inventory(
        {dataset_name: canonical_coco_path},
        artifact_root=root,
    )
    push_res = push_dataset_export(export_bundle, dataset_version, artifact_root=root)

    return LocalFinalizeResult(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        processed_root=processed_root,
        canonical_coco=canonical_coco_path,
        splits=split_res,
        inventory_md=inventory_md,
        push=push_res,
    )
