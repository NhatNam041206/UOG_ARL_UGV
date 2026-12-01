"""Typer subcommand group for `leafbot data ...` (P2.1–P2.9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from leafbot.data._io import iter_images
from leafbot.data.convert import (
    convert_dataset,
    render_data_check,
    render_labeling_guide_examples,
)
from leafbot.data.dedup import group_near_duplicates, load_dedup_groups_csv
from leafbot.data.download import download_dataset, list_dataset_cards
from leafbot.data.export_coco import (
    export_coco_to_mmdet,
    export_coco_to_rfdetr,
    push_dataset_export,
)
from leafbot.data.export_yolo import export_coco_to_yolo
from leafbot.data.local_flow import finalize_local_dataset, prepare_local_session
from leafbot.data.manifest import load_manifest, validate_manifest
from leafbot.data.prelabel import prelabel_images
from leafbot.data.sample_frames import sample_recording_frames, sample_video_frames
from leafbot.data.splits import make_splits, verify_splits_dir
from leafbot.data.stats import (
    compute_inter_annotator_f1,
    compute_scale_mismatch_warnings,
    discover_coco_datasets,
    write_inventory,
)

data_app = typer.Typer(
    name="data",
    help="Download, convert, inspect, sample, deduplicate, split, prelabel, and export datasets.",
    no_args_is_help=True,
)


def _parse_ratios(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated split ratios (e.g. 0.7,0.1,0.2), got {raw!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


@data_app.command("download")
def download_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="Dataset card name (e.g. plantdoc) or path to YAML card."),
    ] = None,
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    local_dir: Annotated[
        Path | None,
        typer.Option("--local-dir", help="Local staging directory for resumable downloads."),
    ] = None,
    cards_dir: Annotated[
        Path | None,
        typer.Option("--cards-dir", help="Directory containing dataset YAML cards."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download even if archive already exists."),
    ] = False,
    no_verify: Annotated[
        bool,
        typer.Option("--no-verify", help="Skip SHA-256 verification against card checksum."),
    ] = False,
    allow_unverified: Annotated[
        bool,
        typer.Option(
            "--allow-unverified",
            help="Allow downloading files whose card url_status is 'unverified'.",
        ),
    ] = False,
    list_cards: Annotated[
        bool,
        typer.Option("--list", help="List all available dataset cards and exit."),
    ] = False,
) -> None:
    """Download a public dataset by card name to `$ARTIFACT_ROOT/data/raw/<name>/` (P2.1)."""
    if list_cards:
        cards = list_dataset_cards(cards_dir)
        for card in cards:
            mode = "manual" if card.manual_download else "verified-url"
            typer.echo(f"{card.name:22s} group={card.group} task={card.task:5s} ({mode})")
        return

    if not name:
        typer.echo("Provide a dataset name or pass --list.", err=True)
        raise typer.Exit(code=2)

    try:
        res = download_dataset(
            name,
            artifact_root=artifact_root,
            local_dir=local_dir,
            cards_dir=cards_dir,
            force=force,
            verify_sha256=not no_verify,
            allow_unverified=allow_unverified,
        )
    except Exception as exc:
        typer.echo(f"Download error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for arc in res.archives:
        state = "skipped" if arc.skipped else ("resumed" if arc.resumed else "downloaded")
        typer.echo(f"[{state}] {arc.filename} sha256={arc.sha256[:16]}... -> {arc.dest_path}")
    typer.echo(f"Wrote {res.source_md} and {res.sha256sums}")


@data_app.command("convert")
def convert_cmd(
    fmt: Annotated[
        Literal["voc", "labelbox", "via", "coco", "png_masks"],
        typer.Option("--format", "-f", help="Input annotation format."),
    ],
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input annotation file or directory."),
    ],
    images_dir: Annotated[
        Path,
        typer.Option("--images", help="Directory containing source images."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output canonical COCO JSON path."),
    ],
    check_dir: Annotated[
        Path | None,
        typer.Option("--check-dir", help="Optional output folder for visual check overlays."),
    ] = None,
    check_samples: Annotated[
        int,
        typer.Option("--check-samples", help="Number of random images to render for visual check."),
    ] = 20,
) -> None:
    """Convert annotations into canonical single-class `leaf` COCO JSON (P2.2)."""
    try:
        coco = convert_dataset(fmt, input_path, images_dir, output_path=output)
        rendered: list[Path] = []
        if check_dir is not None:
            rendered = render_data_check(output, images_dir, check_dir, num_samples=check_samples)
    except Exception as exc:
        typer.echo(f"Convert error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Converted ({fmt}): images={len(coco['images'])}, "
        f"annotations={len(coco['annotations'])} -> {output}"
    )
    if check_dir is not None:
        typer.echo(f"Rendered {len(rendered)} visual check image(s) -> {check_dir}")


@data_app.command("stats")
def stats_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Directory to scan for converted COCO JSON files."),
    ] = None,
    coco_items: Annotated[
        list[str] | None,
        typer.Option("--coco", help="Explicit dataset spec '<name>=<coco.json>' or '<coco.json>'."),
    ] = None,
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output INVENTORY.md path."),
    ] = None,
    doc_copy: Annotated[
        Path | None,
        typer.Option("--doc-copy", help="Optional markdown copy (e.g. docs/DATA_INVENTORY.md)."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional JSON stats output path."),
    ] = None,
) -> None:
    """Recount images, boxes, masks, sizes, and resolutions into `INVENTORY.md` (P2.3)."""
    datasets: dict[str, Path] = {}
    try:
        if data_dir is not None:
            datasets.update(discover_coco_datasets(data_dir))
        for raw in coco_items or []:
            if "=" in raw:
                ds_name, ds_path = raw.split("=", 1)
                datasets[ds_name.strip()] = Path(ds_path.strip())
            else:
                p = Path(raw)
                datasets[p.stem] = p
        if not datasets:
            raise ValueError("Provide --data-dir or at least one --coco path.")

        stats_list, written = write_inventory(
            datasets,
            artifact_root=artifact_root,
            out_path=out,
            doc_copy_path=doc_copy,
            json_out_path=json_out,
        )
    except Exception as exc:
        typer.echo(f"Stats error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    total_imgs = sum(s.num_images for s in stats_list)
    total_boxes = sum(s.num_boxes for s in stats_list)
    typer.echo(
        f"Inventory written ({len(stats_list)} dataset(s), {total_imgs} images, "
        f"{total_boxes} boxes) -> {written}"
    )
    for warning in compute_scale_mismatch_warnings(stats_list):
        typer.echo(warning)


@data_app.command("sample")
def sample_cmd(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory for sampled frames.")],
    video: Annotated[Path | None, typer.Option("--video", help="Input video file path.")] = None,
    recording: Annotated[
        Path | None,
        typer.Option("--recording", help="Input FrameRecorder session directory."),
    ] = None,
    fps: Annotated[float, typer.Option("--fps", help="Target sampling rate in FPS.")] = 2.0,
    session: Annotated[str | None, typer.Option("--session", help="Session ID prefix.")] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", help="Optional cap on sampled frames."),
    ] = None,
) -> None:
    """Sample frames from a video or recorded session at N FPS (P2.4)."""
    try:
        if (video is None) == (recording is None):
            raise ValueError("Specify exactly one of --video or --recording.")
        if video is not None:
            res = sample_video_frames(
                video, out, target_fps=fps, session_id=session, max_frames=max_frames
            )
        else:
            assert recording is not None
            res = sample_recording_frames(
                recording, out, target_fps=fps, session_id=session, max_frames=max_frames
            )
    except Exception as exc:
        typer.echo(f"Sample error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Sampled {len(res.frames)} frame(s) (src_fps={res.source_fps:.2f}, "
        f"target_fps={res.target_fps:.2f}) -> {res.out_dir}"
    )


@data_app.command("dedup")
def dedup_cmd(
    images: Annotated[Path, typer.Option("--images", help="Directory of images to deduplicate.")],
    max_hamming: Annotated[
        int,
        typer.Option("--max-hamming", help="Maximum 64-bit pHash Hamming distance to group."),
    ] = 6,
    keep: Annotated[
        Literal["first", "sharpest"],
        typer.Option("--keep", help="Representative selection policy per duplicate group."),
    ] = "sharpest",
    out_csv: Annotated[
        Path | None,
        typer.Option("--out-csv", help="Output dedup_groups.csv path."),
    ] = None,
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", help="Optional JSON summary path."),
    ] = None,
) -> None:
    """Group near-duplicate images by 64-bit DCT perceptual hash (P2.4)."""
    try:
        res = group_near_duplicates(
            images,
            max_hamming=max_hamming,
            keep=keep,
            out_csv=out_csv,
            out_json=out_json,
        )
    except Exception as exc:
        typer.echo(f"Dedup error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Dedup complete: total={len(res.items)}, groups={len(res.groups)}, "
        f"kept={len(res.kept)}, dropped={len(res.dropped)}"
    )


@data_app.command("split")
def split_cmd(
    manifest: Annotated[Path, typer.Option("--manifest", help="Path to manifest.csv.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory for splits/*.txt.")],
    seed: Annotated[int, typer.Option("--seed", help="Deterministic random seed.")] = 42,
    ratios: Annotated[
        str,
        typer.Option("--ratios", help="Comma-separated train,val,test ratios."),
    ] = "0.7,0.1,0.2",
    dedup_csv: Annotated[
        Path | None,
        typer.Option("--dedup-csv", help="Optional dedup_groups.csv for group enforcement."),
    ] = None,
    images_dir: Annotated[
        Path | None,
        typer.Option("--images", help="Optional images directory to verify file existence."),
    ] = None,
) -> None:
    """Generate leakage-free plant/session/dedup splits + SHA256SUMS (P2.5)."""
    try:
        rows = load_manifest(manifest)
        errors = validate_manifest(rows, images_dir=images_dir)
        if errors:
            raise ValueError("Manifest errors:\n- " + "\n- ".join(errors))
        dedup_map = load_dedup_groups_csv(dedup_csv) if dedup_csv is not None else None
        res = make_splits(
            rows,
            ratios=_parse_ratios(ratios),
            seed=seed,
            dedup_groups=dedup_map,
            out_dir=out,
        )
    except Exception as exc:
        typer.echo(f"Split error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Splits written to {res.out_dir}: train={len(res.train)}, val={len(res.val)}, "
        f"test={len(res.test)}, negatives={len(res.negatives)}"
    )


@data_app.command("verify-splits")
def verify_splits_cmd(
    manifest: Annotated[Path, typer.Option("--manifest", help="Path to manifest.csv.")],
    splits_dir: Annotated[
        Path,
        typer.Option("--splits-dir", help="Directory containing splits/*.txt and SHA256SUMS."),
    ],
    dedup_csv: Annotated[
        Path | None,
        typer.Option("--dedup-csv", help="Optional dedup_groups.csv."),
    ] = None,
) -> None:
    """Verify split SHA256SUMS and assert zero plant/dedup/image leakage (P2.5)."""
    try:
        dedup_map = load_dedup_groups_csv(dedup_csv) if dedup_csv is not None else None
        ok, errors = verify_splits_dir(splits_dir, manifest, dedup_groups=dedup_map)
    except Exception as exc:
        typer.echo(f"Verify error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not ok:
        for err in errors:
            typer.echo(f"FAIL: {err}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Splits verified cleanly (zero leakage, hashes OK): {splits_dir}")


@data_app.command("export")
def export_cmd(
    coco: Annotated[Path, typer.Option("--coco", help="Canonical COCO JSON path.")],
    images: Annotated[Path, typer.Option("--images", help="Directory of source images.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output export directory.")],
    fmt: Annotated[
        Literal["yolo", "rfdetr", "mmdet", "all"],
        typer.Option("--format", "-f", help="Target training format."),
    ] = "yolo",
    split_name: Annotated[
        str,
        typer.Option("--split", help="Split name (e.g. train, val)."),
    ] = "train",
    negatives_dir: Annotated[
        Path | None,
        typer.Option("--negatives", help="Optional directory of leaf-free negative images."),
    ] = None,
    include_masks: Annotated[
        bool,
        typer.Option("--include-masks", help="Export YOLO polygon segmentations when present."),
    ] = False,
    max_long_side: Annotated[
        int | None,
        typer.Option("--max-long-side", help="Resize images so long side <= N px (e.g. 1280)."),
    ] = None,
    scale_to_median_leaf_px: Annotated[
        float | None,
        typer.Option(
            "--scale-to-median-leaf-px",
            help=(
                "Scale dataset so median leaf short side approaches N px "
                "(clamped to [0.25, 2.0]; capped by --max-long-side; writes scale_factors.json)."
            ),
        ),
    ] = None,
) -> None:
    """Export canonical COCO JSON to YOLO, RF-DETR, and/or MMDetection formats (P2.6)."""
    try:
        neg_list = iter_images(negatives_dir, recursive=True) if negatives_dir is not None else None
        formats = ("yolo", "rfdetr", "mmdet") if fmt == "all" else (fmt,)
        last_scale_json: Path | None = None
        for target_fmt in formats:
            target_dir = (out / target_fmt) if fmt == "all" else out
            if target_fmt == "yolo":
                res_y = export_coco_to_yolo(
                    coco,
                    images,
                    target_dir,
                    split_name=split_name,
                    negative_images=neg_list,
                    include_masks=include_masks,
                    max_long_side=max_long_side,
                    scale_to_median_leaf_px=scale_to_median_leaf_px,
                )
                last_scale_json = res_y.scale_factors_json
                typer.echo(
                    f"[yolo] images={res_y.num_images}, neg={res_y.num_negatives}, "
                    f"boxes={res_y.num_boxes}, scale={res_y.scale_factor:.4f} -> {res_y.out_dir}"
                )
            elif target_fmt == "rfdetr":
                res_r = export_coco_to_rfdetr(
                    coco,
                    images,
                    target_dir,
                    split_name=split_name,
                    negative_images=neg_list,
                    max_long_side=max_long_side,
                    scale_to_median_leaf_px=scale_to_median_leaf_px,
                )
                last_scale_json = res_r.scale_factors_json
                typer.echo(
                    f"[rfdetr] images={res_r.num_images}, neg={res_r.num_negatives}, "
                    f"boxes={res_r.num_boxes}, scale={res_r.scale_factor:.4f} "
                    f"-> {res_r.annotations_json}"
                )
            elif target_fmt == "mmdet":
                res_m = export_coco_to_mmdet(
                    coco,
                    images,
                    target_dir,
                    split_name=split_name,
                    negative_images=neg_list,
                    max_long_side=max_long_side,
                    scale_to_median_leaf_px=scale_to_median_leaf_px,
                )
                last_scale_json = res_m.scale_factors_json
                typer.echo(
                    f"[mmdet] images={res_m.num_images}, neg={res_m.num_negatives}, "
                    f"boxes={res_m.num_boxes}, scale={res_m.scale_factor:.4f} "
                    f"-> {res_m.annotations_json}"
                )
        if fmt == "all" and last_scale_json is not None and last_scale_json.is_file():
            top_scale = out / "scale_factors.json"
            top_scale.write_text(last_scale_json.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception as exc:
        typer.echo(f"Export error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@data_app.command("push")
def push_cmd(
    src: Annotated[Path, typer.Option("--src", help="Local exported dataset directory.")],
    version: Annotated[str, typer.Option("--version", help="Dataset version (e.g. leaf_v1).")],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
) -> None:
    """Zip exports with `SHA256SUMS` to `$ARTIFACT_ROOT/data/exports/<version>/` (P2.6)."""
    try:
        res = push_dataset_export(src, version, artifact_root=artifact_root)
    except Exception as exc:
        typer.echo(f"Push error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Pushed {len(res.archives)} archive(s) -> {res.export_root} "
        f"(verified={res.verified}, sums={res.sha256sums.name})"
    )


@data_app.command("prelabel")
def prelabel_cmd(
    images: Annotated[Path, typer.Option("--images", help="Directory of unlabeled images.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory for pre-label files.")],
    backend: Annotated[
        Literal["detector", "owlv2", "grounding_dino"],
        typer.Option("--backend", help="Pre-labeling backend."),
    ] = "detector",
    detector: Annotated[
        str,
        typer.Option("--detector", help="Registered detector name when --backend=detector."),
    ] = "dummy",
    prompt: Annotated[str, typer.Option("--prompt", help="Open-vocab prompt text.")] = "leaf",
    model_id: Annotated[
        str | None,
        typer.Option("--model-id", help="Optional HuggingFace model ID override."),
    ] = None,
    conf: Annotated[float, typer.Option("--conf", help="Minimum confidence threshold.")] = 0.25,
    refine: Annotated[
        Literal["none", "exg", "sam"],
        typer.Option("--refine", help="Optional mask refinement mode."),
    ] = "none",
    output_format: Annotated[
        Literal["coco", "label_studio", "both"],
        typer.Option("--format", help="Output format(s) for CVAT / Label Studio."),
    ] = "both",
) -> None:
    """Run model-assisted pre-labeling to CVAT COCO and/or Label Studio JSON (P2.7)."""
    try:
        res = prelabel_images(
            images,
            out,
            backend=backend,
            detector_name=detector,
            prompt=prompt,
            model_id=model_id,
            conf=conf,
            refine=refine,
            output_format=output_format,
        )
    except Exception as exc:
        typer.echo(f"Prelabel error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Pre-labeled {res.num_images} image(s) with {res.num_predictions} box(es) "
        f"(backend={res.backend}, refine={res.refine})."
    )


@data_app.command("local-prepare")
def local_prepare_cmd(
    session: Annotated[str, typer.Option("--session", help="Capture session ID (e.g. s01).")],
    dataset: Annotated[str, typer.Option("--dataset", help="Local dataset name.")],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    recording: Annotated[
        Path | None,
        typer.Option("--recording", help="Explicit recording dir (defaults to ARTIFACT_ROOT)."),
    ] = None,
    video: Annotated[
        Path | None, typer.Option("--video", help="Optional video file input.")
    ] = None,
    fps: Annotated[float, typer.Option("--fps", help="Sampling FPS.")] = 2.0,
    max_hamming: Annotated[int, typer.Option("--max-hamming", help="Dedup Hamming cutoff.")] = 6,
    detector: Annotated[
        str, typer.Option("--detector", help="Pre-label detector plugin.")
    ] = "dummy",
    conf: Annotated[float, typer.Option("--conf", help="Pre-label confidence cutoff.")] = 0.25,
    refine: Annotated[
        Literal["none", "exg", "sam"],
        typer.Option("--refine", help="Pre-label mask refiner."),
    ] = "none",
) -> None:
    """Prepare a field recording (sample -> dedup -> prelabel) under `$ARTIFACT_ROOT` (P2.8)."""
    try:
        res = prepare_local_session(
            session,
            dataset,
            artifact_root=artifact_root,
            recording_dir=recording,
            video_path=video,
            target_fps=fps,
            max_hamming=max_hamming,
            detector_name=detector,
            conf=conf,
            refine=refine,
        )
    except Exception as exc:
        typer.echo(f"Local prepare error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Prepared session={res.session_id}: sampled={len(res.sampled.frames)}, "
        f"kept={len(res.dedup.kept)}, prelabels={res.prelabel.num_predictions} "
        f"-> {res.staging_root}"
    )


@data_app.command("local-finalize")
def local_finalize_cmd(
    dataset: Annotated[str, typer.Option("--dataset", help="Local dataset name.")],
    version: Annotated[str, typer.Option("--version", help="Export version (e.g. leaf_local_v1).")],
    coco: Annotated[Path, typer.Option("--coco", help="Labeled COCO JSON from CVAT/Label Studio.")],
    manifest: Annotated[Path, typer.Option("--manifest", help="Completed manifest.csv.")],
    images: Annotated[Path, typer.Option("--images", help="Directory containing labeled images.")],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    dedup_csv: Annotated[
        Path | None,
        typer.Option("--dedup-csv", help="Optional dedup_groups.csv."),
    ] = None,
    negatives: Annotated[
        Path | None,
        typer.Option("--negatives", help="Optional directory of negative images."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Split random seed.")] = 42,
    ratios: Annotated[
        str, typer.Option("--ratios", help="Split ratios train,val,test.")
    ] = "0.7,0.1,0.2",
    max_long_side: Annotated[
        int | None,
        typer.Option("--max-long-side", help="Resize exported images so long side <= N px."),
    ] = 1280,
) -> None:
    """Finalize a labeled local dataset: normalize, split, export, inventory, and push (P2.8)."""
    try:
        res = finalize_local_dataset(
            dataset,
            version,
            coco,
            manifest,
            images,
            artifact_root=artifact_root,
            dedup_csv=dedup_csv,
            negatives_dir=negatives,
            seed=seed,
            ratios=_parse_ratios(ratios),
            max_long_side=max_long_side,
        )
    except Exception as exc:
        typer.echo(f"Local finalize error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Finalized {res.dataset_version}: train={len(res.splits.train)}, "
        f"val={len(res.splits.val)}, test={len(res.splits.test)} -> {res.push.export_root}"
    )


@data_app.command("agreement")
def agreement_cmd(
    coco_a: Annotated[Path, typer.Option("--coco-a", help="First annotator's COCO JSON.")],
    coco_b: Annotated[Path, typer.Option("--coco-b", help="Second annotator's COCO JSON.")],
    iou: Annotated[float, typer.Option("--iou", help="IoU matching threshold.")] = 0.5,
) -> None:
    """Compute inter-annotator box-level F1 agreement at IoU >= threshold (design 5.3)."""
    try:
        metrics = compute_inter_annotator_f1(coco_a, coco_b, iou_threshold=iou)
    except Exception as exc:
        typer.echo(f"Agreement error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(metrics, indent=2))


@data_app.command("render-guide-examples")
def render_guide_examples_cmd(
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory for synthetic good-vs-bad PNGs."),
    ],
) -> None:
    """Render synthetic GOOD vs BAD labeling guide example images locally on demand (P2.9)."""
    try:
        paths = render_labeling_guide_examples(out)
    except Exception as exc:
        typer.echo(f"Render error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Rendered {len(paths)} guide example image(s) -> {out}")


@data_app.command("eda")
def eda_cmd(
    name: Annotated[
        str | None,
        typer.Option(
            "--name", help="Dataset name used in the report (default: card or file stem)."
        ),
    ] = None,
    coco: Annotated[
        Path | None,
        typer.Option("--coco", help="Canonical single-class COCO JSON."),
    ] = None,
    images: Annotated[
        Path | None,
        typer.Option("--images", help="Directory that COCO file_name entries are relative to."),
    ] = None,
    card: Annotated[
        str | None,
        typer.Option(
            "--card",
            help="Dataset name after conversion (reads data/canonical/<card>/coco.json).",
        ),
    ] = None,
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="ARTIFACT_ROOT (default: env var)."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Optional manifest.csv (enables the leakage check)."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Optional directory with train/val/test.txt."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output folder (default: ARTIFACT_ROOT/data/eda/<name>)."),
    ] = None,
    grid: Annotated[
        int,
        typer.Option("--grid", help="Number of random sample images in the grid."),
    ] = 12,
    seed: Annotated[int, typer.Option("--seed", help="Seed for the sample grid.")] = 0,
    summary_of: Annotated[
        Path | None,
        typer.Option(
            "--summary-of",
            help="Only write EDA_SUMMARY.md for every <dir>/*/eda.json (no dataset needed).",
        ),
    ] = None,
) -> None:
    """Exploratory data analysis for one canonical dataset (eda.json, EDA.md, plots)."""
    from leafbot.data.colab import eda_dir, resolve_canonical
    from leafbot.data.eda import EdaError, run_eda, write_eda_summary
    from leafbot.storage import get_artifact_root

    if summary_of is not None:
        target = write_eda_summary(summary_of)
        typer.echo(f"Wrote {target}")
        return

    if card is None and coco is None:
        typer.echo("EDA error: give --coco <file> or --card <name>.", err=True)
        raise typer.Exit(code=2)
    root = None
    if card is not None:
        try:
            root = get_artifact_root(artifact_root)
        except RuntimeError as exc:
            typer.echo(f"EDA error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
    if card is not None:
        coco_path, images_dir = resolve_canonical(root, card)  # type: ignore[arg-type]
        dataset = name or card
    else:
        coco_path = coco
        images_dir = images
        dataset = name or coco.parent.name or coco.stem
    if images is not None:
        images_dir = images
    if out is None:
        out = eda_dir(root, dataset) if root is not None else Path("eda") / dataset
    try:
        result = run_eda(
            dataset,
            coco_path,
            images_dir,
            out,
            manifest_path=manifest,
            splits_dir=splits_dir,
            grid_samples=grid,
            seed=seed,
        )
    except EdaError as exc:
        typer.echo(f"EDA error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    counts = result.summary["counts"]
    typer.echo(
        f"EDA {dataset}: images={counts['images']}, boxes={counts['boxes']}, "
        f"missing_files={counts['missing_image_files']}, corrupt={counts['corrupt_image_files']}"
    )
    for note in result.notes:
        typer.echo(f"  note: {note}")
    typer.echo(f"Wrote {result.eda_json} and {result.eda_md} (plots: {len(result.plots)})")
