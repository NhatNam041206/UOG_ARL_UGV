"""`leafbot freeze` (create) and `leafbot freeze verify <freeze.yaml>` (P9.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

freeze_app = typer.Typer(
    help="P9.1 freeze: write freeze.yaml, or verify one with `freeze verify`.",
    invoke_without_command=True,
    no_args_is_help=False,
)


@freeze_app.callback()
def freeze_create(
    ctx: typer.Context,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Pipeline YAML to freeze.")
    ] = None,
    set_overrides: Annotated[
        list[str] | None, typer.Option("--set", help="Override config values (key=value).")
    ] = None,
    dataset_version: Annotated[
        str | None, typer.Option("--dataset-version", help="Dataset version label.")
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Directory with train/val/test/negatives.txt."),
    ] = None,
    coco_test: Annotated[
        Path | None, typer.Option("--coco-test", help="Test-split COCO ground truth JSON.")
    ] = None,
    images_root: Annotated[
        Path | None, typer.Option("--images-root", help="Root that COCO file_name is relative to.")
    ] = None,
    negatives_dir: Annotated[
        Path | None, typer.Option("--negatives-dir", help="Leaf-free negative images directory.")
    ] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="Optional manifest.csv for slices.")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="freeze.yaml to write.")] = Path(
        "freeze.yaml"
    ),
    allow_dirty: Annotated[
        bool, typer.Option("--allow-dirty", help="Freeze a dirty git tree (recorded in the file).")
    ] = False,
    dry_run_synthetic: Annotated[
        bool,
        typer.Option(
            "--dry-run-synthetic",
            help="Build a synthetic dataset next to --out and freeze it (dry run only).",
        ),
    ] = False,
) -> None:
    """Write freeze.yaml (dataset, weights, calibrator, thresholds, config, environment, git)."""
    if ctx.invoked_subcommand is not None:
        return

    from leafbot.core.config import PipelineConfig, apply_overrides, load_yaml
    from leafbot.freeze.dry_run import build_synthetic_dry_run_dataset
    from leafbot.freeze.freeze import FreezeRefused, build_freeze_doc, write_freeze

    try:
        if dry_run_synthetic:
            ds = build_synthetic_dry_run_dataset(out.parent / "synthetic_dry_run_dataset")
            cfg = PipelineConfig.model_validate({})
            doc = build_freeze_doc(
                cfg,
                dataset_version="synthetic_dry_run",
                splits_dir=ds["splits_dir"],
                coco_test=ds["coco_test"],
                images_root=ds["images_root"],
                negatives_dir=ds["negatives_dir"],
                synthetic=True,
                allow_dirty=allow_dirty,
            )
        else:
            missing = [
                name
                for name, value in (
                    ("--config", config),
                    ("--dataset-version", dataset_version),
                    ("--splits-dir", splits_dir),
                    ("--coco-test", coco_test),
                    ("--images-root", images_root),
                    ("--negatives-dir", negatives_dir),
                )
                if value is None
            ]
            if missing:
                typer.echo(f"Freeze error: missing {', '.join(missing)}.", err=True)
                raise typer.Exit(code=2)
            raw = load_yaml(config)
            if set_overrides:
                raw = apply_overrides(raw, set_overrides)
            cfg = PipelineConfig.model_validate(raw)
            doc = build_freeze_doc(
                cfg,
                dataset_version=str(dataset_version),
                splits_dir=Path(str(splits_dir)),
                coco_test=Path(str(coco_test)),
                images_root=Path(str(images_root)),
                negatives_dir=Path(str(negatives_dir)),
                manifest=manifest,
                allow_dirty=allow_dirty,
            )
        write_freeze(doc, out)
    except (FreezeRefused, ValueError) as exc:
        typer.echo(f"Freeze refused: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    typer.echo(
        f"Wrote {out} freeze_id={doc['freeze_id']} synthetic={doc['synthetic']} "
        f"git_sha={doc['git']['sha']} dirty={doc['git']['dirty']}"
    )


@freeze_app.command("verify")
def freeze_verify(
    path: Annotated[Path, typer.Argument(help="freeze.yaml to verify.")],
) -> None:
    """Re-check every hash in freeze.yaml and report each mismatch (exit 1 if any)."""
    from leafbot.freeze.freeze import verify_freeze

    report = verify_freeze(path)
    for check in report.checks:
        status = "OK" if check.ok else "MISMATCH"
        typer.echo(f"[{status}] {check.name}: {check.detail}")
    if not report.ok:
        typer.echo(f"Freeze does NOT verify: {len(report.mismatches)} mismatch(es).", err=True)
        raise typer.Exit(code=1)
    typer.echo("Freeze verifies: every hash matches.")
