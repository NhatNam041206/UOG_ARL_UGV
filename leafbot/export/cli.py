"""`leafbot export` commands: ONNX (P7.1), TensorRT FP16 engine (P7.2), version info."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from leafbot.core.config import PipelineConfig
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.export.onnx_export import export_ultralytics_to_onnx
from leafbot.export.trt_build import build_fp16_engine, engine_version_info
from leafbot.runtime.backends import BackendUnavailable

export_app = typer.Typer(help="Export models to ONNX and TensorRT, and print runtime versions.")


@export_app.command("onnx")
def export_onnx_cmd(
    weights: Annotated[Path, typer.Option("--weights", help="Trained .pt checkpoint.")],
    out: Annotated[Path, typer.Option("--out", help="Destination .onnx file.")],
    imgsz: Annotated[int, typer.Option("--imgsz", help="Square model input size.")] = 640,
    opset: Annotated[int, typer.Option("--opset", help="ONNX opset (plan: 17).")] = 17,
    box_check: Annotated[
        int,
        typer.Option("--box-check", help="Synthetic images for the box check (>= 20, or 0)."),
    ] = 20,
    run_dir: Annotated[
        Path | None,
        typer.Option("--run-dir", help="Write run.json with the export result here."),
    ] = None,
) -> None:
    """Export to ONNX and check outputs against PyTorch (raw tensors and box coordinates)."""
    res = export_ultralytics_to_onnx(
        weights, out, imgsz=imgsz, opset=opset, box_check_images=box_check
    )
    summary = {
        "onnx_path": str(res.onnx_path),
        "onnx_sha256": res.onnx_sha256,
        "opset": res.opset,
        "imgsz": res.imgsz,
        "raw_max_abs_diff": res.max_abs_diff,
        "raw_parity_passed": res.parity_passed,
        "box_check_images": res.box_check_images,
        "max_box_diff_px": res.max_box_diff_px,
        "box_check_passed": res.box_check_passed,
    }
    typer.echo(json.dumps(summary, indent=2))
    if run_dir is not None:
        record = build_run_record(
            PipelineConfig.model_validate({"sinks": []}),
            weights_hash=res.onnx_sha256,
            dataset_version="export",
            run_kind="onnx_export",
            extra={"export": summary, "engine": engine_version_info()},
        )
        write_run_record(run_dir, record)
    if not res.parity_passed or res.box_check_passed is False:
        raise typer.Exit(code=1)


@export_app.command("trt")
def export_trt_cmd(
    onnx: Annotated[Path, typer.Option("--onnx", help="ONNX file synced from the registry.")],
    engine: Annotated[Path, typer.Option("--engine", help="Destination .engine file.")],
    fp16: Annotated[bool, typer.Option("--fp16/--no-fp16", help="Build FP16 (plan: yes).")] = True,
    workspace_gb: Annotated[float, typer.Option("--workspace-gb")] = 2.0,
) -> None:
    """Build a TensorRT engine on this machine (laptop only; BLOCKED without TensorRT)."""
    try:
        info = build_fp16_engine(onnx, engine, fp16=fp16, workspace_gb=workspace_gb)
    except BackendUnavailable as exc:
        typer.echo(f"BLOCKED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(info, indent=2))


@export_app.command("info")
def export_info_cmd() -> None:
    """Print the runtime versions that define engine compatibility."""
    typer.echo(json.dumps(engine_version_info(), indent=2))
