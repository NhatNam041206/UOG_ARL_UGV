"""Model picker data for the Web Lab: formats, sizes and measured numbers per registered model.

Only models that the web app may run (`status == done` and non-empty `val_metrics`) are listed,
the same rule as `/api/models`. Every number shown comes from a file on disk:
`bench.json` (FPS, written by `leafbot eval bench`), `val_metrics.json` next to the weights,
or the registry's `val_metrics`. A missing source is reported as `null`, never estimated.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from leafbot.train.registry import ModelEntry
from leafbot.web.services.lab_store import LabError
from leafbot.web.services.pipeline_service import PipelineService

MODELS_DIR_ENV = "LEAFBOT_MODELS_DIR"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_NO_WEIGHTS_DETECTORS = frozenset({"dummy", "classical_exg"})

_FORMAT_BY_SUFFIX = {
    ".pt": "pytorch",
    ".onnx": "onnx",
    ".engine": "tensorrt",
    ".xml": "openvino",
}

_DETECTOR_BY_SUFFIX = {
    ".pt": "yolo_ultralytics",
    ".onnx": "onnx",
    ".engine": "tensorrt",
    ".xml": "openvino",
}


def resolve_models_dir(
    models_dir: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve the models directory (explicit arg > `LEAFBOT_MODELS_DIR` > `models/`)."""
    if models_dir is not None:
        return Path(models_dir)
    env_val = os.environ.get(MODELS_DIR_ENV, "").strip()
    if env_val:
        return Path(env_val)
    return (repo_root if repo_root is not None else _DEFAULT_REPO_ROOT) / "models"


def resolve_model_file(
    raw_path: str | None,
    *,
    models_dir: Path,
    repo_root: Path | None = None,
) -> tuple[Path | None, bool]:
    """Resolve a model or calibrator path via `models_dir`, repo root, or direct filesystem path.

    Returns `(resolved_path, exists)`. When a relative path starts with `models/`, the
    suffix after `models/` is checked inside `models_dir` first so profiles authored against
    `models/<name>/...` work seamlessly with `LEAFBOT_MODELS_DIR`.
    """
    if not raw_path or not str(raw_path).strip():
        return None, True
    text = str(raw_path).strip()
    p = Path(text)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        norm = text.replace("\\", "/").lstrip("./")
        if norm.startswith("models/"):
            rel_in_models = norm[len("models/") :]
            candidates.append(models_dir / Path(*rel_in_models.split("/")))
        else:
            candidates.append(models_dir / p)
        base_repo = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
        candidates.append(base_repo / p)
        candidates.append(p)

    for cand in candidates:
        if cand.exists():
            return cand, True
    return candidates[0], False


def inspect_config_models(
    config: dict[str, Any],
    *,
    models_dir: Path,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Inspect model/calibrator files referenced by `config` and return a resolved copy.

    Never fails schema validation when a weights file is absent; instead reports
    `model_status = "missing"` and human-readable `missing_files`.
    """
    resolved = copy.deepcopy(config)
    det = resolved.get("detector")
    conf = resolved.get("confidence")
    missing: list[str] = []
    checked_any = False

    if isinstance(det, dict):
        det_type = str(det.get("type") or "")
        for field in ("weights", "engine"):
            raw = det.get(field)
            if isinstance(raw, str) and raw.strip():
                checked_any = True
                target, ok = resolve_model_file(raw, models_dir=models_dir, repo_root=repo_root)
                if ok and target is not None:
                    det[field] = str(target)
                else:
                    missing.append(
                        f"detector.{field}: {raw} (model file missing; searched {models_dir})"
                    )
        if not checked_any and det_type in _NO_WEIGHTS_DETECTORS:
            return {
                "model_status": "not_required",
                "missing_files": [],
                "resolved_config": resolved,
            }

    if isinstance(conf, dict):
        raw_cal = conf.get("calibrator")
        if isinstance(raw_cal, str) and raw_cal.strip():
            checked_any = True
            target, ok = resolve_model_file(raw_cal, models_dir=models_dir, repo_root=repo_root)
            if ok and target is not None:
                conf["calibrator"] = str(target)
            else:
                missing.append(
                    f"confidence.calibrator: {raw_cal} (model file missing; searched {models_dir})"
                )

    for stage_key in ("classifier", "segmenter", "health"):
        stage_cfg = resolved.get(stage_key)
        if not isinstance(stage_cfg, dict):
            continue
        raw_w = stage_cfg.get("weights")
        if not isinstance(raw_w, str) or not raw_w.strip():
            continue
        checked_any = True
        target, ok = resolve_model_file(raw_w, models_dir=models_dir, repo_root=repo_root)
        stype = str(stage_cfg.get("type") or "")
        if not ok and stage_key == "segmenter" and stype == "sam_box":
            from leafbot.segmenters.sam_box import resolve_sam_weights_path

            sam_cand = resolve_sam_weights_path(raw_w, repo_root=repo_root)
            if sam_cand.is_file():
                target, ok = sam_cand, True
        if not ok and stype in {"onnx_species", "onnx_unet_box", "onnx_disease"}:
            from leafbot.runtime.v2_models import resolve_v2_weights_path

            v2_cand = resolve_v2_weights_path(raw_w, repo_root=repo_root)
            if v2_cand.is_file():
                target, ok = v2_cand, True
        if ok and target is not None:
            stage_cfg["weights"] = str(target)
        else:
            missing.append(
                f"{stage_key}.weights: {raw_w} (model file missing; searched {models_dir})"
            )

    status = "missing" if missing else ("ok" if checked_any else "not_required")
    return {
        "model_status": status,
        "missing_files": missing,
        "resolved_config": resolved,
    }


def _precision_from_name(name: str) -> str:
    lowered = name.lower()
    for token in ("int8", "fp16", "fp32"):
        if token in lowered:
            return token
    return "unknown"


def _artifact_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if path.is_file():
            rows.append(
                {
                    "format": _FORMAT_BY_SUFFIX.get(path.suffix.lower(), path.suffix.lstrip(".")),
                    "file": path.name,
                    "precision": _precision_from_name(path.name),
                    "size_bytes": path.stat().st_size,
                }
            )
    return rows


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def describe_model(entry: ModelEntry, pipeline_svc: PipelineService) -> dict[str, Any]:
    """Return one picker row for a registered model."""
    pt_path = pipeline_svc.resolve_weights_path(entry.weights_pt)
    onnx_path = pipeline_svc.resolve_weights_path(entry.weights_onnx)
    candidates: list[Path] = [p for p in (pt_path, onnx_path) if p is not None]
    if pt_path is not None:
        candidates.append(pt_path.with_suffix(".engine"))
    if onnx_path is not None:
        candidates.append(onnx_path.with_suffix(".engine"))
    artifacts = _artifact_rows(candidates)

    weights_dir = pt_path.parent if pt_path is not None else None
    val_file = _read_json(weights_dir / "val_metrics.json") if weights_dir else None
    bench = _read_json(pipeline_svc.store.eval_run_dir(f"val_{entry.run_id}") / "bench.json")

    map_50 = (val_file or {}).get("map_50", entry.val_metrics.get("map_50"))
    map_source = "val_metrics.json" if val_file and "map_50" in val_file else "registry"
    fps = bench.get("fps") if bench else None
    license_note = entry.license
    if entry.license.upper().startswith("AGPL"):
        license_note = f"{entry.license} (copyleft: check before redistributing the app)"

    return {
        "id": entry.id,
        "family": entry.family,
        "run_id": entry.run_id,
        "artifacts": artifacts,
        "available_formats": sorted({a["format"] for a in artifacts}),
        "input_size": entry.imgsz,
        "size_on_disk_bytes": sum(a["size_bytes"] for a in artifacts),
        "measured": {
            "fps": float(fps) if isinstance(fps, (int, float)) else None,
            "fps_source": "eval bench.json" if fps is not None else None,
            "map_50": float(map_50) if isinstance(map_50, (int, float)) else None,
            "map_50_source": map_source if map_50 is not None else None,
        },
        "license": license_note,
        "dataset_version": entry.dataset_version,
    }


def _scan_models_dir(models_dir: Path) -> list[dict[str, Any]]:
    """Discover local model artifacts under `models_dir` (e.g. `models/yolo26n_512_ov_int8/`)."""
    if not models_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for child in sorted(models_dir.iterdir()):
        if child.name.startswith("."):
            continue
        files: list[Path] = []
        if child.is_dir():
            for suffix in (".xml", ".onnx", ".pt", ".engine"):
                files.extend(sorted(child.glob(f"*{suffix}")))
        elif child.is_file() and child.suffix.lower() in _FORMAT_BY_SUFFIX:
            files.append(child)
        if not files:
            continue

        primary = files[0]
        fmt = _FORMAT_BY_SUFFIX.get(primary.suffix.lower(), primary.suffix.lstrip("."))
        det_type = _DETECTOR_BY_SUFFIX.get(primary.suffix.lower(), "onnx")
        parent_dir = child if child.is_dir() else child.parent
        metrics = _read_json(parent_dir / "metrics.json") or _read_json(
            parent_dir / "val_metrics.json"
        )
        cal_path = parent_dir / "calibrator.json"
        model_id = f"local:{child.stem if child.is_file() else child.name}"
        if model_id in seen_ids:
            continue
        seen_ids.add(model_id)

        # Include paired OpenVINO .bin size if primary is .xml
        total_bytes = sum(f.stat().st_size for f in files if f.is_file())
        if primary.suffix.lower() == ".xml" and primary.with_suffix(".bin").is_file():
            total_bytes += primary.with_suffix(".bin").stat().st_size

        fps = (metrics or {}).get("fps") or (metrics or {}).get("mean_fps")
        map_50 = (metrics or {}).get("map_50") or (metrics or {}).get("mAP50")
        imgsz = (metrics or {}).get("imgsz")
        if imgsz is None:
            for token in (child.name).split("_"):
                if token.isdigit() and int(token) in (320, 416, 512, 640, 768, 1024):
                    imgsz = int(token)
                    break

        rows.append(
            {
                "id": model_id,
                "source": "models_dir",
                "family": det_type,
                "detector_type": det_type,
                "weights": str(primary),
                "calibrator": str(cal_path) if cal_path.is_file() else None,
                "run_id": None,
                "artifacts": _artifact_rows(files),
                "available_formats": sorted(
                    {_FORMAT_BY_SUFFIX.get(f.suffix.lower(), f.suffix.lstrip(".")) for f in files}
                ),
                "input_size": imgsz,
                "size_on_disk_bytes": total_bytes,
                "measured": {
                    "fps": float(fps) if isinstance(fps, (int, float)) else None,
                    "fps_source": "metrics.json" if fps is not None else None,
                    "map_50": float(map_50) if isinstance(map_50, (int, float)) else None,
                    "map_50_source": "metrics.json" if map_50 is not None else None,
                },
                "license": str((metrics or {}).get("license") or "check model README"),
                "dataset_version": (metrics or {}).get("dataset_version"),
                "format": fmt,
                "precision": _precision_from_name(child.name),
            }
        )
    return rows


def describe_models(
    pipeline_svc: PipelineService,
    *,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_dir = resolve_models_dir(models_dir)
    entries = pipeline_svc.list_eligible_models()
    reg_rows = [{**describe_model(e, pipeline_svc), "source": "registry"} for e in entries]
    local_rows = _scan_models_dir(resolved_dir)
    return {
        "models": reg_rows + local_rows,
        "default_model_id": pipeline_svc.get_default_model_id(),
        "active_model_id": pipeline_svc.active_model_id,
        "models_dir": str(resolved_dir),
        "models_dir_exists": resolved_dir.is_dir(),
    }


def _short_weights_name(weights: str | None) -> str | None:
    if not weights or not str(weights).strip():
        return None
    p = Path(str(weights))
    parent = p.parent.name
    return f"{parent}/{p.name}" if parent else p.name


def describe_actual_detector(
    detector: Any | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the ACTUAL detector type, weights path, and display label from a live detector/cfg."""
    det_type: str | None = None
    weights: str | None = None
    if detector is not None:
        det_cfg = getattr(detector, "cfg", None)
        if det_cfg is not None:
            det_type = str(getattr(det_cfg, "type", "") or "").strip() or None
            raw_w = getattr(det_cfg, "weights", None) or getattr(det_cfg, "engine", None)
            if raw_w:
                weights = str(raw_w)
        if not det_type:
            det_type = str(getattr(detector, "name", "") or "").strip() or None
    if det_type is None and isinstance(config, dict):
        det_dict = config.get("detector")
        if isinstance(det_dict, dict):
            det_type = str(det_dict.get("type") or "").strip() or None
            raw_w = det_dict.get("weights") or det_dict.get("engine")
            if raw_w:
                weights = str(raw_w)

    short_w = _short_weights_name(weights)
    if det_type and short_w:
        label = f"{det_type} ({short_w})"
    else:
        label = det_type or "unknown"
    return {
        "actual_detector_type": det_type,
        "actual_weights": weights,
        "actual_weights_name": short_w,
        "actual_detector_label": label,
    }


def enforce_cpu_only(cfg: dict[str, Any], pipeline_svc: PipelineService) -> dict[str, Any]:
    """Honor `LEAFBOT_WEB_CPU_ONLY` on a config dict without mutating the caller's copy."""
    if not getattr(pipeline_svc, "_cpu_only", False):
        return cfg
    patched = copy.deepcopy(cfg)
    det = patched.get("detector")
    if isinstance(det, dict):
        dtype = det.get("type")
        if dtype == "onnx":
            det["providers"] = ["CPUExecutionProvider"]
        elif dtype == "openvino":
            det["device"] = "CPU"
        elif dtype in {"yolo_ultralytics", "rfdetr", "mmdet"}:
            det["device"] = "cpu"
    return patched


def build_local_detector_config(
    model_id: str,
    *,
    models_dir: Path,
    pipeline_svc: PipelineService,
    prev_detector: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(detector_cfg, local_row)` for a `local:...` model ID (raises 404 if absent)."""
    listing = describe_models(pipeline_svc, models_dir=models_dir)["models"]
    match = next((m for m in listing if m["id"] == model_id), None)
    if match is None:
        raise LabError(404, f"Local model '{model_id}' not found in {models_dir}.")

    det_type = str(match["detector_type"])
    det_cfg: dict[str, Any] = {"type": det_type, "weights": match["weights"]}
    if match.get("input_size"):
        det_cfg["imgsz"] = int(match["input_size"])
    if det_type == "openvino":
        det_cfg["device"] = "CPU"
        prec = str(match.get("precision") or "").lower()
        if prec in {"fp32", "fp16", "int8"}:
            det_cfg["precision"] = prec
    elif det_type == "onnx" and getattr(pipeline_svc, "_cpu_only", False):
        det_cfg["providers"] = ["CPUExecutionProvider"]
    elif det_type == "yolo_ultralytics" and getattr(pipeline_svc, "_cpu_only", False):
        det_cfg["device"] = "cpu"
        det_cfg["half"] = False

    # Preserve compatible inference knobs when staying on the same neural detector type.
    if isinstance(prev_detector, dict) and prev_detector.get("type") == det_type:
        for key in ("conf", "iou", "max_det", "num_threads", "performance_hint"):
            if key in prev_detector and prev_detector[key] is not None:
                det_cfg[key] = prev_detector[key]
    return det_cfg, match


def apply_model_override(
    config: dict[str, Any],
    model_id: str | None,
    *,
    models_dir: Path,
    pipeline_svc: PipelineService,
) -> dict[str, Any]:
    """Patch `config['detector']` (and calibrator, imgsz, device) from a registry or local model.

    Shared single source of truth for Lab live start/apply/thresholds and A/B compare.
    When `model_id` is empty/None, keeps the profile's existing detector untouched.
    """
    out = copy.deepcopy(config)
    if not model_id or not str(model_id).strip():
        return out

    clean_id = str(model_id).strip()
    prev_det = out.get("detector") if isinstance(out.get("detector"), dict) else None

    if clean_id.startswith("local:"):
        det_cfg, match = build_local_detector_config(
            clean_id,
            models_dir=models_dir,
            pipeline_svc=pipeline_svc,
            prev_detector=prev_det,
        )
        out["detector"] = det_cfg
        conf = out.setdefault("confidence", {})
        if isinstance(conf, dict):
            if match.get("calibrator"):
                conf["calibrator"] = match["calibrator"]
            elif prev_det is None or prev_det.get("weights") != det_cfg.get("weights"):
                conf["calibrator"] = None
        return enforce_cpu_only(out, pipeline_svc)

    _, model_cfg = pipeline_svc.build_pipeline_config(
        clean_id,
        source={"type": "image", "path": "memory.png"},
        sinks=[],
        mode="sync",
    )
    model_dump = model_cfg.model_dump(mode="json")
    new_det = dict(model_dump["detector"])
    if isinstance(prev_det, dict) and prev_det.get("type") == new_det.get("type"):
        for key in ("conf", "iou", "max_det"):
            if key in prev_det and prev_det[key] is not None:
                new_det[key] = prev_det[key]
    out["detector"] = new_det
    if model_dump.get("confidence", {}).get("calibrator"):
        out.setdefault("confidence", {})["calibrator"] = model_dump["confidence"]["calibrator"]
    return enforce_cpu_only(out, pipeline_svc)


def find_matching_model_id(
    config: dict[str, Any],
    *,
    models_dir: Path,
    pipeline_svc: PipelineService,
    repo_root: Path | None = None,
) -> str | None:
    """Find the local/registry `model_id` whose weights match `config['detector']`, if any."""
    det = config.get("detector") if isinstance(config, dict) else None
    if not isinstance(det, dict):
        return None
    raw_w = det.get("weights") or det.get("engine")
    if not raw_w:
        return None
    resolved_w, ok = resolve_model_file(str(raw_w), models_dir=models_dir, repo_root=repo_root)
    target = str(resolved_w.resolve()) if (ok and resolved_w is not None) else str(raw_w)

    listing = describe_models(pipeline_svc, models_dir=models_dir)["models"]
    for row in listing:
        row_w = row.get("weights")
        if row_w:
            try:
                if str(Path(row_w).resolve()) == target:
                    return str(row["id"])
            except OSError:
                if str(row_w) == target:
                    return str(row["id"])
    return None


def check_model_mismatch(
    requested_model_id: str | None,
    actual_detector_type: str | None,
    actual_weights: str | None,
    *,
    models_dir: Path,
    pipeline_svc: PipelineService,
) -> bool:
    """Return True if the actual running detector/weights differ from `requested_model_id`."""
    if not requested_model_id or not str(requested_model_id).strip():
        return False
    req = str(requested_model_id).strip()
    if not actual_detector_type:
        return False

    if req.startswith("local:"):
        listing = describe_models(pipeline_svc, models_dir=models_dir)["models"]
        match = next((m for m in listing if m["id"] == req), None)
        if match is None:
            return True
        if str(match.get("detector_type") or "") != actual_detector_type:
            return True
        expected_w = match.get("weights")
        if expected_w and actual_weights:
            try:
                return Path(expected_w).resolve() != Path(actual_weights).resolve()
            except OSError:
                return str(expected_w) != str(actual_weights)
        return bool(expected_w) != bool(actual_weights)

    # Registry model: check expected detector type from registry entry
    try:
        entry = pipeline_svc.get_eligible_model(req)
        expected_det = pipeline_svc._detector_config_for_entry(entry)
    except Exception:
        return req != actual_detector_type
    if str(expected_det.get("type") or "") != actual_detector_type:
        return True
    expected_w = expected_det.get("weights")
    if expected_w and actual_weights:
        try:
            return Path(expected_w).resolve() != Path(actual_weights).resolve()
        except OSError:
            return str(expected_w) != str(actual_weights)
    return False
