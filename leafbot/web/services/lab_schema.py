"""Capability registry and parameter schemas for the Web Lab, generated from Pydantic models.

Nothing here hard-codes a parameter: every row of the parameter panel comes from
`model_json_schema()` of the `PipelineConfig` stage models and of the registered plugin
config models (handoff `2026-12-08-webui-lab` section 1).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from leafbot.core.config import (
    ConfidenceConfig,
    CropsConfig,
    HeavyScheduleConfig,
    PipelineConfig,
    PostprocessConfig,
)
from leafbot.core.registry import (
    CLASSIFIERS,
    DETECTORS,
    GUARDS,
    HEALTH,
    PREPROCESSORS,
    ROIS,
    SEGMENTERS,
    SINKS,
    SOURCES,
    TRACKERS,
    Registry,
    register_builtin_plugins,
)

LAB_SCHEMA_VERSION = 1

# Fields that identify a plugin choice or a toggle; they are not shown as parameters.
_NON_PARAM_FIELDS = frozenset({"type", "enabled", "method"})

# Stages of PipelineConfig that exist in code as stubs/planned (greyed in the UI).
PLANNED_MODULES: tuple[dict[str, str], ...] = (
    {
        "id": "lesion_severity",
        "label": "Lesion pixel segmenter (L4b)",
        "reason": (
            "No trained lesion-mask model yet: severity_pct and BRACOL severity_grade (0-4) "
            "are computed only when a 3-class symptom mask is provided."
        ),
    },
)


def _json_type(prop: dict[str, Any]) -> str:
    if "enum" in prop or "const" in prop:
        return "enum"
    raw = prop.get("type")
    if isinstance(raw, list):
        non_null = [t for t in raw if t != "null"]
        raw = non_null[0] if non_null else "null"
    if raw in {"number", "integer", "boolean", "string"}:
        return str(raw)
    if raw == "array":
        return "list"
    if raw == "object":
        return "object"
    return "string"


def _resolve(prop: dict[str, Any], defs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Resolve `$ref` and `anyOf` (Optional) wrappers; return (schema, nullable)."""
    nullable = False
    current = prop
    for _ in range(4):
        if "$ref" in current:
            current = defs[current["$ref"].rsplit("/", 1)[-1]]
            continue
        variants = current.get("anyOf")
        if variants:
            non_null = [v for v in variants if v.get("type") != "null"]
            if len(non_null) != len(variants):
                nullable = True
            if len(non_null) == 1:
                merged = {k: v for k, v in current.items() if k != "anyOf"}
                merged.update(non_null[0])
                current = merged
                continue
        break
    return current, nullable


def _param_rows(
    schema: dict[str, Any],
    defs: dict[str, Any],
    prefix: str,
    depth: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    required = set(schema.get("required", []))
    for name, raw_prop in (schema.get("properties") or {}).items():
        if prefix == "" and name in _NON_PARAM_FIELDS:
            continue
        prop, nullable = _resolve(raw_prop, defs)
        ptype = _json_type(prop)
        dotted = f"{prefix}{name}"
        if ptype == "object" and "properties" in prop and depth < 1:
            rows.extend(_param_rows(prop, defs, f"{dotted}.", depth + 1))
            continue
        if ptype == "object":
            continue
        enum_values = prop.get("enum")
        if enum_values is None and "const" in prop:
            enum_values = [prop["const"]]
        row: dict[str, Any] = {
            "name": dotted,
            "type": ptype,
            "default": prop.get("default"),
            "required": name in required,
            "nullable": nullable,
            "help": str(prop.get("description") or ""),
        }
        if enum_values is not None:
            row["enum"] = list(enum_values)
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if key in prop:
                row[key] = prop[key]
        rows.append(row)
    return rows


def params_from_model(model_cls: type[BaseModel]) -> list[dict[str, Any]]:
    """Return the flat parameter schema of a Pydantic model (nested models one level deep)."""
    schema = model_cls.model_json_schema()
    return _param_rows(schema, schema.get("$defs", {}), prefix="", depth=0)


def _plugin_choices(registry: Registry[Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for name in registry.names():
        model = registry.get_config_model(name)
        out[name] = params_from_model(model) if model is not None else []
    return out


def _stage_module(
    module_id: str,
    label: str,
    registry: Registry[Any],
    *,
    toggle: bool,
    default_enabled: bool | None,
) -> dict[str, Any]:
    return {
        "id": module_id,
        "label": label,
        "kind": "stage",
        "status": "built",
        "reason": None,
        "toggleable": toggle,
        "enabled": default_enabled,
        "choosable": True,
        "choices": registry.names(),
        "params_by_choice": _plugin_choices(registry),
        "params": [],
    }


def _fixed_module(module_id: str, label: str, model_cls: type[BaseModel]) -> dict[str, Any]:
    return {
        "id": module_id,
        "label": label,
        "kind": "stage",
        "status": "built",
        "reason": None,
        "toggleable": False,
        "enabled": None,
        "choosable": False,
        "choices": [],
        "params_by_choice": {},
        "params": params_from_model(model_cls),
    }


def build_capabilities() -> dict[str, Any]:
    """Return every Lab module with its toggle state, choices and parameter schemas."""
    register_builtin_plugins()
    defaults = PipelineConfig.model_validate({})
    preprocess_mod = _stage_module(
        "preprocess", "Preprocess", PREPROCESSORS, toggle=False, default_enabled=None
    )
    preprocess_mod["preset_choices"] = ["none", "light", "full", "auto", "custom"]
    preprocess_mod["custom_step_choices"] = [
        name for name in PREPROCESSORS.names() if name not in {"none", "preset", "compose"}
    ]
    level_mod: dict[str, Any] = {
        "id": "level",
        "label": "Pipeline level (L1-L4)",
        "kind": "stage",
        "status": "built",
        "reason": None,
        "toggleable": False,
        "enabled": None,
        "choosable": True,
        "choices": ["L1", "L2", "L3", "L4"],
        "params_by_choice": {lvl: [] for lvl in ("L1", "L2", "L3", "L4")},
        "params": [],
        "default": defaults.level,
    }
    modules: list[dict[str, Any]] = [
        level_mod,
        _stage_module("source", "Source", SOURCES, toggle=False, default_enabled=None),
        preprocess_mod,
        _stage_module("roi", "ROI", ROIS, toggle=False, default_enabled=None),
        _stage_module("detector", "Detector", DETECTORS, toggle=False, default_enabled=None),
        _fixed_module("postprocess", "Postprocess", PostprocessConfig),
        _stage_module(
            "tracker",
            "Tracker",
            TRACKERS,
            toggle=True,
            default_enabled=bool(defaults.tracker.enabled),
        ),
        _fixed_module("confidence", "Calibrated accept threshold", ConfidenceConfig),
        _stage_module(
            "guard",
            "LeafnessGuard",
            GUARDS,
            toggle=True,
            default_enabled=bool(defaults.guard.enabled),
        ),
        _stage_module(
            "classifier",
            "Stage 2 classifier (L2)",
            CLASSIFIERS,
            toggle=False,
            default_enabled=None,
        ),
        _stage_module(
            "segmenter",
            "Leaf instance segmenter (L3)",
            SEGMENTERS,
            toggle=False,
            default_enabled=None,
        ),
        _stage_module(
            "health",
            "Stage 4 health / disease (L4)",
            HEALTH,
            toggle=False,
            default_enabled=None,
        ),
        _fixed_module("schedule", "Heavy stage schedule (L2-L4)", HeavyScheduleConfig),
        _fixed_module("crops", "Crop selector", CropsConfig),
        _stage_module("sinks", "Output sinks", SINKS, toggle=False, default_enabled=None),
    ]
    for planned in PLANNED_MODULES:
        modules.append(
            {
                "id": planned["id"],
                "label": planned["label"],
                "kind": "planned",
                "status": "not_built",
                "reason": planned["reason"],
                "toggleable": False,
                "enabled": None,
                "choosable": False,
                "choices": [],
                "params_by_choice": {},
                "params": [],
            }
        )

    return {
        "schema_version": LAB_SCHEMA_VERSION,
        "modules": modules,
        "pipeline_fields": sorted(PipelineConfig.model_fields),
        "defaults": {
            "guard_enabled": bool(defaults.guard.enabled),
            "tracker_enabled": bool(defaults.tracker.enabled),
        },
    }
