"""Plugin registries for sources, preprocess, ROI, detectors, trackers, and sinks."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


@dataclass(frozen=True)
class RegisteredPlugin(Generic[T]):
    """Registry entry pairing a plugin class with its strict Pydantic config model."""

    name: str
    cls: type[T]
    config_model: type[BaseModel] | None = None


class Registry(Generic[T]):
    """Named plugin registry with per-plugin strict config validation."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self._entries: dict[str, RegisteredPlugin[T]] = {}

    def register(
        self,
        name: str,
        *,
        config_model: type[BaseModel] | None = None,
        overwrite: bool = False,
    ) -> Callable[[type[T]], type[T]]:
        """Decorator registering a plugin class under `name`."""
        if not name or not name.strip():
            raise ValueError(f"Plugin name for stage '{self.stage}' must not be empty.")

        def wrap(cls: type[T]) -> type[T]:
            if name in self._entries and not overwrite:
                raise ValueError(f"Plugin '{name}' is already registered in stage '{self.stage}'.")
            resolved_model = config_model or getattr(cls, "config_model", None)
            self._entries[name] = RegisteredPlugin(
                name=name,
                cls=cls,
                config_model=resolved_model,
            )
            return cls

        return wrap

    def get_entry(self, name: str) -> RegisteredPlugin[T]:
        """Return the registered entry for `name`, raising KeyError with suggestions if missing."""
        if name not in self._entries:
            available = ", ".join(sorted(self._entries)) or "<none>"
            raise KeyError(
                f"Unknown {self.stage} plugin '{name}'. Available {self.stage} plugins: {available}"
            )
        return self._entries[name]

    def get(self, name: str) -> type[T]:
        """Return the plugin class registered under `name`."""
        return self.get_entry(name).cls

    def get_config_model(self, name: str) -> type[BaseModel] | None:
        """Return the Pydantic config model registered for `name`, if any."""
        return self.get_entry(name).config_model

    def validate_config(self, name: str, data: Mapping[str, Any]) -> BaseModel:
        """Validate `data` against the plugin's own strict Pydantic config model."""
        entry = self.get_entry(name)
        if entry.config_model is None:
            raise ValueError(
                f"Plugin '{name}' in stage '{self.stage}' has no registered config_model."
            )
        return entry.config_model.model_validate(dict(data))

    def create(self, name: str, cfg: BaseModel | Mapping[str, Any] | None = None) -> T:
        """Validate config and instantiate the plugin registered under `name`."""
        entry = self.get_entry(name)
        raw: dict[str, Any]
        if cfg is None:
            raw = {}
        elif isinstance(cfg, BaseModel):
            raw = cfg.model_dump()
        else:
            raw = dict(cfg)

        if entry.config_model is not None:
            validated = entry.config_model.model_validate(raw)
            return entry.cls(validated)  # type: ignore[call-arg]
        return entry.cls(raw)  # type: ignore[call-arg]

    def names(self) -> list[str]:
        """Return sorted names of all registered plugins."""
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)


SOURCES: Registry[Any] = Registry("source")
PREPROCESSORS: Registry[Any] = Registry("preprocess")
ROIS: Registry[Any] = Registry("roi")
DETECTORS: Registry[Any] = Registry("detector")
TRACKERS: Registry[Any] = Registry("tracker")
GUARDS: Registry[Any] = Registry("guard")
POST_STAGES: Registry[Any] = Registry("post_stage")
CLASSIFIERS: Registry[Any] = Registry("classifier")
SEGMENTERS: Registry[Any] = Registry("segmenter")
HEALTH: Registry[Any] = Registry("health")
SINKS: Registry[Any] = Registry("sink")

_BUILTIN_PLUGIN_MODULES: tuple[str, ...] = (
    # Sources
    "leafbot.sources.image",
    "leafbot.sources.folder",
    "leafbot.sources.video",
    "leafbot.sources.camera",
    "leafbot.sources.replay",
    # Preprocess
    "leafbot.preprocess.basic",
    "leafbot.preprocess.clahe",
    "leafbot.preprocess.whitebalance",
    "leafbot.preprocess.gamma",
    "leafbot.preprocess.retinex",
    "leafbot.preprocess.denoise",
    "leafbot.preprocess.exg_mask",
    "leafbot.preprocess.compose",
    "leafbot.preprocess.presets",
    # ROI
    "leafbot.roi.full",
    "leafbot.roi.static",
    "leafbot.roi.vegetation",
    "leafbot.roi.tiling",
    # Detectors
    "leafbot.detectors.dummy",
    "leafbot.detectors.classical_exg",
    "leafbot.detectors.ultralytics_det",
    "leafbot.detectors.onnx_det",
    "leafbot.detectors.openvino_det",
    "leafbot.detectors.trt_det",
    "leafbot.detectors.tta",
    "leafbot.detectors.rfdetr_det",
    "leafbot.detectors.mmdet_det",
    # Trackers
    "leafbot.tracking.iou_tracker",
    "leafbot.tracking.bytetrack",
    # Guards
    "leafbot.confidence.leafness_guard",
    # Guard v2 stages (default off)
    "leafbot.confidence.persistence_gate",
    "leafbot.confidence.box_refiner",
    "leafbot.confidence.person_suppressor",
    # L2 Classifiers
    "leafbot.classifiers.builtin",
    "leafbot.classifiers.onnx_species",
    # L3 Segmenters
    "leafbot.segmenters.builtin",
    "leafbot.segmenters.grabcut",
    "leafbot.segmenters.sam_box",
    "leafbot.segmenters.onnx_unet_box",
    # L4 Health
    "leafbot.health.builtin",
    "leafbot.health.onnx_disease",
    # Sinks
    "leafbot.sinks.jsonl",
    "leafbot.sinks.overlay",
    "leafbot.sinks.video_writer",
    "leafbot.sinks.mqtt",
)

_BUILTINS_REGISTERED = False


def register_builtin_plugins() -> None:
    """Import all built-in plugin modules so their decorators populate the stage registries."""
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    for module_name in _BUILTIN_PLUGIN_MODULES:
        importlib.import_module(module_name)
    _BUILTINS_REGISTERED = True
