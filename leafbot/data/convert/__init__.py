"""Format converters to canonical single-class `leaf` COCO JSON (P2.2)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from leafbot.data.convert.coco import convert_coco_to_canonical
from leafbot.data.convert.labelbox import convert_labelbox_to_coco
from leafbot.data.convert.png_masks import convert_png_masks_to_coco
from leafbot.data.convert.via import convert_via_to_coco
from leafbot.data.convert.visualize import render_data_check, render_labeling_guide_examples
from leafbot.data.convert.voc import convert_voc_to_coco

CONVERTERS: dict[str, Callable[..., dict[str, Any]]] = {
    "voc": convert_voc_to_coco,
    "labelbox": convert_labelbox_to_coco,
    "via": convert_via_to_coco,
    "coco": convert_coco_to_canonical,
    "png_masks": convert_png_masks_to_coco,
}


def convert_dataset(
    fmt: str,
    input_path: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch conversion from `fmt` to canonical single-class `leaf` COCO JSON."""
    key = fmt.strip().lower()
    if key not in CONVERTERS:
        supported = ", ".join(sorted(CONVERTERS))
        raise ValueError(f"Unsupported converter format {fmt!r}. Supported: {supported}")
    return CONVERTERS[key](input_path, images_dir, output_path=output_path, **kwargs)


__all__ = [
    "CONVERTERS",
    "convert_coco_to_canonical",
    "convert_dataset",
    "convert_labelbox_to_coco",
    "convert_png_masks_to_coco",
    "convert_via_to_coco",
    "convert_voc_to_coco",
    "render_data_check",
    "render_labeling_guide_examples",
]
