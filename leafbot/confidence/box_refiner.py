"""BoxRefiner: shrink or split a leaf box that is mostly not foliage (guard v2, default off).

Typical case: a leaf is held next to a person and the detector draws one box around both. Inside
each accepted box the refiner builds a soft foliage map (strong green core, grown over the broad
yellow/rust/brown band so diseased tissue attached to green is kept), takes connected
components, and when the foliage fills only a small part of the box (low purity) it replaces the
box with the main foliage blob plus padding, or with several boxes when blobs are far apart.

The original box is kept whenever the evidence is weak: little green core, high purity, or a
refined area that would drop most of the box.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import cv2
import numpy as np

from leafbot.confidence.foliage_map import foliage_masks
from leafbot.core.config import BoxRefinerConfig
from leafbot.core.registry import POST_STAGES
from leafbot.core.types import Detection, Frame

Box = tuple[float, float, float, float]


def _clip_box(box: Box, w: int, h: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(w - 1, int(math.floor(box[0]))))
    y1 = max(0, min(h - 1, int(math.floor(box[1]))))
    x2 = max(x1 + 1, min(w, int(math.ceil(box[2]))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box[3]))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(math.hypot(dx, dy))


@POST_STAGES.register("box_refiner", config_model=BoxRefinerConfig)
class BoxRefiner:
    """Replace a low-purity box with the foliage blob(s) inside it."""

    name = "box_refiner"
    config_model = BoxRefinerConfig

    def __init__(self, cfg: BoxRefinerConfig) -> None:
        self.cfg = cfg

    def reset(self) -> None:
        return None

    def refine_box(self, image: np.ndarray, box: Box) -> tuple[list[Box], dict[str, Any]]:
        """Return `(boxes, info)`; `boxes` is `[box]` unchanged when evidence is weak."""
        cfg = self.cfg
        ih, iw = image.shape[:2]
        clipped = _clip_box(box, iw, ih)
        info: dict[str, Any] = {"action": "kept", "purity": None, "core_frac": None}
        if clipped is None:
            return [box], info
        x1, y1, x2, y2 = clipped
        crop = image[y1:y2, x1:x2]
        bh, bw = crop.shape[:2]
        scale = float(cfg.work_size) / float(max(bh, bw))
        tw = max(8, int(round(bw * min(1.0, scale))))
        th = max(8, int(round(bh * min(1.0, scale))))
        tile = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)

        core, broad = foliage_masks(tile)
        core_frac = float(np.mean(core))
        info["core_frac"] = round(core_frac, 4)
        if core_frac < float(cfg.min_core_frac):
            info["action"] = "kept_weak_core"
            return [box], info

        # Seed with the green core, then grow it over the broad band (yellow/rust/brown) for a
        # limited number of steps only: diseased tissue touching the green is kept, while skin,
        # wood or clothes that merely share the broad hue band are not reached.
        kernel = np.ones((3, 3), np.uint8)
        allowed = (broad | core).astype(np.uint8)
        grown = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        steps = max(1, int(round(float(cfg.grow_frac) * max(tw, th))))
        for _ in range(steps):
            grown = cv2.dilate(grown, kernel) & allowed
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        tile_area = float(tw * th)
        core_total = max(1, int(core.sum()))
        blobs: list[tuple[int, int, int, int, int]] = []  # x1,y1,x2,y2,area
        for lab_id in range(1, n_lab):
            area = int(stats[lab_id, cv2.CC_STAT_AREA])
            if area < float(cfg.min_blob_frac) * tile_area:
                continue
            core_in = int(np.count_nonzero(core[labels == lab_id]))
            if core_in < max(3, int(0.05 * core_total)):
                continue
            bx = int(stats[lab_id, cv2.CC_STAT_LEFT])
            by = int(stats[lab_id, cv2.CC_STAT_TOP])
            bwid = int(stats[lab_id, cv2.CC_STAT_WIDTH])
            bhei = int(stats[lab_id, cv2.CC_STAT_HEIGHT])
            blobs.append((bx, by, bx + bwid, by + bhei, area))
        if not blobs:
            info["action"] = "kept_no_blob"
            return [box], info

        purity = float(sum(b[4] for b in blobs)) / tile_area
        info["purity"] = round(purity, 4)
        if purity >= float(cfg.purity_ok):
            info["action"] = "kept_pure"
            return [box], info

        # Cluster blobs by gap (single link)
        gap_px = float(cfg.split_gap_frac) * float(max(tw, th))
        clusters: list[list[tuple[int, int, int, int, int]]] = []
        for blob in sorted(blobs, key=lambda b: -b[4]):
            placed = False
            for cl in clusters:
                if any(_gap(blob[:4], other[:4]) <= gap_px for other in cl):
                    cl.append(blob)
                    placed = True
                    break
            if not placed:
                clusters.append([blob])
        cl_boxes = []
        for cl in clusters:
            cx1 = min(b[0] for b in cl)
            cy1 = min(b[1] for b in cl)
            cx2 = max(b[2] for b in cl)
            cy2 = max(b[3] for b in cl)
            cl_boxes.append((cx1, cy1, cx2, cy2, sum(b[4] for b in cl)))
        cl_boxes.sort(key=lambda b: -b[4])
        main_area = cl_boxes[0][4]
        keep = [c for c in cl_boxes if c[4] >= 0.25 * main_area]
        keep = keep[: int(cfg.max_split)] if cfg.allow_split else keep[:1]

        out: list[Box] = []
        sx = bw / float(tw)
        sy = bh / float(th)
        orig_area = float(bw * bh)
        for cx1, cy1, cx2, cy2, _area in keep:
            pw = (cx2 - cx1) * float(cfg.pad_frac)
            ph = (cy2 - cy1) * float(cfg.pad_frac)
            nx1 = max(0.0, (cx1 - pw) * sx) + x1
            ny1 = max(0.0, (cy1 - ph) * sy) + y1
            nx2 = min(float(bw), (cx2 + pw) * sx) + x1
            ny2 = min(float(bh), (cy2 + ph) * sy) + y1
            if min(nx2 - nx1, ny2 - ny1) < float(cfg.min_box_px):
                continue
            out.append((nx1, ny1, nx2, ny2))
        if not out:
            info["action"] = "kept_too_small"
            return [box], info
        largest_area = max((b[2] - b[0]) * (b[3] - b[1]) for b in out)
        if largest_area / orig_area < float(cfg.min_refined_area_frac):
            info["action"] = "kept_fallback_area"
            return [box], info
        if len(out) == 1 and largest_area / orig_area > 0.92:
            info["action"] = "kept_negligible"
            return [box], info
        info["action"] = "split" if len(out) > 1 else "shrunk"
        info["n_boxes"] = len(out)
        return out, info

    def evaluate(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Refine every accepted box in place; may append extra boxes when splitting."""
        if not self.cfg.enabled or frame.image.size == 0:
            return detections
        result: list[Detection] = []
        diag: list[dict[str, Any]] = []
        for idx, det in enumerate(detections):
            if det.status != "accepted":
                result.append(det)
                continue
            boxes, info = self.refine_box(frame.image, det.box_xyxy)
            info["index"] = idx
            diag.append(info)
            if boxes[0] != det.box_xyxy:
                det.box_xyxy = boxes[0]
            result.append(det)
            for extra in boxes[1:]:
                clone = copy.copy(det)
                clone.box_xyxy = extra
                clone.track_id = None
                clone.mask = None
                result.append(clone)
        frame.meta["refine"] = diag
        return result
