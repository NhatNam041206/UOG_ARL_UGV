"""Snapshot storage for Web Lab held frames: save, preview, rename, negative export, trash/undo.

Snapshots live strictly under `<lab_root>/snapshots/` (git-ignored) and count toward the Lab
storage quota. "Mark as no-leaf (negative)" exports to `<lab_root>/negatives/webcam/snapshots/`
and appends to `<lab_root>/negatives/manifest.csv` using the exact schema of `ClipStore`.
"Mark as leaf-missed" tags false negatives in the JSON sidecar only and is never mixed into
`negatives/`.
"""

from __future__ import annotations

import csv
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.storage import atomic_write_bytes, atomic_write_json
from leafbot.web.services.lab_store import (
    TRASH_DIR_NAME,
    LabError,
    dir_usage_bytes,
    safe_child,
    slugify,
    unique_id,
    utc_now_iso,
    utc_stamp,
    validate_id,
    validate_name,
    validate_notes,
    validate_tags,
)

VALID_SNAPSHOT_FORMATS: frozenset[str] = frozenset({"png", "jpg"})
MAX_SNAPSHOT_BYTES = 25 * 1024 * 1024  # 25 MB safety cap per encoded image


def _extract_thresholds(cfg: dict[str, Any]) -> dict[str, Any]:
    det = cfg.get("detector") or {}
    post = cfg.get("postprocess") or {}
    conf = cfg.get("confidence") or {}
    guard = cfg.get("guard") or {}
    return {
        "detector_conf": det.get("conf"),
        "nms_iou": post.get("nms_iou"),
        "accept_threshold": conf.get("accept_threshold"),
        "guard_enabled": bool(guard.get("enabled", False)),
        "tau_accept": guard.get("tau_accept"),
        "tau_reject": guard.get("tau_reject"),
        "min_hits": guard.get("min_hits"),
        "ema_alpha": guard.get("ema_alpha"),
    }


def _encode_image(image_bgr: np.ndarray, fmt: str) -> bytes:
    if fmt == "png":
        ok, buf = cv2.imencode(".png", image_bgr)
    elif fmt == "jpg":
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    else:
        raise LabError(422, f"Unsupported snapshot format {fmt!r}; use 'png' or 'jpg'.")
    if not ok:
        raise LabError(500, f"Failed to encode snapshot as {fmt}.")
    data = buf.tobytes()
    if len(data) > MAX_SNAPSHOT_BYTES:
        raise LabError(413, "Encoded snapshot exceeds maximum allowed size.")
    return data


def _safe(name: str) -> bool:
    try:
        validate_id(name)
    except LabError:
        return False
    return True


class SnapshotStore:
    """Thread-safe local filesystem store for held-frame snapshots under `<lab_root>/snapshots/`."""

    def __init__(self, lab_root: Path) -> None:
        self.lab_root = Path(lab_root)
        self.dir = self.lab_root / "snapshots"
        self.trash_dir = self.dir / TRASH_DIR_NAME
        self.negatives_dir = self.lab_root / "negatives"
        self._lock = threading.RLock()

    def usage_bytes(self) -> int:
        return dir_usage_bytes(self.dir)

    def _snap_dir(self, snap_id: str) -> Path:
        return safe_child(self.dir, validate_id(snap_id))

    def _meta_path(self, snap_id: str) -> Path:
        return self._snap_dir(snap_id) / "meta.json"

    def _read_meta(self, snap_id: str) -> dict[str, Any]:
        path = self._meta_path(snap_id)
        if not path.is_file():
            raise LabError(404, f"Snapshot '{snap_id}' not found.")
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def _write_meta(self, snap_id: str, meta: dict[str, Any]) -> None:
        atomic_write_json(self._meta_path(snap_id), meta)

    def _exists(self, snap_id: str) -> bool:
        return self._meta_path(snap_id).is_file()

    def _check_quota(
        self,
        add_bytes: int,
        *,
        usage_fn: Callable[[], int] | None,
        quota_bytes: int | None,
    ) -> None:
        if usage_fn is None or quota_bytes is None:
            return
        if usage_fn() + add_bytes > quota_bytes:
            raise LabError(507, "Storage quota would be exceeded.")

    # ----- queries -----------------------------------------------------------------------
    def list_snapshots(self, query: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._lock:
            if self.dir.is_dir():
                for path in sorted(self.dir.iterdir()):
                    if path.is_dir() and path.name != TRASH_DIR_NAME and _safe(path.name):
                        if (path / "meta.json").is_file():
                            rows.append(self._read_meta(path.name))
        rows.sort(key=lambda r: str(r.get("created_utc", "")), reverse=True)
        if query:
            needle = query.strip().lower()
            rows = [
                r
                for r in rows
                if needle in str(r.get("name", "")).lower()
                or needle in str(r.get("notes", "")).lower()
                or needle in str(r.get("hold_reason", "")).lower()
                or any(needle in str(t).lower() for t in r.get("tags", []))
            ]
        return rows

    def get(self, snap_id: str) -> dict[str, Any]:
        with self._lock:
            return self._read_meta(snap_id)

    def image_path(self, snap_id: str, *, kind: str = "raw") -> Path:
        if kind not in {"raw", "annotated"}:
            raise LabError(422, "kind must be 'raw' or 'annotated'.")
        with self._lock:
            meta = self._read_meta(snap_id)
            if kind == "annotated":
                if not meta.get("has_annotated"):
                    raise LabError(404, f"Snapshot '{snap_id}' has no annotated render.")
                return safe_child(self._snap_dir(snap_id), "annotated.jpg")
            ext = str(meta.get("format") or "png")
            if ext not in VALID_SNAPSHOT_FORMATS:
                ext = "png"
            return safe_child(self._snap_dir(snap_id), f"raw.{ext}")

    def sidecar_path(self, snap_id: str) -> Path:
        with self._lock:
            self._read_meta(snap_id)
            return self._meta_path(snap_id)

    # ----- create & update ---------------------------------------------------------------
    def save_held_frame(
        self,
        bundle: dict[str, Any],
        *,
        name: Any = None,
        fmt: str = "png",
        include_annotated: bool = True,
        leaf_missed: bool = False,
        export_as_negative: bool = False,
        profile_id: str | None = None,
        notes: Any = None,
        tags: Any = None,
        usage_fn: Callable[[], int] | None = None,
        quota_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Persist a held frame (raw + optional annotated + JSON sidecar) into `snapshots/`."""
        clean_fmt = str(fmt or "png").strip().lower()
        if clean_fmt not in VALID_SNAPSHOT_FORMATS:
            raise LabError(422, f"Unsupported snapshot format {fmt!r}; use 'png' or 'jpg'.")
        if leaf_missed and export_as_negative:
            raise LabError(
                422, "Cannot mark the same frame as both 'no-leaf (negative)' and 'leaf-missed'."
            )

        frame_id = int(bundle.get("frame_id", 0))
        default_name = f"frame-{frame_id}-{utc_stamp()[:15]}"
        clean_name = validate_name(name) if name is not None and str(name).strip() else default_name
        clean_notes = validate_notes(notes)
        clean_tags = validate_tags(tags)
        if leaf_missed and "leaf-missed" not in clean_tags:
            clean_tags.append("leaf-missed")

        raw_img = bundle["raw_image"]
        annotated_img = bundle.get("annotated_image")
        height, width = int(raw_img.shape[0]), int(raw_img.shape[1])

        raw_bytes = _encode_image(raw_img, clean_fmt)
        ann_bytes = (
            _encode_image(annotated_img, "jpg")
            if (include_annotated and annotated_img is not None)
            else None
        )

        dets = list(bundle.get("detections") or [])
        counts = {"accepted": 0, "uncertain": 0, "rejected": 0}
        for d in dets:
            st = str(d.get("status", ""))
            if st in counts:
                counts[st] += 1

        now = utc_now_iso()
        with self._lock:
            snap_id = unique_id(slugify(clean_name, "snap"), self._exists)
            meta: dict[str, Any] = {
                "id": snap_id,
                "name": clean_name,
                "notes": clean_notes,
                "tags": clean_tags,
                "created_utc": now,
                "updated_utc": now,
                "held_at_utc": bundle.get("held_at_utc") or now,
                "source": str(bundle.get("source") or "unknown"),
                "profile_id": profile_id,
                "model_id": bundle.get("model_id"),
                "requested_model_id": bundle.get("requested_model_id", bundle.get("model_id")),
                "actual_detector_type": bundle.get("actual_detector_type"),
                "actual_weights": bundle.get("actual_weights"),
                "actual_weights_name": bundle.get("actual_weights_name"),
                "actual_detector_label": bundle.get("actual_detector_label"),
                "model_mismatch": bool(bundle.get("model_mismatch", False)),
                "hold_reason": str(bundle.get("hold_reason") or "manual"),
                "frame_id": frame_id,
                "format": clean_fmt,
                "raw_file": f"raw.{clean_fmt}",
                "has_annotated": ann_bytes is not None,
                "annotated_file": "annotated.jpg" if ann_bytes is not None else None,
                "width": width,
                "height": height,
                "size_bytes": len(raw_bytes) + (len(ann_bytes) if ann_bytes else 0),
                "display_mode": bundle.get("display_mode", "passed+uncertain"),
                "show_labels": bool(bundle.get("show_labels", True)),
                "thresholds": _extract_thresholds(bundle.get("config") or {}),
                "counts": counts,
                "timings_ms": dict(bundle.get("timings_ms") or {}),
                "detections": dets,
                "leaf_missed": bool(leaf_missed),
                "exported_negative": None,
            }
            meta_bytes = json.dumps(meta, indent=2).encode("utf-8")
            total_new = len(raw_bytes) + (len(ann_bytes) if ann_bytes else 0) + len(meta_bytes)
            self._check_quota(total_new, usage_fn=usage_fn, quota_bytes=quota_bytes)

            snap_dir = self._snap_dir(snap_id)
            snap_dir.mkdir(parents=True, exist_ok=False)
            atomic_write_bytes(snap_dir / f"raw.{clean_fmt}", raw_bytes)
            if ann_bytes is not None:
                atomic_write_bytes(snap_dir / "annotated.jpg", ann_bytes)
            meta["size_bytes"] = total_new
            self._write_meta(snap_id, meta)

        if export_as_negative:
            self.export_negative(snap_id, usage_fn=usage_fn, quota_bytes=quota_bytes)
            return self.get(snap_id)
        return meta

    def update(self, snap_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            meta = self._read_meta(snap_id)
            if "name" in patch and patch["name"] is not None:
                meta["name"] = validate_name(patch["name"])
            if "notes" in patch and patch["notes"] is not None:
                meta["notes"] = validate_notes(patch["notes"])
            if "tags" in patch and patch["tags"] is not None:
                meta["tags"] = validate_tags(patch["tags"])
            if "leaf_missed" in patch and patch["leaf_missed"] is not None:
                want_missed = bool(patch["leaf_missed"])
                if want_missed and meta.get("exported_negative"):
                    raise LabError(
                        422,
                        "Snapshot was already exported as a no-leaf negative; "
                        "cannot mix it with 'leaf-missed'.",
                    )
                meta["leaf_missed"] = want_missed
                tags_list = list(meta.get("tags") or [])
                if want_missed and "leaf-missed" not in tags_list:
                    tags_list.append("leaf-missed")
                elif not want_missed and "leaf-missed" in tags_list:
                    tags_list = [t for t in tags_list if t != "leaf-missed"]
                meta["tags"] = tags_list
            meta["updated_utc"] = utc_now_iso()
            self._write_meta(snap_id, meta)
            return meta

    # ----- negative export ---------------------------------------------------------------
    def export_negative(
        self,
        snap_id: str,
        *,
        usage_fn: Callable[[], int] | None = None,
        quota_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Export snapshot's raw frame to `negatives/webcam/snapshots/` + `negatives/manifest.csv`.

        Refuses snapshots tagged `leaf_missed` so false negatives are never mixed into negatives.
        """
        with self._lock:
            meta = self._read_meta(snap_id)
            if meta.get("leaf_missed"):
                raise LabError(
                    422,
                    "Cannot export a snapshot tagged 'leaf-missed' into negatives/.",
                )
            src_img_path = self.image_path(snap_id, kind="raw")
            img = cv2.imread(str(src_img_path), cv2.IMREAD_COLOR)
            if img is None:
                raise LabError(500, f"Could not read raw image for snapshot '{snap_id}'.")
            jpg_bytes = _encode_image(img, "jpg")

            out_dir = safe_child(self.negatives_dir, "webcam", "snapshots")
            out_file = safe_child(out_dir, f"{snap_id}.jpg")
            already_exported = meta.get("exported_negative") is not None and out_file.is_file()
            if not already_exported:
                self._check_quota(len(jpg_bytes) + 256, usage_fn=usage_fn, quota_bytes=quota_bytes)
                out_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(out_file, jpg_bytes)

                manifest = self.negatives_dir / "manifest.csv"
                need_header = not manifest.exists() or manifest.stat().st_size == 0
                manifest.parent.mkdir(parents=True, exist_ok=True)
                rel_file = f"webcam/snapshots/{snap_id}.jpg"
                exported_utc = utc_now_iso()
                with manifest.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    if need_header:
                        writer.writerow(
                            ["source", "clip_id", "frame_index", "file", "exported_utc"]
                        )
                    writer.writerow(
                        [
                            "snapshot",
                            f"snapshot:{snap_id}",
                            int(meta.get("frame_id", 0)),
                            rel_file,
                            exported_utc,
                        ]
                    )
                meta["exported_negative"] = {
                    "file": rel_file,
                    "dir": "negatives/webcam/snapshots",
                    "exported_utc": exported_utc,
                }
                meta["updated_utc"] = exported_utc
                self._write_meta(snap_id, meta)

            return {
                "snapshot_id": snap_id,
                "exported": 1,
                "file": meta["exported_negative"]["file"],
                "dir": "negatives/webcam/snapshots",
                "manifest": "negatives/manifest.csv",
            }

    # ----- trash & undo ------------------------------------------------------------------
    def trash(self, snap_id: str, *, confirm: bool) -> str:
        if not confirm:
            raise LabError(400, "Deleting a snapshot requires confirm=true.")
        with self._lock:
            self._read_meta(snap_id)
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            trash_id = f"{snap_id}--{utc_stamp()}"
            os.replace(self._snap_dir(snap_id), safe_child(self.trash_dir, trash_id))
            return trash_id

    def list_trash(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._lock:
            if self.trash_dir.is_dir():
                for p in sorted(self.trash_dir.iterdir()):
                    if p.is_dir():
                        rows.append({"trash_id": p.name, "id": p.name.rsplit("--", 1)[0]})
        return rows

    def restore(self, trash_id: str) -> dict[str, Any]:
        with self._lock:
            src = safe_child(self.trash_dir, trash_id)
            if not src.is_dir():
                raise LabError(404, f"Trash entry '{trash_id}' not found.")
            original = validate_id(trash_id.rsplit("--", 1)[0])
            if self._exists(original):
                raise LabError(409, f"Snapshot '{original}' already exists.")
            self.dir.mkdir(parents=True, exist_ok=True)
            os.replace(src, self._snap_dir(original))
            return self._read_meta(original)
