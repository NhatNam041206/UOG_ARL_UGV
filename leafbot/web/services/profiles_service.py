"""Profile store for the Web Lab: named, validated pipeline configs under `profiles/`.

A user profile is one YAML file `profiles/<id>.yaml` with a `meta` block (name, notes, tags,
parent, model choice, timestamps) and a `config` block (a full `PipelineConfig`). Built-in
profiles are read-only and come from `configs/pipeline/*.yaml`. Deleting moves the file into
`profiles/.trash/` so it can be restored byte-identically (undo). The version of a profile is
the SHA-256 of its file bytes; updates must quote the version they were based on.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig, load_yaml
from leafbot.storage import atomic_write_text
from leafbot.web.services.lab_models import inspect_config_models, resolve_models_dir
from leafbot.web.services.lab_store import (
    NAME_MAX_LEN,
    TRASH_DIR_NAME,
    LabError,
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

MAX_IMPORT_BYTES = 256 * 1024
BUILTIN_PREFIX = "builtin:"
_DEFAULT_FILE_NAME = ".default"
_MAX_YAML_ALIASES = 50  # guards against YAML alias-expansion bombs on import
_TRASH_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}--[0-9]{8}T[0-9]{6,12}$")


def _format_validation(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()) if x != "__root__")
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "invalid configuration"


def validate_config(raw: Any) -> dict[str, Any]:
    """Validate a pipeline config mapping and return its canonical dump, or raise `LabError`."""
    if not isinstance(raw, dict):
        raise LabError(422, "config must be a mapping of pipeline stages.")
    try:
        cfg = PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        raise LabError(422, _format_validation(exc)) from exc
    except KeyError as exc:  # unknown plugin name raised by the registry
        raise LabError(422, str(exc.args[0] if exc.args else exc)) from exc
    except ValueError as exc:
        raise LabError(422, str(exc)) from exc
    return cfg.model_dump(mode="json")


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted-path view of a config mapping; lists and scalars are leaves."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for key in sorted(obj):
            out.update(_flatten(obj[key], f"{prefix}.{key}" if prefix else str(key)))
    else:
        out[prefix] = obj
    return out


def diff_configs(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per dotted path whose value differs between two config mappings."""
    fa, fb = _flatten(a), _flatten(b)
    rows: list[dict[str, Any]] = []
    for path in sorted(set(fa) | set(fb)):
        va, vb = fa.get(path, None), fb.get(path, None)
        if va != vb or (path in fa) != (path in fb):
            rows.append({"path": path, "a": va, "b": vb})
    return rows


class ProfileStore:
    """Reads and writes profiles under `<lab_root>/profiles/`, guarded by one lock."""

    def __init__(
        self,
        lab_root: Path,
        configs_root: Path,
        *,
        models_dir: Path | None = None,
    ) -> None:
        self.dir = Path(lab_root) / "profiles"
        self.trash_dir = self.dir / TRASH_DIR_NAME
        self.configs_root = Path(configs_root)
        self.repo_root = self.configs_root.parent
        self.models_dir = resolve_models_dir(models_dir, repo_root=self.repo_root)
        self._lock = threading.RLock()

    # ----- paths and loading -------------------------------------------------------------
    def _path(self, pid: str) -> Path:
        return safe_child(self.dir, f"{validate_id(pid)}.yaml")

    def _exists(self, pid: str) -> bool:
        return self._path(pid).is_file()

    def _builtin_files(self) -> list[Path]:
        pipe_dir = self.configs_root / "pipeline"
        return sorted(pipe_dir.glob("*.yaml")) if pipe_dir.is_dir() else []

    def _load_builtin(self, stem: str) -> dict[str, Any]:
        path = self.configs_root / "pipeline" / f"{stem}.yaml"
        if not path.is_file():
            raise LabError(404, f"Built-in profile '{stem}' not found.")
        meta = {
            "id": f"{BUILTIN_PREFIX}{stem}",
            "name": stem.replace("_", " "),
            "notes": f"Read-only built-in profile from configs/pipeline/{path.name}.",
            "tags": ["builtin"],
            "parent": None,
            "model_id": None,
            "created_utc": None,
            "updated_utc": None,
        }
        try:
            config = validate_config(load_yaml(path))
            error = None
        except (LabError, FileNotFoundError, ValueError) as exc:
            config = {}
            error = str(getattr(exc, "detail", exc))
        model_info = (
            inspect_config_models(config, models_dir=self.models_dir, repo_root=self.repo_root)
            if error is None
            else {"model_status": "unknown", "missing_files": []}
        )
        return {
            "meta": meta,
            "config": config,
            "builtin": True,
            "valid": error is None,
            "error": error,
            "model_status": model_info["model_status"],
            "missing_files": model_info["missing_files"],
            "version": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def _load_user(self, pid: str) -> dict[str, Any]:
        path = self._path(pid)
        if not path.is_file():
            raise LabError(404, f"Profile '{pid}' not found.")
        text = path.read_text(encoding="utf-8")
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise LabError(500, f"Profile file '{pid}' is not valid YAML.") from exc
        if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
            raise LabError(500, f"Profile file '{pid}' has no meta block.")
        cfg = data.get("config") or {}
        model_info = inspect_config_models(
            cfg, models_dir=self.models_dir, repo_root=self.repo_root
        )
        return {
            "meta": {**data["meta"], "id": pid},
            "config": cfg,
            "builtin": False,
            "valid": True,
            "error": None,
            "model_status": model_info["model_status"],
            "missing_files": model_info["missing_files"],
            "version": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }

    def read(self, pid: str) -> dict[str, Any]:
        with self._lock:
            if pid.startswith(BUILTIN_PREFIX):
                return self._load_builtin(pid[len(BUILTIN_PREFIX) :])
            return self._load_user(pid)

    @staticmethod
    def public(record: dict[str, Any], *, with_config: bool = False) -> dict[str, Any]:
        meta = record["meta"]
        out = {
            "id": meta["id"],
            "name": meta.get("name", meta["id"]),
            "notes": meta.get("notes", ""),
            "tags": list(meta.get("tags") or []),
            "parent": meta.get("parent"),
            "model_id": meta.get("model_id"),
            "created_utc": meta.get("created_utc"),
            "updated_utc": meta.get("updated_utc"),
            "builtin": record["builtin"],
            "valid": record["valid"],
            "error": record["error"],
            "model_status": record.get("model_status", "ok"),
            "missing_files": list(record.get("missing_files") or []),
            "version": record["version"],
        }
        if with_config:
            out["config"] = record["config"]
        return out

    # ----- queries -----------------------------------------------------------------------
    def list_profiles(self, query: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records: list[dict[str, Any]] = []
            for path in self._builtin_files():
                records.append(self._load_builtin(path.stem))
            if self.dir.is_dir():
                for path in sorted(self.dir.glob("*.yaml")):
                    if _is_safe_id(path.stem):
                        records.append(self._load_user(path.stem))
        rows = [self.public(r) for r in records]
        if query:
            needle = query.strip().lower()
            rows = [
                r
                for r in rows
                if needle in r["name"].lower()
                or needle in r["notes"].lower()
                or needle in r["id"].lower()
                or any(needle in t.lower() for t in r["tags"])
            ]
        return rows

    def get_default_id(self) -> str | None:
        path = safe_child(self.dir, _DEFAULT_FILE_NAME)
        if not path.is_file():
            return None
        value = path.read_text(encoding="utf-8").strip()
        return value or None

    def set_default(self, pid: str) -> str:
        with self._lock:
            self.read(pid)  # raises 404 if it does not exist
            atomic_write_text(safe_child(self.dir, _DEFAULT_FILE_NAME), pid)
        return pid

    # ----- mutations ---------------------------------------------------------------------
    def _write(self, pid: str, meta: dict[str, Any], config: dict[str, Any]) -> None:
        body = yaml.safe_dump({"meta": meta, "config": config}, sort_keys=False)
        atomic_write_text(self._path(pid), body)

    def create(
        self,
        *,
        name: Any,
        config: Any,
        notes: Any = None,
        tags: Any = None,
        parent: str | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = validate_name(name)
        clean_notes = validate_notes(notes)
        clean_tags = validate_tags(tags)
        clean_config = validate_config(config)
        with self._lock:
            pid = unique_id(slugify(clean_name, "profile"), self._exists)
            now = utc_now_iso()
            meta = {
                "name": clean_name,
                "notes": clean_notes,
                "tags": clean_tags,
                "parent": parent,
                "model_id": model_id,
                "created_utc": now,
                "updated_utc": now,
            }
            self._write(pid, meta, clean_config)
            return self.public(self._load_user(pid), with_config=True)

    def create_from_record(self, source_id: str, *, name: Any = None) -> dict[str, Any]:
        src = self.read(source_id)
        base_name = src["meta"].get("name", source_id)
        new_name = name if name is not None else f"{base_name} (copy)"[:NAME_MAX_LEN]
        return self.create(
            name=new_name,
            config=src["config"],
            notes=src["meta"].get("notes", ""),
            tags=[t for t in (src["meta"].get("tags") or []) if t != "builtin"],
            parent=source_id,
            model_id=src["meta"].get("model_id"),
        )

    def update(self, pid: str, *, base_version: Any, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if pid.startswith(BUILTIN_PREFIX):
                raise LabError(403, "Built-in profiles are read-only. Duplicate it first.")
            record = self._load_user(pid)
            if base_version != record["version"]:
                raise LabError(
                    409,
                    "Profile changed since it was loaded (version mismatch). Reload and retry.",
                )
            meta = dict(record["meta"])
            meta.pop("id", None)
            config = record["config"]
            if "name" in patch:
                meta["name"] = validate_name(patch["name"])
            if "notes" in patch:
                meta["notes"] = validate_notes(patch["notes"])
            if "tags" in patch:
                meta["tags"] = validate_tags(patch["tags"])
            if "model_id" in patch:
                meta["model_id"] = patch["model_id"]
            if "config" in patch:
                config = validate_config(patch["config"])
            meta["updated_utc"] = utc_now_iso()
            self._write(pid, meta, config)
            return self.public(self._load_user(pid), with_config=True)

    def delete(self, pid: str, *, confirm: bool) -> str:
        with self._lock:
            if pid.startswith(BUILTIN_PREFIX):
                raise LabError(403, "Built-in profiles cannot be deleted.")
            if not confirm:
                raise LabError(400, "Deleting a profile needs confirm=true.")
            src = self._path(pid)
            if not src.is_file():
                raise LabError(404, f"Profile '{pid}' not found.")
            trash_id = f"{pid}--{utc_stamp()}"
            dest = safe_child(self.trash_dir, f"{trash_id}.yaml")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)
            return trash_id

    def list_trash(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.trash_dir.is_dir():
                return []
            rows = []
            for path in sorted(self.trash_dir.glob("*.yaml")):
                original = path.stem.rsplit("--", 1)[0]
                rows.append({"trash_id": path.stem, "id": original, "bytes": path.stat().st_size})
            return rows

    def restore(self, trash_id: str) -> dict[str, Any]:
        with self._lock:
            validate_trash_id(trash_id)
            src = safe_child(self.trash_dir, f"{trash_id}.yaml")
            if not src.is_file():
                raise LabError(404, "Trash item not found.")
            original = trash_id.rsplit("--", 1)[0]
            if self._exists(original):
                raise LabError(409, f"Profile '{original}' already exists; cannot restore over it.")
            os.replace(src, self._path(original))
            return self.public(self._load_user(original), with_config=True)

    # ----- import / export / diff --------------------------------------------------------
    def export_yaml(self, pid: str) -> str:
        record = self.read(pid)
        meta = {k: v for k, v in record["meta"].items() if k != "id"}
        return yaml.safe_dump({"meta": meta, "config": record["config"]}, sort_keys=False)

    def import_text(self, text: str, filename: str | None = None) -> dict[str, Any]:
        if len(text.encode("utf-8")) > MAX_IMPORT_BYTES:
            raise LabError(413, f"Profile file exceeds the {MAX_IMPORT_BYTES // 1024} KB limit.")
        if text.count("&") > _MAX_YAML_ALIASES or text.count("*") > _MAX_YAML_ALIASES:
            raise LabError(422, "Profile file uses too many YAML anchors or aliases.")
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise LabError(422, f"Invalid YAML: {str(exc).splitlines()[0]}") from exc
        if not isinstance(data, dict):
            raise LabError(422, "Profile file must be a YAML mapping.")
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        config = data["config"] if "config" in data else data
        stem = (filename or "imported").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        name = meta.get("name") or stem or "imported profile"
        return self.create(
            name=str(name)[:NAME_MAX_LEN],
            config=config,
            notes=meta.get("notes", ""),
            tags=meta.get("tags", []),
        )

    def diff(self, a_id: str, b_id: str) -> list[dict[str, Any]]:
        return diff_configs(self.read(a_id)["config"], self.read(b_id)["config"])


def _is_safe_id(stem: str) -> bool:
    try:
        validate_id(stem)
    except LabError:
        return False
    return True


def validate_trash_id(trash_id: Any) -> str:
    """Trash ids are `<id>--<stamp>` and must match this exact shape (no paths, no dots)."""
    if not isinstance(trash_id, str) or not _TRASH_ID_RE.fullmatch(trash_id):
        raise LabError(400, "Invalid trash id.")
    return trash_id
