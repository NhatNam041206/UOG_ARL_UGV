"""Leaderboard, run detail, training curve, and safe asset service (P8.1)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from leafbot.eval.compare import _load_leaderboard_row
from leafbot.storage import ArtifactStore

_STAGE_RE = re.compile(r"\b(S[1-6])\b", re.IGNORECASE)


def _infer_stage(run_name: str, metrics: dict[str, Any], run_record: dict[str, Any]) -> str:
    for candidate in (
        metrics.get("stage"),
        run_record.get("stage"),
        run_name,
    ):
        if isinstance(candidate, str):
            m = _STAGE_RE.search(candidate.replace("_", " "))
            if m:
                return m.group(1).upper()
    return "unassigned"


class RunsService:
    """Reads synced evaluation runs, training curves, and gallery assets under ARTIFACT_ROOT."""

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    def _eval_root(self) -> Path:
        return self.store.root / "runs" / "eval"

    def _train_root(self) -> Path:
        return self.store.root / "runs" / "train"

    def get_leaderboard(self, *, stage: str | None = None) -> list[dict[str, Any]]:
        """Discover validated eval runs under `runs/eval/` and return sorted leaderboard rows."""
        eval_root = self._eval_root()
        rows: list[dict[str, Any]] = []
        if eval_root.is_dir():
            for metrics_file in sorted(eval_root.glob("*/metrics.json")):
                try:
                    row = _load_leaderboard_row(metrics_file)
                except Exception:
                    continue
                run_dir = metrics_file.parent
                metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
                run_record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                row_stage = _infer_stage(run_dir.name, metrics, run_record)
                row["run_id"] = run_dir.name
                row["stage"] = row_stage
                row["has_pr_curve"] = (run_dir / "pr_curve.png").is_file()
                row["has_reliability"] = (run_dir / "reliability.png").is_file()
                row["has_gallery"] = (run_dir / "failures" / "index.json").is_file()
                if stage and row_stage.upper() != stage.upper():
                    continue
                rows.append(row)

        rows.sort(key=lambda r: float(r.get("map_50", 0.0)), reverse=True)
        return rows

    def _find_run_dir(self, run_id: str) -> Path:
        """Resolve `run_id` safely under `runs/eval/` or `runs/train/` (no path traversal)."""
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        for parent in (self._eval_root(), self._train_root()):
            cand = parent / run_id
            if cand.is_dir():
                return cand
        raise FileNotFoundError(f"Run '{run_id}' not found under {self.store.root / 'runs'}.")

    def _read_training_curves(self, train_dir: Path) -> list[dict[str, Any]]:
        csv_path = train_dir / "results.csv"
        if not csv_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for item in reader:
                cleaned: dict[str, Any] = {}
                for k, v in item.items():
                    if k is None:
                        continue
                    key = k.strip()
                    val = (v or "").strip()
                    try:
                        cleaned[key] = float(val)
                    except ValueError:
                        cleaned[key] = val
                if cleaned:
                    rows.append(cleaned)
        return rows

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        """Return metrics, run record, plots, gallery index, and training curves for `run_id`."""
        run_dir = self._find_run_dir(run_id)
        detail: dict[str, Any] = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "run_record": None,
            "metrics": None,
            "bench": None,
            "plots": {},
            "gallery": [],
            "training_curves": [],
        }

        if (run_dir / "run.json").is_file():
            detail["run_record"] = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if (run_dir / "metrics.json").is_file():
            detail["metrics"] = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if (run_dir / "bench.json").is_file():
            detail["bench"] = json.loads((run_dir / "bench.json").read_text(encoding="utf-8"))

        for plot_name in ("pr_curve.png", "reliability.png", "risk_coverage.png"):
            if (run_dir / plot_name).is_file():
                detail["plots"][plot_name] = f"/api/runs/{run_id}/asset/{plot_name}"

        gallery_index = run_dir / "failures" / "index.json"
        if gallery_index.is_file():
            raw_gallery = json.loads(gallery_index.read_text(encoding="utf-8"))
            items: list[dict[str, Any]] = []
            if isinstance(raw_gallery, dict):
                for kind in ("fp", "fn", "false_positives", "false_negatives"):
                    entries = raw_gallery.get(kind)
                    if isinstance(entries, list):
                        for entry in entries:
                            if isinstance(entry, dict):
                                fname = entry.get("file") or entry.get("image") or entry.get("path")
                                rel = f"failures/{Path(str(fname)).name}" if fname else None
                                items.append(
                                    {
                                        "kind": kind,
                                        **entry,
                                        "url": f"/api/runs/{run_id}/asset/{rel}" if rel else None,
                                    }
                                )
            elif isinstance(raw_gallery, list):
                for entry in raw_gallery:
                    if isinstance(entry, dict):
                        fname = entry.get("file") or entry.get("image") or entry.get("path")
                        rel = f"failures/{Path(str(fname)).name}" if fname else None
                        items.append(
                            {
                                **entry,
                                "url": f"/api/runs/{run_id}/asset/{rel}" if rel else None,
                            }
                        )
            detail["gallery"] = items

        # Training curves from this run dir or sibling train dir (if val_<train_run_id>)
        if (run_dir / "results.csv").is_file():
            detail["training_curves"] = self._read_training_curves(run_dir)
        elif run_id.startswith("val_"):
            train_dir = self._train_root() / run_id[4:]
            if train_dir.is_dir():
                detail["training_curves"] = self._read_training_curves(train_dir)

        return detail

    def resolve_run_asset(self, run_id: str, asset_path: str) -> Path:
        """Safely resolve a static plot or gallery file inside `run_id`."""
        run_dir = self._find_run_dir(run_id).resolve()
        target = (run_dir / asset_path).resolve()
        if run_dir not in target.parents:
            raise PermissionError("Path traversal outside run directory is forbidden.")
        if not target.is_file():
            raise FileNotFoundError(f"Asset not found: {asset_path}")
        return target
