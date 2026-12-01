"""P9.2 final test: one evaluation on the frozen test split, negatives, and bench, then FINAL.md.

Gates, in order (each refusal raises `FinalRefused`):
1. `freeze.yaml` verifies (every hash re-checked).
2. The freeze's `synthetic` flag matches the mode: a real freeze never runs in dry-run mode and
   a synthetic freeze only runs in dry-run mode.
3. Real run only: `freeze.approved` exists next to `freeze.yaml` and contains the `freeze_id`
   (the boss writes it; this code never creates it).
4. Real run only: no `final.lock` exists. It is created exclusively before the test split is
   opened, so a run that crashes midway still counts as the one use of the test split.

The report is generated only from the run folder (metrics.json, ece.json, reject.json, bench.json,
run.json, failures/index.json, final_run.json). Dry-run reports carry no PASS/MISS verdicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from leafbot.confidence.calibrate import match_detections_to_gt_labels
from leafbot.core.config import PipelineConfig
from leafbot.eval.bench import benchmark_pipeline
from leafbot.eval.calibration import compute_ece
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.freeze.freeze import load_freeze, verify_freeze
from leafbot.storage import atomic_write_json, atomic_write_text

APPROVAL_NAME = "freeze.approved"
LOCK_NAME = "final.lock"
FINAL_REPORT_NAME = "FINAL.md"
DRY_RUN_REPORT_NAME = "FINAL_dry_run_synthetic.md"
IOU_THRESHOLD = 0.5

# Targets exactly as written in the plan. Anything not listed has no target in the plan.
TARGET_MAP_50 = 0.85  # agy-implementation-plan section 1 / design plan section 1 (DT3 objective 2)
TARGET_FPS = 10.0  # design plan section 1 (speed target >= 10 FPS end to end)
TARGET_ACCEPTED_ERROR = 0.05  # design plan section 6 item 5 (errors among accepted <= 5%)


class FinalRefused(RuntimeError):
    """The final run is refused by a gate. The message says which gate and why."""


@dataclass(frozen=True)
class FinalPaths:
    freeze: Path
    approved: Path
    lock: Path


def _paths(freeze_path: Path) -> FinalPaths:
    base = Path(freeze_path).parent
    return FinalPaths(Path(freeze_path), base / APPROVAL_NAME, base / LOCK_NAME)


def check_gates(freeze_path: Path, *, dry_run: bool) -> dict[str, Any]:
    """Run gates 1-4 without writing anything. Return the loaded freeze document."""
    report = verify_freeze(freeze_path)
    if not report.ok:
        bad = "; ".join(f"{c.name}: {c.detail}" for c in report.mismatches)
        raise FinalRefused(f"freeze.yaml does not verify: {bad}")
    doc = load_freeze(freeze_path)
    synthetic = bool(doc.get("synthetic"))
    if dry_run and not synthetic:
        raise FinalRefused("--dry-run-synthetic needs a synthetic freeze (never the real freeze).")
    if not dry_run and synthetic:
        raise FinalRefused(
            "This freeze is synthetic; it can only be used with --dry-run-synthetic."
        )
    if not dry_run:
        paths = _paths(freeze_path)
        if not paths.approved.is_file():
            raise FinalRefused(
                f"Missing {APPROVAL_NAME} next to {freeze_path}. Only the boss creates it."
            )
        approval_text = paths.approved.read_text(encoding="utf-8")
        if str(doc["freeze_id"]) not in approval_text:
            raise FinalRefused(
                f"{APPROVAL_NAME} does not contain freeze_id {doc['freeze_id']}; "
                "approval must name the freeze it approves."
            )
        if paths.lock.exists():
            raise FinalRefused(
                f"{LOCK_NAME} exists ({paths.lock}): the test split was already opened once. "
                "A second final run is refused."
            )
    return doc


def _acquire_lock(lock_path: Path, run_id: str, freeze_id: str) -> None:
    payload = {
        "run_id": run_id,
        "freeze_id": freeze_id,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    try:
        with lock_path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
    except FileExistsError as exc:
        raise FinalRefused(f"{LOCK_NAME} already exists ({lock_path}).") from exc


def _reject_and_ece(
    run_dir: Path, coco_gt_path: Path, accept_threshold: float, calibrated: bool, metrics: dict
) -> None:
    """Write ece.json and reject.json for the test run, computed from its detections.json."""
    preds = json.loads((run_dir / "detections.json").read_text(encoding="utf-8"))
    gt = json.loads(coco_gt_path.read_text(encoding="utf-8"))
    scores, labels = match_detections_to_gt_labels(gt, preds, iou_threshold=IOU_THRESHOLD)
    ece = compute_ece(scores, labels) if scores.size else None
    ece_payload: dict[str, Any] = {
        "num_samples": int(scores.size),
        "scores_are_calibrated": bool(calibrated),
        "ece": ece["ece"] if ece else None,
        "bins": ece["bins"] if ece else [],
    }
    atomic_write_json(run_dir / "ece.json", ece_payload)

    total = len(preds)
    rejected = int(sum(1 for p in preds if float(p["score"]) < accept_threshold))
    tp_fp = int(metrics.get("tp", 0)) + int(metrics.get("fp", 0))
    accepted_error = (1.0 - float(metrics["precision_at_op"])) if tp_fp > 0 else None
    atomic_write_json(
        run_dir / "reject.json",
        {
            "rule": "score_cal < accept_threshold (leaf-level rules not included)",
            "accept_threshold": accept_threshold,
            "total_detections": total,
            "rejected_by_threshold": rejected,
            "reject_rate": round(rejected / total, 6) if total else 0.0,
            "accepted_detections": tp_fp,
            "accepted_error_rate": round(accepted_error, 6) if accepted_error is not None else None,
        },
    )


def run_final(
    freeze_path: Path,
    *,
    out_root: Path,
    reports_dir: Path,
    dry_run: bool = False,
    bench_frames: int = 500,
    bench_warmup: int = 50,
    top_n: int = 10,
) -> Path:
    """Run the single final evaluation for `freeze_path`; return the path of the written report."""
    freeze_path = Path(freeze_path)
    doc = check_gates(freeze_path, dry_run=dry_run)
    freeze_id = str(doc["freeze_id"])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    prefix = "dryrun" if dry_run else "final"
    run_id = f"{prefix}_{freeze_id}_{stamp}"
    final_dir = Path(out_root) / run_id
    final_dir.mkdir(parents=True, exist_ok=False)

    if not dry_run:
        _acquire_lock(_paths(freeze_path).lock, run_id, freeze_id)

    cfg = PipelineConfig.model_validate(doc["pipeline"]["config"])
    ds = doc["dataset"]
    calibrated = doc.get("calibrator") is not None
    accept = float(cfg.confidence.accept_threshold)
    manifest = (ds.get("manifest") or {}).get("path")
    coco_test = Path(ds["coco_test"]["path"])
    test_dir = final_dir / "test"

    metrics = evaluate_detector_on_coco(
        cfg,
        coco_test,
        Path(ds["images_root"]),
        test_dir,
        split="test",
        allow_test_freeze=True,
        manifest_path=Path(manifest) if manifest else None,
        negatives_dir=Path(ds["negatives_dir"]),
        dataset_version=str(ds["version"]),
        top_n_gallery=top_n,
    )
    _reject_and_ece(test_dir, coco_test, accept, calibrated, metrics)

    benchmark_pipeline(
        cfg,
        out_dir=final_dir / "bench",
        frames=bench_frames,
        warmup=bench_warmup,
        allow_cloud=dry_run,
        dataset_version=str(ds["version"]),
    )

    run_record = build_run_record(
        cfg,
        weights_hash=str(doc["weights"]["sha256"]),
        dataset_version=str(ds["version"]),
        run_kind="final_dry_run" if dry_run else "final",
        extra={"freeze_id": freeze_id, "synthetic": bool(doc.get("synthetic")), "dry_run": dry_run},
    )
    write_run_record(final_dir, run_record)
    atomic_write_json(
        final_dir / "final_run.json",
        {
            "run_id": run_id,
            "freeze_id": freeze_id,
            "freeze_path": str(freeze_path),
            "dry_run": bool(dry_run),
            "synthetic": bool(doc.get("synthetic")),
            "dataset_version": ds["version"],
            "test_run": "test",
            "bench_run": "bench",
            "bench_frames": bench_frames,
            "bench_warmup": bench_warmup,
            "created_utc": datetime.now(UTC).isoformat(),
        },
    )
    report_name = DRY_RUN_REPORT_NAME if dry_run else FINAL_REPORT_NAME
    return render_final_report(final_dir, reports_dir / report_name)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _verdict(value: float | None, target: float, *, at_least: bool, synthetic: bool) -> str:
    if synthetic:
        return "n/a (synthetic dry run, no verdict)"
    if value is None:
        return "MISS (no value)"
    ok = value >= target if at_least else value <= target
    return "PASS" if ok else "MISS"


def render_final_report(final_dir: Path, out_path: Path) -> Path:
    """Write FINAL.md using only the files inside `final_dir` (run folders are the only source)."""
    final_dir = Path(final_dir)
    info = _load(final_dir / "final_run.json")
    run = _load(final_dir / "run.json")
    metrics = _load(final_dir / "test" / "metrics.json")
    ece = _load(final_dir / "test" / "ece.json")
    reject = _load(final_dir / "test" / "reject.json")
    bench = _load(final_dir / "bench" / "bench.json")
    test_run = _load(final_dir / "test" / "run.json")
    bench_run = _load(final_dir / "bench" / "run.json")
    synthetic = bool(info["synthetic"])
    dry = bool(info["dry_run"])

    map_50 = float(metrics["map_50"])
    fps = float(bench["fps"])
    accepted_error = reject.get("accepted_error_rate")
    rows = [
        (
            "mAP@0.5 (test)",
            _fmt(map_50),
            f">= {TARGET_MAP_50} (DT3 objective 2)",
            _verdict(map_50, TARGET_MAP_50, at_least=True, synthetic=synthetic),
        ),
        (
            "FP per image (negatives)",
            _fmt((metrics.get("negatives") or {}).get("fp_per_image")),
            "no target in plan (reported)",
            "no target in plan",
        ),
        (
            "Latency p50 (ms, bench)",
            _fmt(bench["p50_ms"], 2),
            "no target in plan",
            "no target in plan",
        ),
        (
            "Latency p95 (ms, bench)",
            _fmt(bench["p95_ms"], 2),
            "no target in plan (p95 reported)",
            "no target in plan",
        ),
        (
            "FPS (bench)",
            _fmt(fps, 2),
            f">= {TARGET_FPS:g} FPS",
            _verdict(fps, TARGET_FPS, at_least=True, synthetic=synthetic),
        ),
        ("ECE (test)", _fmt(ece.get("ece")), "no target in plan (reported)", "no target in plan"),
        (
            "Reject rate (score < accept threshold)",
            _fmt(reject.get("reject_rate")),
            "no target in plan (reported)",
            "no target in plan",
        ),
        (
            "Accepted error rate (1 - precision at op)",
            _fmt(accepted_error),
            f"<= {TARGET_ACCEPTED_ERROR}",
            _verdict(
                accepted_error,
                TARGET_ACCEPTED_ERROR,
                at_least=False,
                synthetic=synthetic,
            ),
        ),
    ]

    title = "Leafbot final test report (P9.2)"
    if dry:
        banner = (
            "**SYNTHETIC DRY RUN. This is NOT the final test. It ran on a synthetic dataset, "
            "so the numbers say nothing about Leafbot, and no verdict is given.**"
        )
    else:
        banner = (
            "Final test on the frozen local test split, run once (freeze and approval checked)."
        )
    lines = [
        f"# {title}",
        "",
        banner,
        "",
        f"- Run: `{info['run_id']}`",
        f"- Freeze: `{info['freeze_id']}` (`{info['freeze_path']}`)",
        f"- Dataset version: `{info['dataset_version']}`, split: `test`, synthetic: `{synthetic}`",
        f"- Git SHA (run.json): `{run.get('git_sha')}`",
        f"- Config hash: `{run.get('config_hash')}`, weights hash: `{run.get('weights_hash')}`",
        f"- Backend: `{test_run.get('backend')}`",
        "",
        "## Acceptance table",
        "",
        "| Metric | Value | Plan target | Verdict |",
        "|---|---|---|---|",
    ]
    lines += [f"| {m} | {v} | {t} | {d} |" for m, v, t, d in rows]
    lines += ["", "## Slices (test split, from metrics.json)", ""]
    slices = metrics.get("slices") or {}
    if slices:
        lines += ["| Slice | Tag | GT boxes | mAP@0.5 | P@op | R@op |", "|---|---|---|---|---|---|"]
        for col, tags in slices.items():
            for tag, sm in tags.items():
                lines.append(
                    f"| {col} | {tag} | {_fmt(sm.get('num_gt'), 0)} | {_fmt(sm.get('map_50'))} "
                    f"| {_fmt(sm.get('precision_at_op'))} | {_fmt(sm.get('recall_at_op'))} |"
                )
    else:
        lines.append("No manifest was given, so no slices were computed.")
    lines += ["", "## Failure gallery (test split)", ""]
    index_path = final_dir / "test" / "failures" / "index.json"
    if index_path.is_file():
        index = _load(index_path)
        for kind in ("false_positives", "false_negatives"):
            entries = index.get(kind, [])
            lines.append(f"- {kind}: {len(entries)} image(s)")
            for entry in entries:
                lines.append(
                    f"  - `test/failures/{entry['file']}` (source `{entry['source']}`, "
                    f"FP {entry['fp_count']}, FN {entry['fn_count']})"
                )
    else:
        lines.append("No failure gallery was written.")
    lines += [
        "",
        "## Run folders",
        "",
        "| Run | Path | Git SHA | Config hash |",
        "|---|---|---|---|",
        f"| test | `test/` | `{test_run.get('git_sha')}` | `{test_run.get('config_hash')}` |",
        f"| bench | `bench/` | `{bench_run.get('git_sha')}` | `{bench_run.get('config_hash')}` |",
        "",
        "Numbers in this report are copied from the run folders above; none were typed by hand.",
        "",
    ]
    atomic_text = "\n".join(lines)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, atomic_text)
    return out


__all__ = [
    "FinalRefused",
    "check_gates",
    "render_final_report",
    "run_final",
]
