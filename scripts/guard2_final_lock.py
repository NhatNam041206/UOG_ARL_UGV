"""ONE-SHOT locked evaluation of guard v2 on the held-out halves (AC-GUARD2-08).

Opens, at most once each, behind lock files: the COCO negatives TEST half, the drawings TEST
half and the `wsl_v2` test split. The frozen parameters come from `fit_eval.json`
(`v2_flatness` and `v1_shipped`); nothing is tuned here. A second run is refused by the locks.
The composites TEST half is opened by `guard2_composite_bench.py --final` (its own lock).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from leafbot.confidence.leafness_guard import LeafnessGuard
from scripts.guard2_collect import collect_items
from scripts.guard2_common import DEFAULT_OUT, load_pickle, take_lock
from scripts.guard2_fit import build_features, dev_fppi, guard_cfg_from, val_metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--confirm-final", action="store_true")
    args = ap.parse_args()
    if not args.confirm_final:
        raise SystemExit("Refusing: pass --confirm-final to open the held-out halves once.")
    fit = json.loads((args.out / "fit_eval.json").read_text(encoding="utf-8"))
    take_lock(args.out / "locks" / "final_test_halves.lock", "neg test + drawings test + wsl test")
    cache = collect_items(["neg_test", "draw_test", "wsl_test"])
    rows = build_features(cache)
    report: dict[str, Any] = {"frozen_params": fit["params"]["v2_flatness"]}
    guards = {
        "no_guard": None,
        "v1_shipped": LeafnessGuard(guard_cfg_from(fit["params"]["v1_shipped"])),
        "v2_flatness": LeafnessGuard(guard_cfg_from(fit["params"]["v2_flatness"])),
    }
    report["test_fppi"] = {
        name: dev_fppi(rows, cache, g, ("neg_test", "draw_test")) for name, g in guards.items()
    }
    report["wsl_test"] = {
        name: val_metrics(rows, cache, g, "wsl_test", "coco_test.json")
        for name, g in guards.items()
    }
    (args.out / "final_test_once.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    _ = load_pickle
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
