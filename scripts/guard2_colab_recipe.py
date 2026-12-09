"""Write the Colab-ready hard-negative recipe manifest (guard v2 section 3). Nothing is trained.

Reads only the negatives manifests (no images, no detector) and selects, deterministically, the
empty-label images of the recipe from the DEV halves (the TEST halves stay locked). The recipe
itself is `configs/colab/guard2_hard_negative_recipe.yaml`; this script turns its mix into
`configs/colab/guard2_recipe_manifest.csv` for the Colab pack builder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
NEG_ROOT_NOTE = "datasets_v2/negatives (outside git)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--recipe", type=Path, default=REPO / "configs/colab/guard2_hard_negative_recipe.yaml"
    )
    ap.add_argument("--coco-manifest", type=Path, required=True)
    ap.add_argument("--drawings-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "configs/colab/guard2_recipe_manifest.csv")
    ap.add_argument("--empty-share", type=float, default=None, help="override the recipe share")
    args = ap.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    share = (
        args.empty_share if args.empty_share is not None else recipe["empty_label"]["share_default"]
    )
    base = recipe["positives"]["images"] + recipe["composites"]["count"]
    n_empty = round(share * base / (1.0 - share))
    rows: dict[str, list[dict[str, str]]] = {}
    for mpath in (args.coco_manifest, args.drawings_manifest):
        with mpath.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["split"] != "dev":
                    continue  # the test halves stay locked
                rows.setdefault(r["group"], []).append(r)
    out_rows: list[dict[str, str]] = []
    for group, weight in recipe["empty_label"]["mix"].items():
        pool = sorted(
            rows.get(group, []),
            key=lambda r: hashlib.sha256((recipe["seed"] + r["rel_path"]).encode()).hexdigest(),
        )
        take = min(len(pool), round(weight * n_empty))
        for r in pool[:take]:
            out_rows.append(
                {
                    "rel_path": r["rel_path"],
                    "group": group,
                    "split": "dev",
                    "role": "empty_label",
                    "synthetic": r.get("synthetic", "0"),
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rel_path", "group", "split", "role", "synthetic"])
        w.writeheader()
        w.writerows(out_rows)
    print(
        {
            "empty_label_share": share,
            "target_empty": n_empty,
            "written": len(out_rows),
            "root": NEG_ROOT_NOTE,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
