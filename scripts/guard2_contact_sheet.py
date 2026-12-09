"""Write a contact sheet (random thumbnails per group) so a human can look at a negative set."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = list(csv.DictReader(args.manifest.open("r", encoding="utf-8")))
    groups = sorted({r["group"] for r in rows})
    tile_w, tile_h = 200, 150
    sheets = []
    for g in groups:
        gr = [r for r in rows if r["group"] == g]
        pick = rng.choice(len(gr), size=min(args.per_group, len(gr)), replace=False)
        tiles = []
        for i in pick:
            img = cv2.imread(str(args.root / gr[int(i)]["rel_path"]), cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((tile_h, tile_w, 3), np.uint8)
            tiles.append(cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        while len(tiles) % args.cols:
            tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
        grid = np.vstack(
            [np.hstack(tiles[r : r + args.cols]) for r in range(0, len(tiles), args.cols)]
        )
        cv2.putText(grid, g, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        sheets.append(grid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for g, sh in zip(groups, sheets, strict=True):
        cv2.imwrite(str(args.out.with_name(f"{args.out.stem}_{g}.jpg")), sh)
    print("wrote", len(sheets), "sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
