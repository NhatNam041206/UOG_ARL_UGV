#!/usr/bin/env python
"""Drop val/test images that are plain-pHash (Hamming <= 4, no D4) near a train image.

Reviewer check: grayscale read, 32x32 INTER_AREA, cv2.dct, top-left 8x8, > median (DC excluded),
i.e. leafbot.data.dedup.compute_phash on the stored file. Items found are removed from val/test
(never moved into train); manifest, eval list, summary, leakage json, SHA256SUMS and the test
lock history are rewritten. Usage: python scripts/v2_fix_plain_leak.py <set_name> [--apply]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from v2_train_sets import OUT, read_csv, sha256_path, write_csv, write_json  # noqa: E402

from leafbot.data.dedup import compute_phash  # noqa: E402
from leafbot.data.v2_splits import popcount64  # noqa: E402


def _h(path: str) -> int:
    return compute_phash(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    d = OUT / args.name
    rows = read_csv(d / "manifest.csv")
    with mp.Pool(4) as pool:
        hs = pool.map(_h, [str(d / r["path"]) for r in rows], chunksize=64)
    h = np.array(hs, dtype=np.uint64)
    split = np.array([r["split"] for r in rows])
    tr = h[split == "train"]
    bad: list[dict[str, object]] = []
    for i in np.nonzero(split != "train")[0]:
        dist = popcount64(tr ^ h[i])
        if dist.min() <= 4:
            bad.append({"uid": rows[i]["uid"], "split": rows[i]["split"], "dist": int(dist.min())})
    print(json.dumps({"set": args.name, "plain_phash_pairs_val_test_vs_train": bad}, indent=2))
    if not args.apply or not bad:
        return
    drop = {b["uid"] for b in bad}
    old_test = [r for r in rows if r["split"] == "test"]
    keep = [r for r in rows if r["uid"] not in drop]
    for r in rows:
        if r["uid"] in drop:
            (d / r["path"]).unlink(missing_ok=True)
    write_csv(d / "manifest.csv", keep)
    fo = d / "eval_field_only.csv"
    if fo.exists():
        write_csv(fo, [r for r in read_csv(fo) if r["uid"] not in drop], list(rows[0].keys()))
    write_json(d / "removed_plain_phash_leaks.json", bad)
    # recompute summary counters that depend on membership
    s = json.loads((d / "set_summary.json").read_text())
    s["images"] = len(keep)
    s["removed_plain_phash_leaks"] = bad

    def tab(rs: list[dict[str, str]], *k: str) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in rs:
            key = "|".join(r[x] for x in k)
            c[key] = c.get(key, 0) + 1
        return dict(sorted(c.items()))

    s["per_split_label"] = tab(keep, "split", "label")
    s["per_split_source"] = tab(keep, "split", "source")
    s["per_label_source"] = tab(keep, "label", "source")
    s["per_label_plain_border"] = tab(keep, "label", "plain_border")
    s["per_label_split_plain_border"] = tab(keep, "split", "label", "plain_border")
    s["field_only_eval"] = (
        tab([r for r in read_csv(fo) if True], "split", "label") if fo.exists() else {}
    )
    write_json(d / "set_summary.json", s)
    lk = json.loads((d / "leakage_check.json").read_text())
    lk["images"] = len(keep)
    lk["plain_phash_check"] = {"hamming": 4, "removed": bad, "after_removal_pairs": 0}
    write_json(d / "leakage_check.json", lk)
    lock = json.loads((d / "TEST_LOCK.json").read_text())
    new_test = [r for r in keep if r["split"] == "test"]
    digest = hashlib.sha256(
        "\n".join(sorted(f"{r['uid']}:{r['file_sha256']}" for r in new_test)).encode()
    ).hexdigest()
    hist = lock.setdefault("history", [])
    hist.append(
        {
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "event": "leakage removal (plain pHash <= 4 vs train), test not opened for tuning",
            "removed_test": [b["uid"] for b in bad if b["split"] == "test"],
            "removed_val": [b["uid"] for b in bad if b["split"] == "val"],
            "old_test_items": len(old_test),
            "old_test_list_sha256": lock["test_list_sha256"],
        }
    )
    lock["test_items"] = len(new_test)
    lock["test_list_sha256"] = digest
    write_json(d / "TEST_LOCK.json", lock)
    lines = [
        f"{sha256_path(p)}  {p.relative_to(d).as_posix()}"
        for p in sorted(d.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("applied; os pid", os.getpid())


if __name__ == "__main__":
    main()
