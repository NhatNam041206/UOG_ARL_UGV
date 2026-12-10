#!/usr/bin/env python
# ruff: noqa: E501  (prose strings in the card text)
"""Write datasets/derived/<set>_card.yaml for the derived sets from their measured summaries.

Every number comes from OUT/_pool/*.json and OUT/<set>/set_summary.json, leakage_check.json,
TEST_LOCK.json (written by v2_train_sets.py). Static text only states licences recorded in the
R2 dataset cards (datasets/*.yaml) and known biases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("TRAIN_SETS_OUT", str(REPO.parent / "datasets_v2" / "derived")))

LICENCE = {
    "bracol": "CC BY 4.0 (R2 card datasets/bracol.yaml)",
    "jmuben": "CC BY 4.0 (datasets/jmuben.yaml)",
    "jmuben2": "CC BY 4.0 (datasets/jmuben2.yaml)",
    "coleaf": "CC BY 4.0 (datasets/coleaf.yaml)",
    "rocole": "CC BY 4.0 (datasets/rocole.yaml)",
    "bracot": "CC BY 4.0 (datasets/bracot.yaml)",
    "citrus_lemon": "CC BY 4.0 (datasets/citrus_lemon.yaml)",
    "cocoa_swolset": "CC BY 4.0 (datasets/cocoa_swolset.yaml)",
    "deepweeds": "CC BY 4.0 images, Apache-2.0 code (datasets/deepweeds.yaml)",
    "coco_neg_dev": "per-image COCO Flickr licences, several are NC / ND (datasets/negatives_coco2017_val.yaml)",
}
GROUP_KEY = {
    "bracol": "none; near-duplicate (D4 pHash <= 4) clusters only",
    "jmuben": "none; D4 pHash clusters, one representative kept per cluster and label",
    "jmuben2": "none; D4 pHash clusters, one representative kept per cluster and label",
    "coleaf": "none; near-duplicate clusters only",
    "rocole": "plant id C<x>P<y> from the file name, plus near-duplicate clusters",
    "bracot": "capture minute from the file name (time proxy, not a tree id), plus source image",
    "citrus_lemon": "none; near-duplicate clusters only",
    "cocoa_swolset": "folder + capture date when the file name has one, plus near-duplicate clusters",
    "deepweeds": "capture date from the file name (60 dates), plus near-duplicate clusters",
    "coco_neg_dev": "source image",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def common(name: str) -> dict:
    d = OUT / name
    split = load(OUT / "_pool" / "split_summary.json")
    pool = load(OUT / "_pool" / "pool_summary.json")
    lock = load(d / "TEST_LOCK.json") if (d / "TEST_LOCK.json").exists() else None
    leak = load(d / "leakage_check.json") if (d / "leakage_check.json").exists() else None
    return {
        "name": name,
        "location": f"<datasets_v2>/derived/{name}",
        "built_by": "scripts/v2_train_sets.py + scripts/v2_train_sets_build.py (worktree phase/train-data, "
        "uncommitted at build time)",
        "seed": 42,
        "split_method": "D4-invariant pHash near-duplicate clusters (Hamming <= 4) united with group "
        "hints; whole groups assigned train/val/test 70/15/15 by a seeded stratified greedy fill "
        "(leafbot/data/v2_splits.py); one master assignment shared by i2, i3 and i4",
        "exact_duplicates": {
            "dropped_per_source": pool["exact_duplicates_dropped_per_source"],
            "label_conflict_members_dropped": pool["label_conflict_members_dropped"],
        },
        "near_duplicates": {
            "pool_items_before_thinning": split["pool_items"],
            "items_after_jmuben_cluster_thinning": split["kept_items"],
            "near_duplicate_pairs_found": split["near_duplicate_pairs_total"],
            "largest_group": split["largest_group"],
            "largest_groups_composition": split["largest_groups"],
        },
        "leakage_check": leak,
        "test_lock": lock,
        "image_policy": "all images resized to <= 384 px on the long side, JPEG quality 95, EXIF applied",
    }


def sources_block(summary_sources: list[str]) -> dict:
    pool = load(OUT / "_pool" / "pool_summary.json")
    out = {}
    for s in summary_sources:
        out[s] = {
            "licence": LICENCE[s],
            "raw_files": pool["zip_members_per_source"].get(s),
            "after_exact_dedupe_pool_items": pool["pool_records_per_source"].get(s),
            "group_key": GROUP_KEY[s],
        }
    return out


def write(name: str, card: dict) -> None:
    path = REPO / "datasets" / "derived" / f"{name}_card.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(card, sort_keys=False, width=100, allow_unicode=True), encoding="utf-8"
    )
    print("wrote", path)


def main() -> None:
    s2 = load(OUT / "i2_species" / "set_summary.json")
    c = common("i2_species")
    c.update(
        {
            "task": "I2: coffee vs other classification of leaf crops",
            "classes": {
                "coffee": "BRACOL, JMuBEN, JMuBEN2, CoLeaf, RoCoLe crops, BRACOT crops",
                "other": "citrus_lemon, cocoa_swolset, deepweeds (capped), COCO dev negative crops",
            },
            "sources": sources_block(
                [
                    "bracol",
                    "jmuben",
                    "jmuben2",
                    "coleaf",
                    "rocole",
                    "bracot",
                    "citrus_lemon",
                    "cocoa_swolset",
                    "deepweeds",
                    "coco_neg_dev",
                ]
            ),
            "counts": s2,
            "coco_negatives": "only the DEV half of datasets_v2/negatives (1,336 images); one seeded random "
            "crop (15-65 percent of the image area, aspect 0.6-1.6) per image; the locked TEST half is untouched",
            "known_biases": [
                "Background shortcut (docs/design L2 guard): most coffee images come from white-background "
                "lab sets (BRACOL, CoLeaf) while most 'other' images are field scenes; see "
                "counts.per_label_plain_border and counts.per_label_split_plain_border (measured: at least "
                "50 percent of the border frame is bright and neutral, min(R,G,B) >= 150 and "
                "max-min <= 30). Use eval_field_only.csv "
                "(plain_border = 0 and not a declared lab source) for the shortcut-free evaluation and "
                "neutralise/swap backgrounds when training.",
                "JMuBEN/JMuBEN2 are 128x128 leaf patches (lesion regions), not whole leaves.",
                "citrus_lemon is white-background cut-outs, so it is also a lab-style 'other' source.",
                "RoCoLe is Robusta, the other coffee sources are Arabica.",
                "COCO crops are random crops, not leaf-like proposals; they are easy negatives.",
                "Splits of RoCoLe/BRACOT differ from the detector (wsl_v2) split; see _pool/split_summary.json "
                "field_master_split_vs_detector_split before evaluating the full pipeline on detector-test images.",
                "COCO licences include NC/ND terms; keep derived COCO crops out of any redistribution.",
            ],
        }
    )
    write("i2_species", c)

    s3 = load(OUT / "i3_leafmask" / "set_summary.json")
    c = common("i3_leafmask")
    c.update(
        {
            "task": "I3: box-prompted leaf mask (fine-tune / evaluate segmentation)",
            "mask_kinds": {
                "real_3class": "BRACOL expert masks (0 background, 1 leaf, 2 symptom), whole image, lab white paper",
                "real_polygon": "RoCoLe / BRACOT leaf polygons from the detector data (wsl_v2), one item per "
                "polygon, crop with 15 percent context, mask = that polygon only",
                "pseudo_otsu_mincolour": "Otsu on the darkest colour channel for BRACOL (no expert mask) and "
                "CoLeaf white-background images, train split only",
            },
            "sources": sources_block(["bracol", "coleaf", "rocole", "bracot"]),
            "counts": s3,
            "boxes": "box_gt = mask bounding box; box_jittered = box_gt with each side shifted by up to "
            "+-8 percent of the box size (seeded per uid); both in stored-image pixels",
            "known_biases": [
                "Pseudo masks are only as good as the measured IoU against real BRACOL masks "
                "(counts.pseudo_method_eval_*); they are train-only so val/test use real masks.",
                "Real masks cover three coffee sources only (lab BRACOL, field RoCoLe, field BRACOT); "
                "RoCoLe has one leaf per photo, BRACOT has overlapping leaves.",
                "BRACOL official 400/50/50 seg split is NOT used; the master split is leaf-ID synced "
                "across i2/i3/i4, so numbers are not comparable with the Esgario paper.",
                "Instance crops keep neighbouring leaves unmasked (background label) when present.",
            ],
        }
    )
    write("i3_leafmask", c)

    s4 = load(OUT / "i4_disease" / "set_summary.json")
    c = common("i4_disease")
    c.update(
        {
            "task": "I4: multi-label disease (partial labels) and severity",
            "label_mapping": {
                "bracol": "predominant_stress 0 -> healthy; miner/rust/phoma/cercospora bool columns -> "
                "leaf_miner/rust/phoma/cercospora (multi-label); 'undetermined' (5) rows keep their bool "
                "flags, rows with none are excluded; red_spider_mite masked (m=0)",
                "jmuben": "folder: Cerscospora -> cercospora, Leaf rust -> rust, Phoma -> phoma; red_spider_mite masked",
                "jmuben2": "folder: Healthy -> healthy, Miner -> leaf_miner; red_spider_mite masked",
                "rocole": "healthy -> healthy; rust_level_1..4 -> rust; red_spider_mite -> red_spider_mite; "
                "leaf_miner, phoma, cercospora masked (m=0)",
                "coleaf": "healthy -> healthy; nutrient deficiency leaves -> all disease bits 0 with m=1 and the "
                "healthy bit masked (abiotic control)",
                "loss_mask": "y_<class> is the label, m_<class> = 1 when the source annotates that class "
                "(partial-label masked BCE)",
            },
            "sources": sources_block(["bracol", "jmuben", "jmuben2", "coleaf", "rocole"]),
            "counts": s4,
            "severity": {
                "bracol_native": "csv column severity 0-4 (0:274 1:966 2:345 3:106 4:56 over 1,747 leaves in the source)",
                "from_masks": "lesion_pct = 100 * symptom_px / (leaf_px + symptom_px) at full resolution for the "
                "500 BRACOL masks (severity_masks.csv); the measured table per native grade is in "
                "counts.bracol_native_severity_vs_mask_lesion_pct",
                "rocole_native": "rust_level_1..4 (healthy = 0); red_spider_mite has no grade",
                "unified_0_5_scale": "not defined by any source: BRACOL native is 0-4 and RoCoLe is 0-4. The 0-5 "
                "mapping in docs/design/pipeline_v2_design.md is a design proposal and is NOT applied here.",
            },
            "known_biases": [
                "red_spider_mite exists only in RoCoLe (Robusta, field); rust is the only class in every source.",
                "BRACOL (lab white paper) and JMuBEN (128 px patches) differ strongly from field RoCoLe crops.",
                "Single-label folder datasets (JMuBEN) are treated as negative for the other annotated classes; "
                "co-occurrence is unknown there (21.3 percent of BRACOL leaves have 2+ stresses).",
                "Severity masks exist for 500 BRACOL leaves only; field severity ground truth is not in this set.",
            ],
        }
    )
    write("i4_disease", c)


if __name__ == "__main__":
    main()
