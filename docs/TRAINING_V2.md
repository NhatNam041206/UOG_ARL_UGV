# Leafbot Vision — Pipeline v2 Derived Datasets & Training Guide (I2 / I3 / I4)

This document records how the three v2 derived datasets (`i2_species`, `i3_leafmask`, `i4_disease`) were built, verified for zero leakage, locked, trained, and evaluated on the local WSL2 RTX 3050 Ti (4 GB) GPU.

All counts and metrics below are cited directly from `docs/superpowers/handoffs/2026-12-10-train-data/implementation-report.md`, `docs/superpowers/handoffs/2026-12-10-train-data/review-01.md`, and the derived cards under `datasets/derived/`.

---

## 1. Derived Training Sets (`<datasets_v2>/derived/`)

Derived dataset cards live under `datasets/derived/` (separate from the downloadable raw cards in `datasets/*.yaml`):
- `datasets/derived/i2_species_card.yaml`
- `datasets/derived/i3_leafmask_card.yaml`
- `datasets/derived/i4_disease_card.yaml`

### Master Split & Anti-Leakage Method (`leafbot/data/v2_splits.py`, `scripts/v2_train_sets.py`)
- **Pool:** `29,197` deduped items (resized `<= 384 px`, JPEG q95, EXIF applied). Exact SHA-256 duplicates and conflicting-label duplicates are dropped; JMuBEN / JMuBEN2 near-duplicate bursts are thinned to 1 representative per D4 pHash cluster and label.
- **Re-hashing stored files:** pHash is recomputed on the stored JPEG files (`rehash` stage) before splitting so JPEG re-encoding cannot create cross-split near-duplicates.
- **Group + D4 pHash clustering:** D4-invariant pHash near-duplicate clusters (Hamming `<= 4` across all 8 dihedral transforms) are united with dataset group hints (RoCoLe plant ID `C#P#`, BRACOT capture minute, DeepWeeds capture date, CocoaSwolSet folder+date). Whole groups are assigned 70/15/15 (`train`/`val`/`test`, `seed=42`) via stratified greedy fill — one shared master assignment across `i2`, `i3`, and `i4`.
- **Independent verification & locking:** `verify` runs an exact dense D4 pHash cross-split check (`0 / 0 / 0` cross-split pairs on all 3 sets); an independent plain-DCT pHash audit removed 3 borderline `i2_species` items (`scripts/v2_fix_plain_leak.py i2_species --apply`). Each set has `SHA256SUMS` and `TEST_LOCK.json`.

### Dataset Summary

| Derived Set | Total Items | Train / Val / Test | Sources | Target & Key Rules |
| --- | ---: | --- | --- | --- |
| **`i2_species`** | 14,685 | 10,342 / 2,183 / 2,160 | Coffee: BRACOL, RoCoLe, BRACOT, CoLeaf, JMuBEN, JMuBEN2. Other: DeepWeeds (capped 3,000), Citrus Lemon, CocoaSwolSet, COCO 2017 val DEV crops (1,336; locked test half untouched). | Binary `coffee` vs `other`. Includes `eval_field_only.csv` (val `1,443`, test `1,429`) excluding plain-border lab images to test for background shortcuts. |
| **`i3_leafmask`** | 5,259 | 4,147 / 559 / 553 | Real masks: BRACOL (500 3-class), RoCoLe (1,558 polygons), BRACOT (1,662 polygons). Train-only pseudo masks: Otsu darkest-channel on BRACOL (868) + CoLeaf (671). | Box-prompted binary leaf mask (`box_gt` + seeded `±8%` `box_jittered`). Val/test contain **real masks only** (`eval_real_only.csv`). |
| **`i4_disease`** | 5,271 | 3,691 / 794 / 786 | BRACOL (1,744), RoCoLe (1,558), CoLeaf (966), JMuBEN (695), JMuBEN2 (308). | 6-class partial-label multi-label (`healthy`, `rust`, `leaf_miner`, `cercospora`, `phoma`, `red_spider_mite`) with loss masks `m_<class>`. Severity table from 500 BRACOL full-res 3-class symptom masks (`severity_masks.csv`, native grade **0–4**). |

---

## 2. Build & Training Commands

Environment variables (defaults resolve relative to the parent of the repo or `~/leafbot-run`):
- `UGV_ROOT`: root containing `datasets_v2/` and `colab_datasets/`
- `TRAIN_SETS_OUT`: derived datasets output root (default `<UGV_ROOT>/datasets_v2/derived`)
- `WSL_V2_DIR`: local `wsl_v2` detector dataset root (default `~/leafbot-run/data_local/wsl_v2`)
- `TRAIN_CACHE` / `TRAIN_RUNS`: WSL ext4 cache and run directories (defaults under `~/leafbot-run/`)

### Step 1: Build, Verify, Lock & Write Derived Cards
```bash
source ~/leafbot-run/env.sh
python scripts/v2_train_sets.py pool --workers 4
python scripts/v2_train_sets.py rehash --workers 4
python scripts/v2_train_sets.py split
python scripts/v2_train_sets.py build
python scripts/v2_train_sets.py verify
python scripts/v2_train_sets.py lock
python scripts/v2_fix_plain_leak.py i2_species --apply
python scripts/v2_make_cards.py
```

### Step 2: Train & One-Shot Test Evaluation (Seed `42`)
```bash
# Train (AdamW + 1-epoch warmup cosine, fp16 autocast, best val checkpoint -> ONNX opset 17)
python scripts/v2_train_i2.py train --model mobilenetv4_conv_small --run-id mnv4_s42   # 25 ep, 224 px
python scripts/v2_train_i2.py train --model convnext_atto --run-id cnatto_s42          # control
python scripts/v2_train_i4.py train --run-id cnatto_s42                                # 35 ep, 256 px
python scripts/v2_train_i3.py train --run-id unet_r18_s42                              # 50 ep, 256 px

# One-shot locked test evaluation (writes TEST_EVAL_LOCK.json before opening test split)
python scripts/v2_train_i2.py test --run-id mnv4_s42
python scripts/v2_train_i4.py test --run-id cnatto_s42
python scripts/v2_train_i3.py test --run-id unet_r18_s42
```

---

## 3. Summary of Validation & One-Shot Test Results (Seed `42`)

All numbers below are from `2026-12-10-train-data/implementation-report.md` §8.2–8.4 and the run `metrics.json` / `test_metrics.json` files (95% bootstrap CIs = 1,000 image resamples, seed `42`):

| Task & Run | Model | Selection Metric (Val) | One-Shot Test Result (95% CI) | ONNX Parity Max Diff (`n=32`) |
| --- | --- | --- | --- | ---: |
| **I2 (`mnv4_s42`)** | MobileNetV4-Conv-S (`224 px`) | Val AUROC `1.0000`, acc `0.9991`, field-only acc `0.9986` (`thr=0.818`) | Overall acc `0.9986` (`0.9968–1.0000`), F1 `0.9985`; field-only acc `0.9979` (`0.9951–1.0000`), F1 `0.9975` (`n=1,429`) | `4.5e-06` (train export); `1.19e-07` (plugin parity) |
| **I3 (`unet_r18_s42`)** | `smp.Unet(resnet18)` 4-ch (`256 px`) | Val real-mask mIoU `0.9561` (vs GrabCut `0.6238`, `n=559`) | Test mIoU **`0.9554`** (`0.9519–0.9586`) vs GrabCut `0.6275` (`0.6020–0.6503`), diff `+0.3279` (`n=553`) | `2.0e-05` (train export); `1.91e-06` (plugin parity) |
| **I4 (`cnatto_s42`)** | ConvNeXt-Atto (`256 px`, 6 classes) | Val macro AP `0.9164`, macro F1 `0.8677` (`n=794`) | Direct test macro AP `0.9127`, macro F1 `0.8362` (`n=786`). Per-class F1: healthy `0.942` (`0.914–0.965`), rust `0.913` (`0.887–0.938`), leaf_miner `0.904` (`0.857–0.942`), phoma `0.930` (`0.886–0.970`), cercospora `0.685` (`0.593–0.762`), red_spider_mite `0.643` (`0.489–0.771`) | `1.5e-05` (train export); `1.64e-06` (plugin parity) |
| **I4 Severity (BRACOL masks)** | 4 train-fit cut points `[0.38, 4.57, 9.98, 14.14]` % | Val grade acc `0.928`, QWK `0.940` (`n=69`) | Test grade acc `0.868`, QWK `0.917`, Spearman `0.901` (`n=76`) | Exact match (`0.927536`) |

---

## 4. Known Caveats (Binding on Quoting These Numbers)

1. **I2 P6 tripwire — in-domain only:** I2 is near-perfect (`0.9986` acc) on its own split; dataset visual style differs between coffee and non-coffee sources, and background replacement covers plain borders only. **Cross-domain field accuracy is not measured.**
2. **Single seed (`seed=42`):** the 5-seed protocol was not run; seed variance is not measured.
3. **I4 weak/rare classes:** `red_spider_mite` exists only in RoCoLe (`25` test positives, F1 `0.643`, CI `0.489–0.771`), and `cercospora` (`57` test positives, F1 `0.685`, CI `0.593–0.762`) has wide CIs.
4. **I4 macro bootstrap CI defect (RV01-2):** the original `test_metrics.json` computed `macro_f1`/`macro_ap` CIs with defective class-wise resampling (reporting point `0.8648` vs direct `0.8362`). The defect in `scripts/v2_train_i4.py` has been fixed to use joint image resampling (`macro_metric_on_sample`), and future test runs also save `test_probs.npy`; quote **per-class CIs** for the `cnatto_s42` run (no `test_probs.npy` was saved during that run, so recomputing requires a new run).
5. **Severity is BRACOL-mask-only:** BRACOL native grade (`0–4`) was evaluated from annotated 3-class symptom masks (`severity_masks.csv`). No pixel-level lesion segmenter exists yet, so live L4 reports severity as unavailable (`n/a`).
6. **Detector-split overlap:** Dropping the detector-split pin to preserve RoCoLe plant-level groups means some RoCoLe/BRACOT crops from `wsl_v2` detector val/test images appear in I2–I4 train (`207` RoCoLe, `208` BRACOT). End-to-end L1→L4 accuracy must be evaluated on fresh held-out field frames.

---

## 5. Drive Backup & Restore (`scripts/drive_store.py`)

Large raw datasets, derived sets, checkpoints, and ONNX exports are archived off-laptop to Google Drive using the stdlib-only chunked, SHA-256-verified store tool (see [DRIVE_STORE.md](DRIVE_STORE.md)):

```bash
export LEAFBOT_DRIVE_STORE="/path/to/MyDrive/leafbot_store"

# Backup a training run or derived dataset (2 GiB verified tar parts)
python scripts/drive_store.py push ~/leafbot-run/artifacts/runs/train_v2 --name train_v2_runs --kind checkpoint

# Verify stored parts before pruning any local copy
python scripts/drive_store.py list
python scripts/drive_store.py verify train_v2_runs

# Restore on another machine
python scripts/drive_store.py pull train_v2_runs --dest ./restored_train_v2
```
