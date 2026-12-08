# Phase R2 (`2026-12-05-r2-datasets`) — BLOCKED on Free RAM Guard

## Blocker
- **Rule:** `"stop if free RAM < 1 GB"`
- **Measured Available Physical RAM (Windows):** `0.689 GiB` at download start → `0.662 GiB` on re-check (out of `15.73 GiB` total; `D:` disk has `36.79 GiB` free).
- **Streaming downloader halted cleanly** before transferring any archives (`RAM_GUARD_STOP`).
- **Top RAM consumers (observed read-only):** `brave` (~1.05+ GB across processes), `claude` (~1.16 GB), `agy` (~0.71 GB), `vmmem` (~0.39 GB — includes the CPU web demo from phase `demo`), `MsMpEng` (~0.37 GB), `WINWORD` (~0.36 GB), `Zalo` (~0.31 GB).

## Completed So Far (Zero RAM Spike)
1. **Reusable streaming audit tool + tests built and verified:**
   - `leafbot/data/audit.py`, `scripts/audit_dataset.py`, `tests/unit/test_audit_dataset.py` (3/3 unit tests passing, `ruff check` clean).
2. **Existing `colab_datasets` re-audited read-only:**
   - `bracot.zip`: 300 valid, 0 corrupt, uniform `4032x3024`, EXIF `1` (300/300), 1 near-dup (`0.33%`), 2 capture dates (`20191208`: 176, `20190831`: 124), **0 per-leaf disease labels** (1-class `leaf` polygons only in both COCO & VIA).
   - `rocole.zip`: 1,560 valid, 0 corrupt, 3 resolutions (`2048x1152`: 768, `1280x720`: 479, `4128x2322`: 313), EXIF `6` (1,501) / `8` (59), 67 exact byte dups, 93 near-dups (`5.96%`).
3. **All 8 new datasets researched and verified via official APIs (total automated download = ~5.1 GB, well under 30 GB budget and 8 GB per-dataset cap):**
   - **BRACOL** (CC BY 4.0): Official `esgario/lara2018` Google Drive (`278.7 MB`, valid ZIP magic `PK\x03\x04`) + `esgario/lara2018` GitHub zip (includes multi-label `dataset-full.csv` with `miner,rust,phoma,cercospora,severity` + 3-class pixel leaf/symptom masks!) + Mendeley `yy2k5y8mxg v1` (`164.5 MB` check).
   - **`MaryPazRB/Paper_CLR_CV`** (CC BY 4.0 masks / MIT code): **74 MB** data/masks/CSVs only (skipping `01_models/03_trained_models/` weights; Roboflow links for the 606 training masks noted for manual export).
   - **Citrus leaf (`citrus_lemon`)**: Mendeley `smz8ffbthy v4` (`Lemon_Leaf_Dataset.zip`, **57.9 MB**, CC BY 4.0, 4,394 field images).
   - **DeepWeeds**: Official Google Drive `images.zip` (**491.5 MB**, valid ZIP magic `PK\x03\x04`, CC BY 4.0) + GitHub `labels/labels.csv` (Zenodo `7939060` returns HTTP 403 to scripts).
   - **JMuBEN** (`t2r6rszp5c v1`, CC BY 4.0): 3 zips = **549.1 MB**.
   - **JMuBEN2** (`tgv3zb82nd v1`, CC BY 4.0): 2 zips = **1,291.7 MB**.
   - **CoLeaf-DB** (`brfgw46wzb v2`, CC BY 4.0): 10 zips = **2,061.0 MB**.
   - **Cocoa leaf (`CocoaSwolSet`, `hvwth9dsfd v2`, CC BY 4.0):** 7.73 GB full (includes 4.24 GB `.dng` RAW + `Stems/` + `Pods/`; Mendeley unauthenticated API does not expose nested folder names) → planned as a **manual `Leaves/`-only download** for the boss so we don't pull 6 GB of non-leaf/DNG files.

## Decision Needed to Resume
Please reply with one of:
1. **Free >= 1.2 GB RAM** (e.g., close unused browser tabs/Word/Zalo or stop the WSL demo) and tell me to resume downloads with the strict `1.0 GiB` guard, **OR**
2. **Approve lowering the streaming download RAM guard** (e.g., to `0.4 GiB`, since sequential 1 MB chunked streaming uses `< 20 MB` RAM) so I can proceed immediately.
