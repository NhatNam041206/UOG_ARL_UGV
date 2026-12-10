# Leafbot Pipeline v2 — Phase R2 Dataset Research, Acquisition & Audit

> **Scope:** Empirical acquisition, integrity verification (`SHA256SUMS`), streaming image/EXIF/pHash audit, taxonomy mapping, and leakage-safe split plan for Pipeline v2 (`L2` `coffee`/`other`, `L3` leaf mask eval, `L4` multi-label disease + `0–100%` / `0–5` severity).
> **Rules:** Every count, resolution, EXIF distribution, hash, and duplicate rate below was measured directly from local raw archives on 2026-12-05 using `leafbot/data/audit.py` (`scripts/audit_dataset.py`). Raw archives under `<datasets_v2>/` and `<colab_datasets>/` (read-only) were never modified. No training or model downloads were performed.

---

## 1. Acquisition Summary & Integrity (`<datasets_v2>/`)

All automated downloads streamed sequentially (1 MB chunks, `>= 0.4 GiB` available-RAM guard, `SHA256SUMS` written per folder). Total new raw storage downloaded: **~5.08 GB** (well inside the 30 GB total budget and 8 GB per-dataset cap; `D:` retains `> 31 GB` free).

| Dataset | Card | Source & Version | Licence (Exact) | Raw Storage | Status & Hash Check |
| --- | --- | --- | --- | ---: | --- |
| **BRACOL** | `datasets/bracol.yaml` | Official `esgario/lara2018` Google Drive (`15YHebAGrx1Vhv8-naave-R5o3Uo70jsm`) + GitHub `master.zip`; Mendeley `yy2k5y8mxg` v1 checked | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (data); MIT (code) | 561.0 MB *(278.7 + 117.7 + 164.5 MB)* | **Acquired (clean GDrive + GitHub)**. Confirmed Mendeley `yy2k5y8mxg` v1 (`164.52 MB`) is damaged at source (`BadZipFile`) even via per-file API! |
| **JMuBEN** | `datasets/jmuben.yaml` | Mendeley `t2r6rszp5c` v1 (3 zips via public API) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 549.1 MB | **Acquired** — 3/3 SHA-256 & byte-size verified against Mendeley API |
| **JMuBEN2** | `datasets/jmuben2.yaml` | Mendeley `tgv3zb82nd` v1 (2 zips via public API) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 1,291.7 MB | **Acquired** — 2/2 SHA-256 & byte-size verified against Mendeley API |
| **`MaryPazRB/Paper_CLR_CV`** | `datasets/paper_clr_cv.yaml` | HuggingFace `MaryPazRB/Paper_CLR_CV` (`02_binary_images/{base_image,golden_standard}`, `03_analysis`, `README.md`; **skipped `01_models/03_trained_models/` weights**) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (masks/data); MIT (code) | 68.3 MB *(208 files)* | **Acquired** — 208/208 size-verified + `SHA256SUMS` recorded. Roboflow 606-mask training sets require login (noted for boss). |
| **CoLeaf-DB** | `datasets/coleaf.yaml` | Mendeley `brfgw46wzb` v2 (10 per-class zips via public API) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 2,061.0 MB | **Acquired** — 10/10 SHA-256 & byte-size verified against Mendeley API |
| **DeepWeeds** | `datasets/deepweeds.yaml` | Official `AlexOlsen/DeepWeeds` Google Drive `images.zip` + GitHub `labels.csv`, `LICENSE` (Zenodo `7939060` returns HTTP 403 to scripts) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (images); Apache-2.0 (code) | 492.1 MB | **Acquired** — `images.zip` (`491,516,047` B) + `labels.csv` + `SHA256SUMS` verified |
| **Citrus Lemon (`citrus_lemon`)** | `datasets/citrus_lemon.yaml` | Mendeley `smz8ffbthy` v4 (`Lemon_Leaf_Dataset.zip` via public API) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 57.9 MB | **Acquired** — SHA-256 & size verified against Mendeley API |
| **CocoaSwolSet (`cocoa_swolset`)** | `datasets/cocoa_swolset.yaml` | Mendeley `hvwth9dsfd` v2 (`https://data.mendeley.com/datasets/hvwth9dsfd/2`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 0 MB *(7.73 GB full)* | **Manual download (`Leaves/` JPGs only)** — full v2 has 4.24 GB `.dng` RAW + `Stems/`/`Pods/`; Mendeley unauthenticated API omits nested folder names |
| **RoCoLe** *(existing, read-only)* | `datasets/rocole.yaml` | `<colab_datasets>/rocole.zip` (Mendeley `c5yvn32dzg` v2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 2,245.6 MB *(existing)* | **Re-audited read-only** |
| **BRACOT** *(existing, read-only)* | `datasets/bracot.yaml` | `<colab_datasets>/bracot.zip` (Mendeley `pmkbyjpf6k` v1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | *(existing)* | **Re-audited read-only** |

---

## 2. Master Per-Dataset Audit Table

All pHash near-duplicate metrics below use 64-bit DCT pHash (`leafbot.data.dedup.compute_phash`) with exact 7-band pigeonhole clustering at Hamming distance $h \le 6$ (`leafbot.data.audit.cluster_phashes_exact`). For JMuBEN and JMuBEN2, we additionally ran **D4 dihedral (rotation + flip) canonical pHash** clustering to measure true unique leaves behind pre-augmentation.

| Dataset | Setting | Species | Valid / Corrupt | Resolution (`W×H` min / med / max or fixed) | EXIF Orient. | Label Types | Exact Byte Dups | pHash Near-Dups ($h \le 6$) | Group / Split Key Found |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| **BRACOL** *(whole leaves + seg)* | **Lab** (white paper, abaxial) | *Coffea arabica* | **1,747 / 0** *(+ 500 seg masks, 2,209–2,722 symptom crops)* | Fixed `2048×1024` | `1`: 1,747 | Multi-label 4 diseases + predominant stress `0–5` + severity `0–4` + **500** 3-class pixel masks (`bg`/`leaf`/`symptom`) | 1 | **120** (`6.87%`, 1,627 groups, max cl. 16) | Leaf `id` (`1..1747`; **500/500 seg masks are strict subset of the 1,747 leaf IDs**) + pHash group |
| **JMuBEN** | **Field ROI crops** (heavily pre-augmented) | *Coffea arabica* | **22,588 / 0** | Mostly `128×128` (`21,243`), rest up to `256` | `1`: 7,709; `3`: 3,564; `6`: 7,739; `8`: 3,576 | Single-label 3 diseases (`Cerscospora`, `Leaf rust`, `Phoma`) | **20,533** (`90.90%`) | **20,790** (`92.04%`, 1,798 plain groups; **only 678 D4-unique leaves**) | **None** in metadata — MUST cluster by **D4-invariant pHash** |
| **JMuBEN2** | **Field ROI crops** (heavily pre-augmented) | *Coffea arabica* | **35,961 / 1** *(corrupt: `Healthy/2 (691).jpg`)* | Mostly `128×128` (`34,353`), rest up to `256` | `1`: 8,040; `3`: 3,796; `6`: 8,042; `8`: 16,083 | Single-label 2 classes (`Healthy`, `Miner`) | **34,260** (`95.27%`) | **35,038** (`97.43%`, 923 plain groups; **only 326 D4-unique leaves**, max cl. 720) | **None** in metadata — MUST cluster by **D4-invariant pHash** |
| **`Paper_CLR_CV`** *(HF eval set)* | **Field** (cropped single leaves) | *Coffea arabica* | **100 / 0** | Var: W `179–1902` (med `533`), H `220–2409` (med `1044`) | `1`: 100 | **100** binary rust masks (`{0,255}`: 95, `{0}` healthy: 5) + `GS` continuous severity `%` (`0.0–43.37%`, med `6.7%`) | 0 | **2** (`2.00%`, 98 groups, max cl. 2) | Field set prefix: `set_12` (33), `set_15` (33), `set_16` (34) + photo ID (`set_X_Y`) |
| **CoLeaf-DB** | **Lab lightbox** (white muslin) | *Coffea arabica* | **1,006 / 0** | Mostly `4000×3000` (`688`), `3000×4000` (`160`), ~151 crops down to `185×438` | `1`: 934; `3`: 9; `6`: 48; `8`: 15 | Single-label 9 nutrient deficiencies + `healthy` + `more-deficiencies` (multi-deficiency prefixes `N_P`, `K_P`, etc.) | **33** *(7 cross-class, 26 within-class)* | **297** (`29.52%`, 709 groups, inflated by uniform white lightbox) | **None** in metadata — SHA-256 + pHash dedup group |
| **DeepWeeds** | **Field** (in-situ rangeland) | 8 weed spp. + background flora | **17,509 / 0** | Fixed `256×256` | `1`: 17,509 | Single-label 9 classes (`Negative` + 8 weeds) | 0 | **112** (`0.64%`, 17,397 groups, max cl. 2) | **60 capture dates** (`YYYYMMDD` filename prefix) + pHash group |
| **`citrus_lemon`** *(v4)* | **White-bg cutouts** *(border med `255.0`, std `0.4`)* | *Citrus limon* | **1,959 / 0** | Fixed `512×512` | `1`: 1,959 | Single-label 5 classes (healthy + 4 citrus stresses) | 0 | **953** (`48.65%`, 1,006 groups — single-linkage chaining over pure-white bg) | None — hold out whole dataset as OOD test |
| **`cocoa_swolset`** *(v2 metadata)* | **Field** (Côte d'Ivoire) | *Theobroma cacao* | *Not downloaded* *(API: 2,094 total files incl. Stems/Pods/DNG)* | *Pending manual `Leaves/` download* | *Pending* | Folder classes: `Leaves/{Young,Adult}/{Healthy,Diseased}` (+ Stems, Pods) | *Pending* | *Pending* | Timestamps `YYYYMMDD_HHMMSS` in filenames (capture session/date) |
| **RoCoLe** *(re-audited)* | **Field** (phone camera) | *Coffea canephora* (Robusta) | **1,560 / 0** | 3 cams/res: `2048×1152` (768), `1280×720` (479), `4128×2322` (313) | `6`: 1,501; `8`: 59 *(labels in stored frame)* | **1,560** leaf polygons (Labelbox) + 6 classes (healthy, mite, rust L1–L4) | **67** | **93** (`5.96%`, 1,467 groups, max cl. 3 — includes cross-plant duplicates!) | **1,170 unique `C{x}P{y}`** plant prefixes (pairs `E` abaxial / `H` adaxial) **UNION** pHash group |
| **BRACOT** *(re-audited)* | **Field** (canopy trees) | *Coffea arabica* | **300 / 0** | Fixed `4032×3024` | `1`: 300 | **1,662** leaf polygons (`1,318` train + `344` test; **0 disease labels** — 1-class `leaf` only in both COCO & VIA!) | 0 | **1** (`0.33%` — **cross-split leak**: `test/20190831_164920.jpg` vs `train/20190831_164921.jpg`!) | **2 capture dates**: `20191208` (176), `20190831` (124) + pHash group |

---

## 3. Critical Audit Findings & Data-Quality Traps

### 3.1 JMuBEN & JMuBEN2 Severe Pre-Duplication (98.29% Effective Duplicates)
Auditing raw SHA-256 hashes and D4 dihedral (8-symmetry rotation + flip) canonical pHashes across all **58,550** files revealed extreme pre-duplication:

| Subset / Archive | Raw Valid Files | Corrupt | Unique SHA-256 Blobs | Exact Byte-Dup % | Plain pHash Groups ($h \le 6$) | **True D4-Unique Leaves ($h \le 6$)** | Effective Unique % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jmuben / Cerscospora` | 7,681 | 0 | 322 | 95.81% | 310 | **78** | 1.02% |
| `jmuben / Leaf rust` | 8,336 | 0 | 1,042 | 87.50% | 815 | **423** | 5.07% |
| `jmuben / Phoma` | 6,571 | 0 | 691 | 89.48% | 673 | **177** | 2.69% |
| `jmuben2 / Healthy` | 18,983 | **1** (`Healthy/2 (691).jpg`) | **63** | **99.67%** | 48 | **12** | **0.06%** |
| `jmuben2 / Miner` | 16,978 | 0 | 1,639 | 90.35% | 875 | **314** | 1.85% |
| **Combined JMuBEN + JMuBEN2** | **58,549** | **1** | **3,756** | **93.59%** | **2,721** | **1,004** *(0 cross-class collisions)* | **1.71%** |

**Takeaway:** Random image-level splitting on JMuBEN/JMuBEN2 causes >95% train-to-test leakage (explaining inflated >99% published accuracies). Only **1,004 D4-deduplicated patches** should be treated as independent training/validation items, and `JMuBEN2 Healthy` (**12** unique leaves) cannot serve as a standalone healthy class. Also note most patches are `128×128` with mixed EXIF orientations (`1, 3, 6, 8`) requiring EXIF normalization.

### 3.2 BRACOL Multi-Label Co-Occurrence & "Brown Leaf Spot" Naming Proof
- **Source integrity:** Mendeley DOI `10.17632/yy2k5y8mxg.1` (`164,516,964` B) is truncated at the source (`BadZipFile`) even when fetched directly via the Mendeley per-file API. The official Google Drive archive linked from `esgario/lara2018` (`278,741,231` B) and GitHub `master.zip` (`117,719,838` B) are **100% intact** and include **1,747** whole leaves, **2,209** (GDrive) / **2,722** (GitHub+Digipathos) symptom crops, AND **500** 3-class pixel segmentation masks (`background`, `leaf`, `symptom`).
- **Authoritative label naming (`coffee-datasets/leaf/legend.txt`):**
  - `0 = healthy`, `1 = miner`, `2 = rust`, `3 = phoma` *(called "brown leaf spot" in Esgario et al. 2020 English prose)*, `4 = cercospora`, `5 = undetermined` (62 multi-stress leaves dropped from single-label `dataset.csv`, retained in `dataset-full.csv`).
  - Therefore **both BRACOL and JMuBEN cleanly separate `phoma` and `cercospora`**, eliminating the literature naming ambiguity around "brown leaf spot"!
- **Measured multi-label co-occurrence (`dataset-full.csv`, 1,747 leaves):** **372 / 1,747 leaves (21.3%)** carry **2 or 3 simultaneous diseases**:
  - Single-label / healthy: Healthy `274` *(272 `pred=0` + 2 `pred=5`)*, `rust` only `349`, `phoma` only `342`, `miner` only `322`, `cercospora` only `88`.
  - Co-occurring pairs/triples: `rust + cercospora` **194**, `miner + rust` **133**, `miner + cercospora` **27**, `phoma + cercospora` **8**, `miner + rust + cercospora` **5**, `rust + phoma` **3**, `miner + phoma` **2**.
  - **Total positive counts per binary label (BRACOL whole leaves):** `rust` **684**, `miner` **489**, `phoma` **355**, `cercospora` **322**, `healthy` (all four = 0) **274**.
- **Shared leaf IDs:** **500 / 500** (`100%`) of BRACOL's segmentation masks come directly from the 1,747 whole leaves (`1.jpg`, `1001.jpg`, …). Stage 4a and Stage 4b **must share the exact same leaf-ID split** to prevent cross-task leakage.

### 3.3 Other Dataset Audit Traps Caught
- **BRACOT has ZERO disease labels:** Both `train_annotation_coco.json` (`1,318` polygons) and `test_annotation_coco.json` (`344` polygons) have only 1 category (`leaf`), and VIA `region_attributes` is `{}` on all 1,662 polygons. BRACOT is strictly **L1/L2 (`coffee` positive) + L3 (leaf mask evaluation)** — not L4 disease. In addition, `test/20190831_164920.jpg` and `train/20190831_164921.jpg` are a 1-second burst cross-split near-duplicate pair.
- **RoCoLe duplicate & EXIF traps:** All 1,560 photos carry EXIF `6` (`1,501`) or `8` (`59`) with polygons in the stored landscape frame; OpenCV emits `Invalid SOS parameters for sequential JPEG` warnings on multiple photos (still decodable cleanly). Crucially, RoCoLe contains **67 exact byte-duplicate images** and **93 near-duplicates (5.96%)**, including exact copies assigned to *different* plant IDs (e.g., `C11P12E2.jpg` / `C12P21E2.jpg` / `C12P22E2.jpg`), so splits must group by the union of `C{x}P{y}` plant prefix AND pHash cluster.
- **CoLeaf-DB cross-class byte duplicates:** Contains **33 exact byte-for-byte duplicate images**, of which **7 are cross-class duplicates** (same leaf placed in e.g. `iron-Fe` and `manganese-Mn` or `magnesium-Mg`). Deduplicate by SHA-256 before splitting; use strictly as an abiotic `coffee` / `no_infectious_disease` negative control.
- **`citrus_lemon` (v4) vs v3 metadata:** Mendeley `smz8ffbthy` v4 actually contains **1,959** images across **5** classes (not 4,394 / 7 from v3), and border pixel statistics (median `255.0`, std `0.4`) confirm **white-background cutouts** rather than natural orchard backgrounds. Useful for isolated/Stage-3-masked look-alike OOD tests; for natural-background orchard citrus OOD, companion CC BY 4.0 Mendeley **BDLemonLeaf** (`643f5bbc2t` v6, 96.24 MB, 3,431 images at `640×480`) is noted in `datasets/citrus_lemon.yaml`.

---

## 4. Taxonomy & Severity Mapping + Species-Disease Confounding

### 4.1 Source Labels → Pipeline v2 Taxonomy

| Dataset | Source Label(s) & Exact Counts | L2 (`species`) | L4a Disease (`{healthy, rust, leaf_miner, cercospora, phoma, red_spider_mite}`) | L4b Severity (Unified `0–5` Scale) |
| --- | --- | --- | --- | --- |
| **BRACOL** *(1,747 whole leaves)* | Binary cols: all-zero (`274`), `rust` (`684`), `miner` (`489`), `phoma` (`355`), `cercospora` (`322`) *(372 multi-label)* | `coffee` | Direct 1:1 multi-label mapping (`miner` → `leaf_miner`; `rust`/`phoma`/`cercospora`/`healthy` direct; `red_spider_mite` = unknown/masked-out in loss!) | CSV `0–4` (`0`: 274, `1`: 966, `2`: 345, `3`: 106, `4`: 56) — grades `0, 1, 2` match unified `0, 1, 2` exactly; BRACOL `3` (`10–15%`) & `4` (`>15%`) need pixel masks to split `>20%`/`>50%`. **500 pixel masks** map cleanly to unified `0–5`: `0`: 100, `1`: 251, `2`: 105, `3`: 39, `4`: 5, `5`: 0 (continuous `0.0–30.74%`, med `3.01%`). |
| **RoCoLe** *(1,560 leaves)* | `healthy` (`791`), `rust_level_1` (`344`), `rust_level_2` (`166`), `rust_level_3` (`62`), `rust_level_4` (`30`), `red_spider_mite` (`167`) | `coffee` | `healthy` → `healthy` (`791`); `rust_level_1..4` → `rust` (`602`); `red_spider_mite` → `red_spider_mite` (`167`). *(Other 3 Arabica diseases not annotated — mask out or treat as negative with caution!)* | `healthy` → `0` (`791`); `L1` (`1–5%`) → `1` (`344`); `L2` (`6–20%`) → spans `2–3` (`166`, interval-censored); `L3` (`21–50%`) → `4` (`62`); `L4` (`>50%`) → `5` (`30`). *(No pixel lesion masks; leaf polygons only.)* |
| **JMuBEN + JMuBEN2** *(D4-deduped: 1,004 leaves; raw 58,549)* | `Cerscospora` (`78` D4 / 7,681 raw), `Leaf rust` (`423` / 8,336), `Phoma` (`177` / 6,571), `Healthy` (`12` / 18,983), `Miner` (`314` / 16,978) | `coffee` *(ROI crops — secondary for L2)* | `Cerscospora` → `cercospora`, `Leaf rust` → `rust`, `Phoma` → `phoma`, `Miner` → `leaf_miner`, `Healthy` → `healthy` | None |
| **`Paper_CLR_CV`** *(100 field leaves)* | `GS` pixel rust masks (`95` rust + `5` zero-lesion healthy) | `coffee` | `GS > 0` → `rust` (`95`), `GS == 0` → `healthy` (`5`) *(other diseases not annotated)* | Exact continuous `GS %` (`0.0–43.37%`, med `6.7%`) → unified `0–5`: `0`: 5, `1`: 30, `2`: 27, `3`: 24, `4`: 14, `5`: 0 |
| **CoLeaf-DB** *(1,006 lab leaves; 973 SHA-unique)* | `healthy` (`6`), `boron-B` (`101`), `calcium-Ca` (`162`), `iron-Fe` (`65`), `magnesium-Mg` (`79`), `manganese-Mn` (`83`), `nitrogen-N` (`64`), `phosphorus-P` (`246`), `potasium-K` (`96`), `more-deficiencies` (`104`) | `coffee` *(hard chlorotic positives)* | **Abiotic negative control**: all 6 infectious disease bits = `0` (`no_infectious_disease` / `abiotic_chlorosis`); do NOT map nutrient deficiency to `rust` or `cercospora`! | Infectious lesion severity = `0%` (grade `0`) — prevents chlorosis from triggering false severity alerts |
| **BRACOT** *(300 images / 1,662 leaves)* | `leaf` (`1,662` polygons) | `coffee` | None (unlabeled for disease) | None (leaf-mask eval only for L3) |
| **DeepWeeds** *(17,509 images)* | `Negative` (`9,106`), `Chinee apple` (`1,125`), `Siam weed` (`1,074`), `Lantana` (`1,064`), `Prickly acacia` (`1,062`), `Parkinsonia` (`1,031`), `Parthenium` (`1,022`), `Snake weed` (`1,016`), `Rubber vine` (`1,009`) | `other` | N/A (stops after L2) | N/A |
| **`citrus_lemon`** *(1,959 images)* | `healthy_lemon_leaf` (`618`), `swallowtail_herbivory` (`504`), `citrus_leafminer` (`412`), `citrus_leaf_curl` (`278`), `citrus_huanglongbing` (`147`) | `other` *(OOD holdout)* | N/A | N/A |
| **`cocoa_swolset`** *(manual `Leaves/`)* | `Leaves/{Young,Adult}/{Healthy,Diseased}` | `other` *(OOD holdout)* | N/A | N/A |
| **Existing `plantdoc` + `blackgram`** *(already in repo)* | 13 non-coffee crop species (`2,593` imgs / `8,921` boxes) + *Vigna mungo* (`587` imgs / `4,770` boxes) | `other` | N/A | N/A |

> **Unified `0–5` Severity Scale (from Phase R1):** `0` Healthy (`<0.1%`), `1` Very low (`0.1–5%`), `2` Low (`>5–10%`), `3` Moderate (`>10–20%`), `4` Severe (`>20–50%`), `5` Very severe (`>50%`).

### 4.2 Species-Disease Confounding Analysis (Measured Numbers)

Combining all audited coffee disease datasets (after D4 deduplication of JMuBEN/2) exposes a **severe species-disease confound** between *Coffea arabica* and *Coffea canephora* (Robusta):

| Disease Class | *Coffea arabica* (BRACOL + D4-JMuBEN/2 + Paper_CLR_CV) | *Coffea canephora* / Robusta (RoCoLe) | Confounding Risk |
| --- | ---: | ---: | --- |
| **`healthy`** | 291 *(BRACOL 274 + JMuBEN2 12 + CLR 5)* | 791 | Balanced across both species (lab vs field skew remains) |
| **`rust`** | 1,202 *(BRACOL 684 + JMuBEN 423 + CLR 95)* | 602 | **Only disease well-represented in BOTH species & settings** |
| **`leaf_miner`** | **803** *(BRACOL 489 + JMuBEN2 314)* | **0** (`0.0%`) | **100% Arabica** (60.9% lab, 39.1% small field ROI crops) |
| **`phoma`** | **532** *(BRACOL 355 + JMuBEN 177)* | **0** (`0.0%`) | **100% Arabica** (66.7% lab, 33.3% small field ROI crops) |
| **`cercospora`** | **400** *(BRACOL 322 + JMuBEN 78)* | **0** (`0.0%`) | **100% Arabica** (80.5% lab, 19.5% small field ROI crops) |
| **`red_spider_mite`** | **0** (`0.0%`) | **167** (`100.0%`) | **100% Robusta (RoCoLe only!)** — severe risk of classifier learning *Robusta leaf texture / field phone background* as a shortcut for `red_spider_mite`! |

**Mandatory Mitigations:**
1. Train L4a on **Stage-3-masked leaves** (removing background shortcuts between lab BRACOL and field RoCoLe).
2. Use **partial-label masking** in `BCEWithLogitsLoss`: on BRACOL/JMuBEN do NOT penalize `red_spider_mite` as a hard negative if unlabeled, and on RoCoLe mask out `{leaf_miner, phoma, cercospora}` unless explicitly verified absent — OR clearly report `red_spider_mite` as **Robusta-verified only (Arabica transfer `unverified`)** until local Arabica mite samples exist.
3. Evaluate `rust` and `healthy` **cross-domain** (train on Arabica BRACOL + D4-JMuBEN → test on Robusta RoCoLe & field `Paper_CLR_CV`) to measure true domain invariance.

---

## 5. Per-Stage Dataset Plan, Split Strategy & OOD Holdouts

### 5.1 Stage L2 — Species Classification (`coffee` vs `other`)
- **Train / Val (80 / 20 group-split):**
  - `coffee` positives (~**4,260** unique/deduped leaf crops): `rocole` (`1,467` pHash-unique field leaves, grouped by `C{x}P{y}` ∪ pHash) + `bracol` (`1,627` pHash-unique lab leaves, masked/augmented) + `coleaf` (`973` SHA-unique chlorotic leaves so nutrient-yellowed coffee isn't misclassified as `other`) + `bracot` train session `20191208` (`176` canopy images → ~`970` leaf crops).
  - `other` negatives (~**19,000+** subsampled/balanced per epoch): `deepweeds` (`17,397` pHash-unique field weeds, grouped by 60 `YYYYMMDD` capture dates) + `plantdoc` (`2,593` images / crop leaf crops, grouped by source/pHash) + `blackgram` (`587` field images / leaf crops).
- **Strict Cross-Domain / Unseen OOD Test Holdouts (NEVER seen in training):**
  - Unseen `coffee` field session: `bracot` session `20190831` (`124` canopy images, ~`690` leaf crops — also cleanly eliminates the `20190831_164920/21` cross-split leak!) + `paper_clr_cv` (`100` field leaves) + D4-deduped `jmuben/2` (`1,004` patches).
  - Unseen glossy elliptical `other` look-alikes: **`citrus_lemon`** (`1,959` white-bg / isolated citrus leaves, measuring `FPR@95TPR` on Stage-3-masked crops) + **`cocoa_swolset`** (`Leaves/` after manual download, field agroforestry look-alike OOD).

### 5.2 Stage L3 — Leaf Instance Segmentation (Zero-Shot Evaluation Benchmark)
- No training required for zero-shot `sam2.1_hiera_tiny` / `Light HQ-SAM` / `EfficientSAM-Ti`.
- **Evaluation Benchmarks (3,722 total leaf masks across 3 regimes):**
  1. **Overlapping field canopy:** `bracot` (`300` images, **1,662** leaf polygons — primary stress test for overlapping leaf separation and `|pred_area - gt_area| / gt_area`).
  2. **Diseased single field leaves:** `rocole` (`1,560` leaf polygons, EXIF-corrected stored frame — primary test that rust/mite lesions are NOT excluded from `leaf_area_px`).
  3. **Controlled lab ground truth:** `bracol` segmentation subset (**500** 3-class pixel masks where `leaf_area = green_leaf + red_symptom` — high-precision boundary & area sanity check).

### 5.3 Stage L4a — Multi-Label Coffee Leaf Disease Recognition
- **Train / Val (80 / 20 group-split, masked leaves + color/shadow/blur augmentation):**
  - `bracol` whole leaves (**1,627** pHash-unique / 1,747 total, grouped by pHash cluster **and synchronized with the 500-mask L4b split**) — provides all 4 Arabica fungal/pest labels + 372 multi-label co-occurrences.
  - `jmuben` + `jmuben2` (**1,004 D4-unique leaves only** — never raw 58,549! Group by D4 pHash cluster; downweight `128×128` ROI crops relative to full leaves).
  - `rocole` (**1,467** pHash-unique field Robusta leaves, grouped by `C{x}P{y}` ∪ pHash) — provides field `healthy`, `rust`, and the sole source of `red_spider_mite`.
  - `coleaf` (**973** SHA-unique abiotic chlorosis leaves, grouped by pHash) — negative control (all 6 infectious labels = `0`).
- **Cross-Domain Field Holdout Test:**
  - `paper_clr_cv` (`100` field Arabica rust/healthy leaves, grouped by `set_12/15/16` — zero overlap with BRACOL/RoCoLe/JMuBEN).
  - Held-out `rocole` plant clusters (~20% of `C{x}P{y}` groups, ~`290` field leaves) + held-out `bracol` leaf clusters (~`325` leaves, synchronized with L4b val/test).

### 5.4 Stage L4b — Severity Scoring & Lesion Segmentation
- **Track-A (Pixel Lesion Segmentation `smp.Unet`):**
  - **Train / Val (80 / 20 leaf-ID group split synchronized with L4a):** `bracol` 3-class segmentation subset (**500** images/masks: ~`400` train / `100` val; covers multi-disease lesions: rust, miner, phoma, cercospora; continuous `0.0–30.74%`).
  - **Strict Cross-Domain Field Test (ZERO training exposure):** **`paper_clr_cv`** (`100` field images + `100` gold-standard binary rust masks + `GS` continuous severity `0.0–43.37%` across 3 sets). Measures real lab-to-field lesion IoU/Dice, continuous severity MAE/RMSE/Lin's CCC, and ordinal `0–5` QWK!
  - *(Optional expansion if boss exports Roboflow)*: `CLR_SAM_dataset` / `DL506` (606 field rust pixel masks) can be added to Track-A training while keeping `paper_clr_cv`'s 100 `golden_standard` masks locked as test.
- **Track-B (Direct Ordinal / Multi-Task Severity Cross-Check & `uncertain` Gate):**
  - Train on `bracol` (`1,747` CSV severity `0–4`, synchronized leaf-ID split) + `rocole` (`1,560`, mapping `healthy→0`, `L1→1`, `L2→interval {2,3}`, `L3→4`, `L4→5`) + `coleaf` (`973` abiotic leaves as grade `0` infectious severity). Validate continuous + ordinal agreement on `paper_clr_cv` (`100` field leaves).

---

## 6. Dataset Gaps & What the Boss Must Provide

### What No Public Open-License Dataset Covers
1. **In-field multi-disease pixel lesion masks (non-rust):** `paper_clr_cv` provides field pixel masks for **rust only**; the only multi-disease pixel masks (`bracol`, 500 masks) are detached lab leaves on white paper. No CC BY public dataset provides in-field pixel lesion masks for `leaf_miner`, `phoma`, `cercospora`, or `red_spider_mite`.
2. **Overlapping field canopy frames with joint leaf + lesion ground truth:** `bracot` has overlapping canopy leaf polygons but zero disease/lesion labels; `rocole` and `paper_clr_cv` have mostly single foreground leaves.
3. **Unconfounded species × disease coverage:** Zero public CC BY images of Arabica `red_spider_mite` and zero public images of Robusta `leaf_miner`/`phoma`/`cercospora`.
4. **Severity Grade `5` (`>50%`) pixel masks:** Both `bracol` (max `30.74%`) and `paper_clr_cv` (max `43.37%`) have **0** pixel-masked examples above 50% severity (only RoCoLe has 30 image-level `L4 >50%` rust labels without pixel masks).
5. **Natural-background glossy look-alike citrus & cocoa leaves:** `citrus_lemon` v4 turned out to be white-background cutouts, and `cocoa_swolset` requires manual browser folder selection.

### Action Items for the Boss
1. **Collect & annotate 50–100 local field coffee canopy frames** from the target UGV/laptop camera (real lighting, shadows, specular glare, overlapping leaves):
   - Annotate **leaf instance polygons** (L3 eval) + **multi-label disease tags** (L4a) + **pixel lesion masks / severity %** (L4b) on ~150–300 visible leaves across healthy, rust, miner, cercospora/phoma, and glare/chlorotic cases. Include plant/tree ID and capture session in `manifest.csv` (`leafbot/data/manifest.py`).
2. **Manual browser download — `CocoaSwolSet` (`Leaves/` JPGs only):**
   - Open `https://data.mendeley.com/datasets/hvwth9dsfd/2` → navigate into `Leaves/` (`Young` + `Adult`) → download JPG/JPEG files only (skip `Stems/`, `Pods/`, and 4.24 GB `.dng` RAWs) → save to `<datasets_v2>/cocoa_swolset/`.
3. *(Optional, recommended if field L2/L4b gaps show up in Phase R3 benchmarks)*:
   - Export **`CLR_SAM_dataset` / `DL506`** (606 field rust pixel masks, CC BY 4.0) from Roboflow Universe (`https://universe.roboflow.com/clr-zky50/clr_sam`, `https://universe.roboflow.com/clr-zky50/dl506`) for extra field rust segmentation training data.
   - Fetch **`BDLemonLeaf`** (Mendeley `643f5bbc2t` v6, `Root.zip`, 96.24 MB, CC BY 4.0, 3,431 natural-background orchard lemon images at `640×480`) to complement white-background `citrus_lemon` for natural-field L2 OOD testing.
