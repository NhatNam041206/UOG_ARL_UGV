# Fix Round 1 Report — `2026-12-05-d-design`

- **Worktree:** `<workspace>\leafbot-vision-d` (branch `phase/d-design`, base `6ea9fc8`)
- **Edited files:** `docs/design/pipeline_v2_design.md`, `docs/design/acceptance_criteria.md` (docs only; no code changes, no commits)
- **Addressed findings:** `RV01-001`, `RV01-002`, `RV01-003` from `review-01.md`

---

## Fixes Applied

### RV01-001 (MAJOR) — L2 Background-Shortcut Mitigation & Invariance Acceptance Row
- **`docs/design/pipeline_v2_design.md` (Section 5 & Section 6.2):**
  - Updated Stage 2 gating (Section 5) and added an explicit **L2 Background-Shortcut Guard** note specifying background-neutralized leaf crops (`RGB(114,114,114)` fill when a mask/cutout is available, matched to background-randomized training) so plain/white backgrounds cannot act as a class cue for `coffee` or confound white-background `citrus_lemon` OOD evaluation.
  - Updated the L2 training row (Section 6.2) to:
    1. Strip/randomize backgrounds using ground-truth leaf polygons/masks (`rocole`, `bracot`, `bracol` seg) pasted onto random field backgrounds (`deepweeds` negative/soil/canopy patches) or fixed neutral fill `RGB(114,114,114)`, strip white paper/lightbox on unmasked `bracol`/`coleaf` via HSV/Lab foreground extraction + random field/neutral fill, and apply random plain-border / fixed-color fill (`p=0.25`) on `other` crops (`plantdoc`, `blackgram`, `deepweeds`) so plain backgrounds appear on both classes.
    2. Enforce source-stratified positive sampling so **field coffee (`rocole` + `bracot`) is `>= 50%` of positive coffee samples per epoch** (preventing the 2,600 plain-background lab images from dominating).
    3. Report L2 metrics **overall AND per source** (`rocole`, `bracot`, `bracol`, `coleaf`, `deepweeds`, `plantdoc`, `blackgram`) plus a background-swapped val invariance check.
- **`docs/design/acceptance_criteria.md` (Section 3):**
  - Added **`AC-L2-07`** (`In-Domain (Background Invariance & Per-Source)` release gate): requires `|Recall_swapped - Recall_orig| <= 0.05`, `|FPR_swapped - FPR_orig| <= 0.05` on a background-swapped copy of L2 val, AND **per-source recall `>= 0.85`** across every L2 val source (`leafbot eval classify --config configs/pipeline/v2_l2_coffee.yaml --split val --bg-swap-check --per-source`).
  - Clarified in `AC-L2-05` that `citrus_lemon` OOD evaluation uses background neutralization/swapping consistent with L2 preprocessing.

### RV01-002 (MINOR) — Fixed Threshold Status & Release-Gate Rule
- **`docs/design/acceptance_criteria.md`:**
  - Replaced all `PROPOSED` markers (`PROPOSED_IN_ACCEPT: 0`) with **`FIXED 2026-12-05 (Claude, delegated)`** (`49` occurrences across header, column headers, and every row), keeping all previously written numeric values unchanged except `RV01-003` and new `AC-L2-07`.
  - Added the explicit **Release-Gate Rule** at the top of the document:
    - **Release gates (blocking):** In-Domain, Resource/Speed/Latency/VRAM, Regression, Leakage, Unit/Gate, and Web rows.
    - **Cross-Domain / OOD rows (non-blocking):** Measured and reported pass/fail; a miss does not block release, but must be reported verbatim with the exact measured number.
    - **`AC-NM-*` rows:** Wait for boss field data / manual downloads.

### RV01-003 (MINOR) — `AC-L1-02` Same-Weights FP32 vs INT8 Condition
- **`docs/design/acceptance_criteria.md` (`AC-L1-02`):**
  - Added the second condition alongside `mAP@0.5 >= 0.7958` (drop `<= 0.02` vs `YOLO11n` 640 px `0.8158`):
    - **`AND mAP@0.5(INT8) >= mAP@0.5(FP32, same weights & same imgsz) - 0.015`** (matching NNCF `max_drop <= 0.015` in `pipeline_v2_design.md` Section 6.2 so INT8 cannot mask quantization loss behind a stronger architecture).

---

## Verification Output

```text
PROPOSED_IN_ACCEPT: 0
FIXED_COUNT_IN_ACCEPT: 49
HAS_RELEASE_GATE_RULE: True
HAS_AC_L2_07: True
HAS_AC_L1_02_0015: True
HAS_L2_BG_MITIGATION: True
VERTEX_COUNT: 0
```

### Worktree Status (`git status -s`)
```text
?? docs/design/
?? docs/superpowers/handoffs/2026-12-05-d-design/
```
Docs only; zero code changes, no commits/pushes/tags/merges.
