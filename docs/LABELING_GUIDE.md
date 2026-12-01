# Leafbot Leaf Detection Labeling Guide

> Audience: Human annotators and QA reviewers.
> Scope: Task T1 (`leaf` bounding boxes, optional instance polygons, per-image metadata tags).
> Target inter-annotator agreement: **box-level F1 >= 0.85 at IoU 0.50** on a 20% double-labeled subset.

---

## 1. Core Annotation Rules

1. **Single class: `leaf`.**
   - Every visible plant leaf meeting the size and visibility thresholds below is labeled with the single class `leaf`.
   - Do not split into species or disease subclasses during T1 detection labeling (species/side/condition metadata is tracked separately).
2. **Box the visible leaf blade only — exclude the petiole (stem).**
   - Draw the tightest axis-aligned rectangle enclosing the visible leaf blade.
   - Do **not** include the petiole, main stem, flowers, soil shadows, or wide empty margins.
3. **Minimum visibility and size rule:**
   - Label as **`leaf`** if **at least ~30% of the blade is visible** AND its **short side (`min(width, height)`) is > 16 px** (at 640 x 480 resolution).
   - If a leaf is **<= 16 px on its short side** OR **less than ~30% visible** (heavily occluded/far background), mark it as **`ignore`** (`ignore=1`). Ignored regions are excluded from both false-positive and false-negative counts during evaluation.
4. **Border truncation rule:**
   - Leaves cut off by any edge of the image frame are still labeled as `leaf` (provided the visible portion meets the size/visibility rule) AND flagged **`truncated = true`**.
   - Never hallucinate box coordinates outside the frame boundary; keep boxes strictly inside `[0, W] x [0, H]`.
5. **Overlapping and clustered leaves:**
   - Label each distinct visible leaf with its **own** tight bounding box.
   - Never draw one giant box around an entire plant or a cluster of overlapping leaves.
   - If a dense distant cluster cannot be separated into individual blades, cover the unresolved background cluster with an `ignore` region rather than a single `leaf` box.
6. **Leaf-free negative images:**
   - Frames containing only soil, furrows, mulch, gravel, weeds (if non-target), shade, or robot hardware must have **zero** `leaf` boxes and be marked `is_negative = true` in `manifest.csv`.

---

## 2. Visual Examples: GOOD vs BAD

To keep the git repository free of binary image files, generate synthetic side-by-side GOOD vs BAD visual reference PNGs locally at any time with:

```bash
leafbot data render-guide-examples --out runs/guide_examples
```

This creates three side-by-side panels (`example_01_blade_vs_petiole.png`, `example_02_overlapping_leaves.png`, `example_03_truncated_and_ignore.png`).

### Example 1: Tight Leaf Blade (Exclude Petiole)

```text
GOOD: Tight around blade only            BAD: Loose box including petiole/stem
+-----------------------------------+    +-----------------------------------+
|            +---------------+      |    |    +-------------------------+    |
|            |  /---------\  |      |    |    |        /---------\      |    |
|    ========| /   BLADE   \ |      |    |    | ====== /  BLADE   \     |    |
|   (petiole)| \___________/ |      |    |    |        \__________/     |    |
|            +---------------+      |    |    +-------------------------+    |
+-----------------------------------+    +-----------------------------------+
```

### Example 2: Overlapping Leaves (Individual Boxes)

```text
GOOD: Two separate tight boxes           BAD: One merged box over cluster
+-----------------------------------+    +-----------------------------------+
|     +-------------+               |    |     +-----------------------+     |
|     |   Leaf 1    |               |    |     |   Leaf 1              |     |
|     |       +-----+-------+       |    |     |         + Leaf 2      |     |
|     +-------+-----+       |       |    |     |         (MERGED!)     |     |
|             |   Leaf 2    |       |    |     +-----------------------+     |
|             +-------------+       |    |                                   |
+-----------------------------------+    +-----------------------------------+
```

### Example 3: Border Truncation (`truncated=true`) and Tiny/Hidden Leaves (`ignore=1`)

```text
GOOD: Flagged border cut & tiny ignore   BAD: Unflagged border cut & tiny leaf
+-----------------------------------+    +-----------------------------------+
|+-----------+  [TRUNC]             |    |+-----------+ (missing truncated)  |
||  Leaf cut |                      |    ||  Leaf cut |                      |
||  by edge  |        +--+ [IGNORE] |    ||  by edge  |        +--+ (labeled |
|+-----------+        |..| (<=16px) |    |+-----------+        |..|  as leaf)|
+-----------------------------------+    +-----------------------------------+
```

---

## 3. Per-Image Manifest Tags (`manifest.csv`)

Every labeled image must have a matching row in `manifest.csv` with all required fields filled in:

| Field | Allowed values / format | Guidance |
|---|---|---|
| `image` | Relative POSIX path (`s01/s01_000001.jpg`) | Must match `file_name` in the COCO export |
| `plant_id` | `plant_001`, `plant_002`, ... | **Critical for leakage-free splits.** Assign the same `plant_id` to every frame showing the same physical plant, even across viewpoints |
| `session_id` | `s01`, `s02`, ... | One ID per field capture session (date / time-of-day outing) |
| `lighting` | `sun`, `shade`, `overcast`, `mixed`, `unknown` | Dominant lighting on the canopy in this frame |
| `occlusion` | `low`, `medium`, `high`, `none`, `unknown` | `low`: mostly isolated leaves; `medium`: partial overlap; `high`: dense canopy/heavy occlusion |
| `background` | `soil`, `mulch`, `weeds`, `gravel`, `concrete`, `mixed`, `unknown` | Dominant non-crop background behind leaves |
| `labeler` | Short annotator ID (e.g. `alice`, `bob`) | Primary annotator for this frame |
| `label_version` | `v1`, `v2`, ... | Increment when relabeling after a guide revision |
| `dedup_group` | `grp_0000`, ... | Auto-populated from `dedup_groups.csv` (do not delete) |
| `is_negative` | `true` or `false` | `true` only for verified leaf-free negative frames |

---

## 4. Model-Assisted Labeling Workflow (CVAT / Label Studio)

1. Import the prepared images (`kept/`) and pre-labels (`prelabels/coco_prelabels.json` for CVAT COCO 1.0, or `prelabels/label_studio_tasks.json` for Label Studio).
2. **Verify every pre-labeled box:**
   - Tighten loose boxes and trim petioles.
   - Delete false positives on soil, stones, shadows, or weeds.
   - Add missed leaves (especially small or shaded leaves > 16 px).
   - Set `truncated=true` on border-cut leaves and `ignore=1` on leaves <= 16 px or < 30% visible.
3. Export annotations back to **COCO 1.0 JSON** and place the export under `$ARTIFACT_ROOT` (never inside the git repo).

---

## 5. Quality Assurance: 20% Double-Labeling Protocol

1. Select a random **20% subset** of each capture batch (stratified across sessions and lighting conditions).
2. Have a **second annotator** label that 20% subset independently (blind to the first annotator's boxes).
3. Compute box-level agreement at IoU 0.50:

```bash
leafbot data agreement \
  --coco-a <annotator_a.json> \
  --coco-b <annotator_b.json> \
  --iou 0.5
```

4. **Acceptance gate:**
   - If `f1 >= 0.85`: accept the batch and reconcile only obvious typos.
   - If `f1 < 0.85`: review the top disagreements together, clarify the ambiguous edge case in this guide (bump `label_version`), and relabel the disputed frames before freezing any splits.
