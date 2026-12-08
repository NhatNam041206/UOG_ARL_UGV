# General pipeline v2 (APPROVED by the boss 2026-12-05)

Target crop: coffee. Hardware: the current laptop (RTX 3050 Ti 4 GB, 16 GB RAM, CPU inference for detection).

## Input
- One RGB frame (camera, video, image, folder or replay), any resolution.
- A run config: the depth level (L1 to L4), the preprocessing preset, and per-stage model choices.

## Stages (each a switchable module; layer dependence)
| Level | Stage | Needs | Per-leaf output |
|---|---|---|---|
| - | 0 Preprocess (optional) | - | preset `none` / `light` / `full` / `auto` (per case), or a custom list |
| L1 | 1 Detect | - | `bbox`, `det_conf`, `track_id` (label `leaf`) |
| L2 | 2 Classify | 1 | `species` in {`coffee`, `other`}, `species_conf` |
| L3 | 3 Segment | 1 (+2: only coffee leaves) | `mask` (polygon/RLE), `leaf_area_px`, `mask_quality` |
| L4 | 4 Health | 1, 2, 3 | `disease` (e.g. healthy, rust, cercospora, leaf miner, phoma; final list from data research), `disease_conf`, `severity` (lesion area / leaf area, 0-100 %, plus a 0-5 class), `status` accepted / uncertain |

- Choosing level Lk runs stages 1..k only (L1 = detection only). Enabling a stage without its dependencies is a config error.
- `other` leaves stop after stage 2. Low confidence at any stage marks the leaf `uncertain` instead of guessing.
- Heavy stages (2 to 4) run per new track or every N frames so the live view keeps the detection rate.

## Output
- Per frame: JSON (schema v2, a superset of v1) with `leaves[]` filled up to the chosen level, per-stage timings, live FPS. Overlay image/video (boxes, species, masks, disease and severity). Web UI shows all levels.

## Targets (detail fixed in the acceptance-criteria phase)
- Stage 1: about 25 FPS on this laptop's CPU at 640x480, with little accuracy loss versus the current YOLO11n (val mAP@0.5 0.816); quantisation / pruning / smaller input allowed.
- Stages 2 to 4: adopt pretrained models where they exist; train only what is missing; augmentation where data is thin.
- Training on this laptop through a resource-aware queue (memory, VRAM and temperature guards).
