# Leafbot Vision — Pipeline v2 Architecture (Levels L1–L4)

Pipeline v2 extends the single unified `Pipeline` (`leafbot/core/pipeline.py`) from leaf detection (**L1**) through species verification (**L2**), box-prompted leaf segmentation (**L3**), and multi-label coffee disease classification (**L4**), while keeping `level: L1` **byte-identical** to v1 (`schema: 1`, zero heavy plugins constructed, zero extra `timings_ms` keys).

See also: [TRAINING_V2.md](TRAINING_V2.md), [MODEL_CARDS.md](MODEL_CARDS.md), [WEB_LAB.md](WEB_LAB.md), and [RUNNING.md](RUNNING.md).

---

## 1. Depth Levels & Strict Stage Guards

`PipelineConfig.level` accepts `L1 | L2 | L3 | L4` (default `L1`). Both **forward prerequisites** and **orphan-stage guards** are enforced at config validation time (`leafbot/core/config.py`):

| Level | Active Stages | Required Non-`none` Stages | Forbidden (Orphan) Stages | Output JSONL Schema |
| --- | --- | --- | --- | :---: |
| **`L1`** | Detect + Postprocess + Track + Confidence (+ optional Guard) | Detector | `classifier`, `segmenter`, `health` | `schema: 1` (v1 byte-identical) |
| **`L2`** | L1 + Species Classifier | `classifier` | `segmenter`, `health` | `schema: 2` |
| **`L3`** | L2 + Box-Prompted Leaf Segmenter (coffee leaves only) | `classifier`, `segmenter` | `health` | `schema: 2` |
| **`L4`** | L3 + Multi-Label Disease / Health Assessor (accepted coffee masks only) | `classifier`, `segmenter`, `health` | *(none)* | `schema: 2` |

Configuring an orphan stage (for example setting `segmenter.type: onnx_unet_box` while `level: L1`) raises a Pydantic `ValueError` (HTTP `422` in Web Lab).

---

## 2. Registries & Built-in Plugins (`leafbot/core/registry.py`)

### Stage 2 — `CLASSIFIERS` (`leafbot/classifiers/`)

| Plugin | Purpose | Notes |
| --- | --- | --- |
| `none` | Disabled (default for `L1`) | No-op. |
| `dummy_classifier` | Deterministic test stub | Fixed `species` and `species_conf`. |
| `passthrough_coffee` | **DEMO** passthrough | Labels every leaf `coffee` with `species_conf: null` and `demo: true` (stamps `[DEMO]` on overlay/JSONL). Used before/without I2 weights. |
| `onnx_species` | Trained I2 MobileNetV4-Conv-S (`224 px` RGB) | Single logit -> sigmoid `p_coffee`. OOD-ish band `[uncertain_low, threshold)` (default `[0.5, 0.818)`): `coffee` (`accepted`), `uncertain` (`SPECIES_UNCERTAIN`), `other` (`NON_COFFEE`). Removes `[DEMO]` tag. |

### Stage 3 — `SEGMENTERS` (`leafbot/segmenters/`)

All segmenters implement `segment(frame_bgr, boxes_xyxy) -> list[MaskResult]` with one image encode per keyframe and full-frame `HxW` boolean masks:

| Plugin | Purpose | Notes |
| --- | --- | --- |
| `none` | Disabled (default for `L1`–`L2`) | No-op. |
| `dummy_segmenter` | Deterministic test stub | Box-fill mask. |
| `classical_grabcut` | Training-free OpenCV GrabCut + ExG/HSV green prior | Zero downloads; fast CPU fallback (`iters=3`, `max_box_side=160`). |
| `sam_box` | Ultralytics `SAM` (`mobile_sam.pt` / `sam2.1_t.pt`) on CPU | Explicit local `weights:` path only (never auto-downloads; raises `FileNotFoundError` if missing). |
| `onnx_unet_box` | Trained I3 U-Net (`resnet18`, 4 ch: RGB + box prompt, `256 px`) | Per-box padded crop (`pad_frac: 0.15`, matching I3 field crops; `null` for full-image parity), `mask_quality = mean(prob)` inside mask. |

Masks below `min_leaf_area_px` or `min_mask_quality` are marked `rejected` with `SMALL_MASK_AREA` or `LOW_MASK_QUALITY`.

### Stage 4 — `HEALTH` (`leafbot/health/`)

| Plugin | Purpose | Notes |
| --- | --- | --- |
| `none` | Disabled (default for `L1`–`L3`) | No-op. |
| `dummy_health` | Deterministic stub | Returns `healthy`, grade `0`. |
| `onnx_disease` | Trained I4 ConvNeXt-Atto (`256 px` RGB, 6-class multi-label sigmoid) | Classes: `healthy`, `rust`, `leaf_miner`, `cercospora`, `phoma`, `red_spider_mite` with val max-F1 thresholds. Severity uses native **BRACOL grade `0–4`** (`cut_points_pct = [0.38, 4.57, 9.98, 14.14]`). On binary L3 leaf masks (no trained lesion segmenter yet), severity is honestly reported as unavailable (`severity_pct: null`, `severity_grade: null`, `reason: SEVERITY_UNAVAILABLE_NO_LESION_MASK`). |

---

## 3. Heavy-Stage Schedule & Per-Track Cache

Heavy L2–L4 stages run synchronously through a per-track cache (`HeavyScheduleConfig` in `leafbot/core/config.py`):

- `on_new_track: true`: run L2–L4 immediately when a new tracker ID appears.
- `every_n_frames: 15`: re-run heavy stages on an existing track every `N` frames; intermediate frames reuse cached `species`, `mask_result`, and `health` with `cache_age_frames` incremented.
- `max_leaves_per_frame: 5`: cap leaves sent to heavy stages per keyframe (highest detector confidence first).
- `cache_ttl_frames: 45`: evict stale track IDs after `45` frames without updates.
- **Stage gating:** L3 runs only on leaves classified `species == "coffee"`; L4 runs only on leaves with `species == "coffee"` and `mask_result.status == "accepted"`. Leaves classified `other` or `uncertain` skip L3 and L4.

---

## 4. JSONL Output Contract (`schema: 1` vs `schema: 2`)

Serialized by `leafbot/sinks/jsonl.py` (`frame_result_to_record`):

- **`level == "L1"` (`schema: 1`, unchanged):** top-level keys `schema`, `frame_id`, `ts`, `session`, `status`, `leaves` (`id`, `box`, `conf`, `status`, optional `reason`), `latency_ms`, `backend`, optional `reason`.
- **`level >= "L2"` (`schema: 2`):** keeps every `schema: 1` key and adds:
  - **Frame-level:** `level`, `timings_ms` (per-stage ms including `classifier`, `segmenter`, `health` when invoked), `classifier`, `segmenter`, `health`.
  - **Per-leaf (when populated):**
    - L2: `species` (`coffee|other|uncertain`), `species_conf`, `species_status`, `ood_score`, optional `species_demo: true` (only for `passthrough_coffee`).
    - L3: `leaf_area_px`, `mask_quality`, `mask_status`, optional `mask_reason`, `mask_rle` (COCO uncompressed RLE via `leafbot/core/rle.py`).
    - L4: `disease` (list of active labels), `disease_scores` (dict of all 6 sigmoid probabilities), `disease_conf`, `severity_pct` (`float | null`), `severity_grade` (`int 0..4 | null`), `severity_scale` (`"bracol_native_0_4"`), optional `severity_reason`, `health_status`, optional `health_reason`.
    - Cache: `cache_age_frames` (`0` on keyframes, `>= 1` on cached reuse).

---

## 5. Shipped Pipeline Configs (`configs/pipeline/`)

All v2 configs below use YOLO26n 512 OpenVINO INT8 (`models/yolo26n_512_ov_int8/`) and the default heavy schedule (`every_n_frames: 15`, `on_new_track: true`, `max_leaves_per_frame: 5`, `cache_ttl_frames: 45`):

| Config | Level | Classifier | Segmenter | Health |
| --- | :---: | --- | --- | --- |
| `webcam_openvino_l2.yaml` | `L2` | `onnx_species` (`i2/model.onnx`) | `none` | `none` |
| `webcam_openvino_l3.yaml` | `L3` | `onnx_species` (`i2/model.onnx`) | `onnx_unet_box` (`i3/model.onnx`) | `none` |
| `webcam_openvino_l3_demo.yaml` | `L3` | `passthrough_coffee` (**DEMO**) | `classical_grabcut` | `none` |
| `webcam_openvino_l3_mobilesam.yaml` | `L3` | `passthrough_coffee` (**DEMO**) | `sam_box` (`mobile_sam.pt`) | `none` |
| `webcam_openvino_l4.yaml` | `L4` | `onnx_species` (`i2/model.onnx`) | `onnx_unet_box` (`i3/model.onnx`) | `onnx_disease` (`i4/model.onnx`) |

---

## 6. External Weights Resolution (Outside `models/`)

`models/**` is tracked by git; do **not** copy v2 ONNX or SAM weights into `models/`.

- **I2/I3/I4 ONNX weights (`LEAFBOT_V2_MODELS_DIR`):**
  ```bash
  python scripts/install_v2_models.py --src <unzipped>/v2_models
  # Copies to ../weights_ext/v2_models by default (SHA-256 verified)
  # Or specify another folder and set LEAFBOT_V2_MODELS_DIR=<folder>
  ```
  `leafbot/runtime/v2_models.py:resolve_v2_weights_path()` searches `$LEAFBOT_V2_MODELS_DIR/<rel>` -> `<cwd>/<rel>` -> `<repo>/<rel>` -> `<repo.parent>/weights_ext/v2_models/<rel>`. Absolute paths are checked strictly as given.
- **SAM weights (`LEAFBOT_SAM_WEIGHTS`):**
  Place `mobile_sam.pt` or `sam2.1_t.pt` under `../weights_ext/sam/` or set `LEAFBOT_SAM_WEIGHTS=/path/to/mobile_sam.pt`. `sam_box` never auto-downloads weights.

---

## 7. Measured CPU Latency & Throughput

All figures below were measured on the dev laptop CPU (WSL2 Ubuntu 22.04, OpenVINO INT8 YOLO26n 512, 13 real webcam snapshots, `every_n_frames=15`, `on_new_track=True`).

### Trained L2–L4 ONNX Pipeline (`docs/superpowers/handoffs/2026-12-10-l2-l4-models/bench_l2_l4.json`)

| Stage / Level | Mean (ms) | Median (ms) | p95 (ms) | Effective FPS | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| L1 Detector (`openvino` YOLO26n 512 INT8) | 15.35 | 13.15 | 26.37 | — | `bench_l2_l4.json` |
| L2 Classifier (`onnx_species` MobileNetV4-Conv-S) | 3.52 | 3.49 | 4.54 | — | `bench_l2_l4.json` |
| L3 Segmenter (`onnx_unet_box` U-Net R18) | 66.69 | 67.50 | 87.63 | — | `bench_l2_l4.json` |
| L4 Health (`onnx_disease` ConvNeXt-Atto) | 19.41 | 18.20 | 28.52 | — | `bench_l2_l4.json` |
| **L2 scheduled (`every_n_frames=15`, 60f)** | 16.25 | 15.37 | 23.67 | **61.54 FPS** | `bench_l2_l4.json` |
| **L3 scheduled (`every_n_frames=15`, 60f)** | 19.56 | 15.01 | 58.96 | **51.12 FPS** | `bench_l2_l4.json` |
| **L4 scheduled (`every_n_frames=15`, 60f)** | 21.55 | 14.83 | 70.79 | **46.40 FPS** | `bench_l2_l4.json` |
| **L4 every-frame (`every_n_frames=1`, 13 snaps × 3)** | 35.85 | 22.72 | 113.83 | **27.89 FPS** (~9.2 FPS when all 4 stages fire) | `bench_l2_l4.json` |

### L3 Segmenter Comparison (`docs/superpowers/handoffs/2026-12-10-l3-sam/bench_*.json`)

| Segmenter (CPU) | Per-Keyframe Encode (ms) | Per-Box Decode (ms) | L3 Every-Frame FPS | L3 Scheduled FPS (`every_n_frames=15`) | Scheduled p95 Frame (ms) | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `classical_grabcut` | 0.00 | 15.26 | 34.05 FPS | **57.50 FPS** | 34.90 ms | `bench_grabcut.json` |
| `onnx_unet_box` (U-Net R18) | *(single pass)* | 66.69 | — | **51.12 FPS** | 58.96 ms | `bench_l2_l4.json` |
| `sam_box` (`mobile_sam.pt`) | 1105.83 | 51.26 | 1.05 FPS | **11.51 FPS** (`< 15 FPS`) | 1083.37 ms | `bench_mobilesam.json` |
| `sam_box` (`sam2.1_t.pt`) | 1806.34 | 61.55 | 0.63 FPS | **7.31 FPS** (`< 15 FPS`) | 1746.37 ms | `bench_sam21t.json` |

On CPU, **`onnx_unet_box`** (trained U-Net) is the primary L3 segmenter (`51.12 FPS` scheduled, `0.9554` test mIoU vs GrabCut `0.6275` on `i3_leafmask`), and **`classical_grabcut`** is the training-free demo fallback. Both SAM variants fall below `15 FPS` on CPU with `> 1 s` keyframe stalls.
