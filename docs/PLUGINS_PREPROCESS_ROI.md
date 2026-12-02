# Preprocessing, ROI, and Flip/TTA Plugins

This guide documents the P5 perception plugins: preprocessing (`P0`–`P7`), regions of interest (`R0`–`R4`), training flip augmentations (`F0`–`F3`), and test-time augmentation (`T0`/`T1`). Every plugin is registered by name in `leafbot/core/registry.py`, validated by a strict Pydantic `StrictConfig` (`extra="forbid"`), and selected solely via YAML config (zero `if/else` on method names in `Pipeline`).

---

## 1. Preprocessing Plugins (`PREPROCESSORS`)

Every preprocessing plugin implements both:
- `transform_image(image_bgr: np.ndarray) -> np.ndarray` (pure `HxWx3` BGR `uint8` transform)
- `process(frame: Frame) -> Frame` (attaches input `frame.meta["quality"]` stats and returns a new `Frame` without mutating the caller's image)

### 1.1 Registered Plugins and Strict Config Keys

| ID | `preprocess.method` | Module | Config keys (defaults) |
|---|---|---|---|
| P0 | `none` | `leafbot/preprocess/basic.py` | `clahe=false`, `white_balance=false` |
| P1 | `clahe_lab` | `leafbot/preprocess/clahe.py` | `clip_limit=2.0`, `tile_grid_size=[8, 8]` |
| P2 | `grayworld` | `leafbot/preprocess/whitebalance.py` | `max_gain=4.0`, `eps=1e-6` |
| P3 | `auto_gamma` | `leafbot/preprocess/gamma.py` | `target_brightness=128.0`, `min_gamma=0.4`, `max_gamma=2.5` |
| P4 | `msrcr` | `leafbot/preprocess/retinex.py` | `sigmas=[15.0, 80.0, 250.0]`, `alpha=125.0`, `beta=46.0`, `low_clip=1.0`, `high_clip=99.0`, `fast_surround=true` |
| P5 | `bilateral` | `leafbot/preprocess/denoise.py` | `mode="bilateral"\|"nlmeans"`, `d=7`, `sigma_color=50.0`, `sigma_space=50.0`, `h=7.0`, `h_color=7.0`, `template_window_size=7`, `search_window_size=21` |
| P6 | `exg_mask` | `leafbot/preprocess/exg_mask.py` | `darken_factor=0.25`, `exg_min_threshold=20`, `morph_kernel=5`, `dilate_iterations=1` |
| P7 | `compose` | `leafbot/preprocess/compose.py` | `steps=[{method: ...}, ...]` (each step validated against its own strict config model) |

### 1.2 Measured CPU Latency (640 x 480 BGR `uint8`, Laptop CPU)

The latency budget from design plan section 7 is **<= 10 ms** for capture + preprocess and **<= 100 ms** end-to-end (10 FPS).

| Plugin | Iters | `transform_image` p50 (ms) | `transform_image` p95 (ms) | `process` p50 (ms)* | `process` p95 (ms)* | `xform` p95 <= 10 ms? |
|---|---:|---:|---:|---:|---:|---|
| `none` (P0) | 30 | 0.050 | 0.137 | 11.842 | 17.987 | Yes |
| `auto_gamma` (P3) | 30 | 0.879 | 1.100 | 14.584 | 17.679 | Yes |
| `grayworld` (P2) | 30 | 1.969 | 2.559 | 12.046 | 17.738 | Yes |
| `clahe_lab` (P1) | 30 | 4.267 | 5.333 | 12.542 | 20.986 | Yes |
| `compose` (P7: `grayworld` + `clahe_lab`) | 30 | 8.532 | 11.554 | 20.987 | 43.020 | Borderline (p50 <= 10 ms, p95 11.6 ms) |
| `exg_mask` (P6) | 30 | 8.983 | 10.075 | 21.026 | 40.436 | Borderline (p50 <= 10 ms, p95 10.1 ms) |
| `bilateral` (P5, `mode=bilateral`) | 15 | 35.960 | 42.911 | 47.340 | 84.532 | **No** (exceeds 10 ms preprocess budget) |
| `msrcr` (P4, `fast_surround=true`) | 10 | 164.633 | 255.809 | 189.242 | 253.679 | **No** (exceeds 100 ms 10 FPS total budget) |
| `msrcr` (P4, `fast_surround=false`) | 3 | 1029.239 | 1103.305 | 1067.250 | 1099.066 | **No** (far exceeds budget) |
| `bilateral` (P5, `mode=nlmeans`) | 3 | 1906.623 | 1932.648 | 1970.704 | 2061.831 | **No** (far exceeds budget) |

- **Command:** `python scripts/bench_preprocess.py --seed 42`
- **Date (UTC):** `2026-12-01`
- **Environment note:** Figures are from a shared laptop CPU (`Intel64 Family 6 Model 141 Stepping 1`, Windows 10, Python 3.11) with no other tuning (`*process()` includes `compute_quality_stats(frame)`).

**Budget conclusion for MSRCR (P4):** Even with downsampled multi-scale Gaussian surrounds (`fast_surround=true`), MSRCR takes **164.6 ms p50** (255.8 ms p95) on CPU alone, which already exceeds the entire **100 ms (10 FPS)** end-to-end budget before running any detector or T2 classifier. Per design plan 3.4, MSRCR should be tested in S3 offline if desired and **dropped for real-time edge deployment** unless moved to GPU or replaced by `clahe_lab` / `auto_gamma` / `grayworld`.

### 1.3 Training and Inference Preprocessing Parity

To prevent train/test domain shift, training and inference must execute the **exact same** registered preprocessor code. Use `leafbot/preprocess/dataset_transform.py`:

```python
from leafbot.preprocess.dataset_transform import build_image_transform, prerender_dataset_copy

# Option A: Online transform callable (identical to inference)
transform = build_image_transform({"method": "clahe_lab", "clip_limit": 2.0})
img_out = transform(img_bgr)

# Option B: Pre-rendered copy of a YOLO/COCO dataset on local SSD before training
res = prerender_dataset_copy(
    src_dir="/content/data/leaf_v1",
    dst_dir="/content/data/leaf_v1_clahe",
    preprocess_cfg={"method": "clahe_lab", "clip_limit": 2.0},
)
```

`prerender_dataset_copy()` transforms every image using the registered plugin, copies labels/annotations/splits verbatim, updates `dataset.yaml`'s `path`, and writes `preprocess_meta.json` with the resolved config hash.

---

## 2. ROI Plugins (`ROIS`)

Every ROI plugin implements `extract(frame: Frame) -> list[RoiCrop]` and `remap(crop_detections, crops, orig_frame) -> list[Detection]`, mapping all detections (and optional boolean masks) back into **full-frame pixel coordinates**.

| ID | `roi.type` | Module | Config keys (defaults) | Measured `extract()` p50 (ms) |
|---|---|---|---|---:|
| R0 | `full` | `leafbot/roi/full.py` | (none) | 0.001 |
| R1 | `static` | `leafbot/roi/static.py` | `polygon=null`, `crop_xyxy=null`, `normalized=false`, `camera_config=null`, `mask_outside=true`, `filter_outside_centers=true` | 0.061 |
| R2 | `vegetation` | `leafbot/roi/vegetation.py` | `pad_frac=0.10`, `exg_min_threshold=20`, `morph_kernel=5`, `min_green_frac=0.002`, `min_crop_px=32` | 7.769 |
| R4 | `tiling` | `leafbot/roi/tiling.py` | `grid=[2, 2]`, `overlap=0.20`, `include_full_frame=false`, `merge_method="wbf"\|"nms"`, `merge_iou=0.55`, `roi_crop_xyxy=null` | 0.086* |

- **Command:** `python scripts/bench_preprocess.py --seed 42` (`2026-12-01`, shared laptop CPU with no other tuning)
- *`tiling` extraction takes 0.086 ms, while downstream detector cost scales by the tile count (4x for 2x2).*
- *(Note: R3 bed/row ROI from design 3.5 is deferred until the row-detection task exists.)*

### 2.1 Camera-Config Static Polygon (R1)

Store mount-specific polygons or crops in `configs/cameras/<mount>.yaml`:

```yaml
device: 0
width: 640
height: 480
roi_normalized: true
roi_polygon: [[0.05, 0.10], [0.95, 0.10], [0.95, 0.95], [0.05, 0.95]]
```

Then select it in pipeline YAML:

```yaml
roi:
  type: static
  camera_config: configs/cameras/default.yaml
```

### 2.2 Full-Frame Ground Truth Scoring Rule

Per design plan section 3.5, evaluation (`evaluate_detector_on_coco`) always scores ROI outputs against **all ground-truth leaves of the full frame**, so any leaf cropped out by an ROI counts as a miss (FN). Each ROI plugin records `frame.meta["roi_box_xyxy"]` so evaluators can report inside-ROI recall alongside full-frame recall.

---

## 3. Flip Augmentations (`F0`–`F3`) and TTA (`T0`/`T1`)

### 3.1 Training Flip Configs (`configs/train/`)

All four configs validate strictly against `FlipAugConfig` (`leafbot/detectors/tta.py`):

| File | ID | `fliplr` | `flipud` | `rot90` | Use case |
|---|---|---:|---:|---|---|
| `configs/train/f0_no_flip.yaml` | F0 | 0.0 | 0.0 | `false` | Control (no flip) |
| `configs/train/f1_hflip.yaml` | F1 | 0.5 | 0.0 | `false` | Default baseline for S1–S4 |
| `configs/train/f2_hvflip.yaml` | F2 | 0.5 | 0.5 | `false` | Top-down mounts only |
| `configs/train/f3_hvflip_rot90.yaml` | F3 | 0.5 | 0.5 | `true` (`rot90_p=0.5`) | Top-down mounts only |

### 3.2 Test-Time Augmentation Wrapper (`detector.type: tta`)

`leafbot/detectors/tta.py` registers `@DETECTORS.register("tta", config_model=TtaDetectorConfig)` wrapping any registered detector backend:

```yaml
detector:
  type: tta
  enabled: true          # false = T0 (pass-through), true = T1 (orig + hflip + WBF)
  horizontal_flip: true
  merge_method: wbf      # or: nms
  merge_iou: 0.55
  base_detector:
    type: classical_exg
    variant: exg_otsu
```

---

## 4. Sweep Configs (S3, S4, S5 — Not Yet Run)

These YAML files record the planned S3–S5 ablation grids (`stage: S3/S4/S5`, referencing `configs/pipeline/default.yaml`). They have **not yet been executed** and use an ablation spec schema distinct from the `TrainRunConfig` sweeps (`s0_first_run`, `s1_models_tier1`, `s1_models_tier2`, `s2_imgsz`) consumed by `leafbot train queue`:

- `configs/sweeps/s3_preprocess.yaml`: varies `preprocess.method` over `[none, clahe_lab, grayworld, auto_gamma, msrcr, bilateral, exg_mask]` on `val`.
- `configs/sweeps/s4_roi.yaml`: varies `roi` over `full`, `static`, `vegetation`, and `tiling` (`2x2`, 20% overlap, WBF) on `val`.
- `configs/sweeps/s5_flip.yaml`: varies training flip configs (`f0`–`f3`) and TTA (`T0` vs `T1`) on `val`.

---

## 5. Adding a New Preprocess or ROI Plugin (4 Steps)

See [ADDING_A_METHOD.md](ADDING_A_METHOD.md) for the full plugin and trainer walkthrough. Summary for preprocess and ROI plugins:

1. Create a module under `leafbot/preprocess/<name>.py` or `leafbot/roi/<name>.py` with a `StrictConfig` (`extra="forbid"`) Pydantic model specifying `method: Literal["<name>"]` (preprocess) or `type: Literal["<name>"]` (ROI).
2. Decorate the plugin class with `@PREPROCESSORS.register("<name>", config_model=...)` or `@ROIS.register("<name>", config_model=...)` and implement the protocol (`transform_image` + `process` for preprocess; `extract` + `remap` for ROI).
3. Add `"leafbot.preprocess.<name>"` or `"leafbot.roi.<name>"` to `_BUILTIN_PLUGIN_MODULES` in `leafbot/core/registry.py`.
4. Add unit tests verifying strict config rejection, output shape/dtype, determinism, coordinate remapping (for ROI), and CPU latency on a 640 x 480 synthetic frame.
