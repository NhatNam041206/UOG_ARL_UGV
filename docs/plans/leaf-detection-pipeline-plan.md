# Leafbot Leaf Detection Pipeline: Plan

Version 4, 2026-12-01 (v2 added model sizes, preprocessing / ROI / flip experiments, dataset inventory; v3 moved all training to Google Colab with checkpoints and auto-resume, added training priority tiers; v4: Colab Pro, all data on Google Drive and none in the repo). Scope: task T1 (leaf detection) and the hooks it gives to T2 (leaf classification) and T3 (confidence and rejection). Plan only; code below is interface sketches.

## 1. Goals and constraints

What the pipeline must do:

1. Find every leaf in a 640 × 480 frame from the robot camera and return a box (and optionally a mask) per leaf.
2. Attach a calibrated confidence and an explicit "unclear / rejected" state, so the robot never acts on a guess.
3. Let any detection method be swapped in through config, and be compared to the others on exactly the same data, metrics, and hardware.
4. Hand crops (up to 5 per frame) to the T2 classifier and publish results to the motion module.

Constraints taken from the project files:

| Constraint | Value | Source |
|---|---|---|
| Training hardware | Google Colab Pro (L4 or A100 preferred, T4 as fallback). All training, evaluation sweeps, and comparison run here. Sessions can disconnect, so every run checkpoints to Google Drive and resumes from the latest checkpoint | User decision 2026-12-01 |
| Demo / inference device | Laptop, RTX 3050 Ti Laptop GPU (4 GB VRAM), i7-11800H. Runs the web app and real-time pipeline with weights trained on Colab. Latency is benchmarked here, never on Colab | Research report, project memory |
| Input resolution | 640 × 480, fixed | DT3 proposal |
| Speed target | ≥ 10 FPS end to end (preprocess, detect, crop ≤ 5 leaves, classify, reject, postprocess) | DT3, experiment 8 |
| Accuracy target | mAP@0.5 ≥ 0.85 on the local, held-out test set | DT3, objective 2 |
| False positives | Measured on ≥ 200 leaf-free images (soil, furrows, shade, gravel) | Research report |
| Latency protocol | 50 warm-up frames, then 500 frames; report p50, p95, peak VRAM | Research report |
| Split rule | Split by plant and by capture session; same plant never in two splits | DT3, research report |
| Runs offline | No internet dependency at runtime | DT3 |
| Schedule | 2 weeks for the whole Leafbot project (vision and motion) | Project memory |
| Repo language | English for code and docs | Project memory |
| Motion base | ESP32 firmware, controlled over MQTT (owned by another party) | Project memory |

## 2. Pipeline architecture

```
 FrameSource ─▶ Preprocess ─▶ Detector ─▶ Postprocess ─▶ Tracker ─▶ Confidence/Reject ─▶ CropSelector ─▶ (T2 classifier) ─▶ Output sinks
 (camera,       (resize,       (swappable   (score/NMS,     (IDs,       (calibration,        (top-5 crops                     (JSON log,
  video,         letterbox,     backend)     size/ROI        temporal     quality gates,        for T2)                          MQTT, overlay
  image dir,     color norm,                 filters)        smoothing)   reject reasons)                                       video, replay)
  replay)        quality stats)
```

Every stage is a small class behind an interface, selected by name in a YAML config. Only the Detector is expected to change often; every other stage stays the same across methods, which is what makes comparisons fair.

### 2.1 Stage responsibilities

**FrameSource.** Camera (OpenCV / V4L2 / DirectShow), video file, image folder, or a recorded session (frames plus timestamps). Every frame carries `frame_id`, `timestamp`, `session_id`, and camera config id. A recorder writes raw frames to disk during field runs so the same sequence can be replayed later through any method. Replay is the main tool for examining methods side by side.

**Preprocess.** Resize or letterbox to the backend's input size, color conversion, and optional CLAHE / white balance (toggled by config so its effect can be measured). It also computes cheap image-quality stats used later by the reject stage: mean brightness, overexposed fraction, Laplacian variance (blur), green-pixel fraction (ExG).

**Detector (swappable).** Takes a preprocessed frame, returns raw detections in original-image pixel coordinates. See section 3.

**Postprocess.** Score threshold, class-agnostic NMS for backends that need it (YOLO26 and RF-DETR are NMS-free, so it is a no-op there), minimum and maximum box size, ROI mask (ignore robot body and sky regions), edge-truncation flag for leaves cut by the frame border.

**Tracker.** ByteTrack-style IoU tracker (or a simple IoU + Kalman tracker if dependencies must stay small). Gives each leaf a stable `track_id`, which allows: (a) temporal smoothing of confidence and T2 labels over N frames, (b) not re-classifying the same leaf every frame, (c) flicker and ID-switch metrics. Can be disabled for single-image evaluation.

**Confidence / Reject.** Turns raw detector scores into calibrated probabilities (per-backend temperature or Platt/isotonic, fitted on the validation split) and applies rejection rules. Every rejected leaf carries a reason code, for example `LOW_SCORE`, `TOO_SMALL`, `TRUNCATED`, `BLURRY_FRAME`, `OVEREXPOSED`, `UNSTABLE_TRACK`. Frame-level rejection (whole frame unusable) is separate from leaf-level rejection.

**CropSelector.** Picks at most 5 leaves for T2 per frame (highest calibrated confidence, largest, not truncated, not already classified on this track), crops with a fixed padding margin, and, if the backend returns masks, can blank the background. Crops are produced on GPU when possible to save copies.

**Output sinks.** All sinks receive the same `FrameResult` object:
- JSON Lines log (one line per frame; the ground truth for debugging and offline analysis),
- MQTT publisher for the motion module,
- overlay renderer (boxes, track IDs, confidence, reject reasons) to screen or MP4,
- metrics hook for live FPS and latency per stage.

### 2.2 Interface sketches

```python
# leafbot/perception/types.py
from dataclasses import dataclass, field
from typing import Optional, Protocol
import numpy as np

@dataclass
class Frame:
    image: np.ndarray            # HxWx3 BGR uint8, original resolution (640x480)
    frame_id: int
    timestamp: float
    session_id: str
    camera_id: str
    meta: dict = field(default_factory=dict)   # quality stats filled by Preprocess

@dataclass
class Detection:
    box_xyxy: tuple[float, float, float, float]  # original image pixels
    score_raw: float                             # backend's own score
    score_cal: Optional[float] = None            # calibrated probability
    mask: Optional[np.ndarray] = None            # HxW bool, if backend supports it
    track_id: Optional[int] = None
    truncated: bool = False
    status: str = "accepted"                     # "accepted" | "rejected"
    reject_reason: Optional[str] = None

@dataclass
class FrameResult:
    frame: Frame
    detections: list[Detection]
    frame_status: str                            # "ok" | "rejected"
    frame_reject_reason: Optional[str]
    timings_ms: dict[str, float]                 # per stage
    backend: str                                 # e.g. "yolo26n@sha256:ab12.."

class Detector(Protocol):
    name: str
    def load(self, cfg: dict) -> None: ...
    def warmup(self, n: int = 10) -> None: ...
    def detect(self, frames: list[Frame]) -> list[list[Detection]]: ...  # batched
    def info(self) -> dict: ...   # params, input size, precision, weights hash, license
```

Backends register themselves by name, so adding a method means one new file plus one config:

```python
DETECTORS: dict[str, type] = {}
def register(name):
    def wrap(cls):
        DETECTORS[name] = cls
        return cls
    return wrap

@register("yolo_ultralytics")
class UltralyticsDetector: ...
```

```yaml
# configs/pipeline/default.yaml
source:     {type: camera, device: 0, width: 640, height: 480}
preprocess: {clahe: false, white_balance: false}
detector:   {type: yolo_ultralytics, weights: weights/yolo26n_leaf_v1.engine, imgsz: 640, conf: 0.05}
postprocess: {min_box_px: 24, roi_mask: null, nms_iou: 0.6}
tracker:    {type: bytetrack, enabled: true}
confidence: {calibrator: calib/yolo26n_leaf_v1_temp.json, accept_threshold: 0.55}
crops:      {max_per_frame: 5, pad: 0.1, mask_background: false}
sinks:      [{type: jsonl, path: runs/}, {type: mqtt, topic: leafbot/vision/leaves}, {type: overlay}]
```

Note the detector runs with a low raw threshold (0.05) so the evaluation harness sees the full precision-recall curve; the operating threshold lives in the confidence stage, not inside the backend.

### 2.3 Output contract for the motion module

Published per frame on MQTT (and identical in the JSONL log):

```json
{
  "frame_id": 1842, "ts": 1764572400.123, "session": "s05",
  "status": "ok",
  "leaves": [
    {"id": 17, "box": [212, 88, 330, 190], "conf": 0.91, "status": "accepted",
     "side": "abaxial", "side_conf": 0.87},
    {"id": 21, "box": [40, 300, 96, 352], "conf": 0.31, "status": "rejected", "reason": "LOW_SCORE"}
  ],
  "latency_ms": 61.4, "backend": "yolo26n_leaf_v1"
}
```

The motion side only needs to read `status`, `leaves[].status`, `box`, and `conf`. Field names should be agreed once with whoever writes the control logic and then frozen (versioned with a `schema` field if it changes).

## 3. Detection models to compare (families × sizes)

All models implement the same `Detector` interface, are trained on the same single class `leaf` with the same recipe, and are scored by the same harness. Each family is tested at several sizes so the accuracy-versus-speed curve is visible, not just one point.

### 3.1 Model matrix

Params / FLOPs are the publisher's COCO numbers at 640 px. All models are trained on Colab (section 3.8). "Tier" is the training priority, because Colab GPU hours are limited: Tier 1 must run, Tier 2 runs if time allows, Tier 3 only if hours are left. Every model must still run on the 4 GB laptop for inference; m / l sizes are expected to miss 10 FPS there and are kept as accuracy references.

| ID | Family | Sizes | Params (M) | FLOPs (B) | License | Tier | Notes |
|---|---|---|---|---|---|---|---|
| C0 | Classical: ExG / ExG−ExR / HSV threshold + Otsu + morphology (+ watershed) | 4 variants | 0 | – | free | none | Floor every learned model must beat; also CPU fallback |
| Y26 | YOLO26 (Ultralytics, NMS-free) | n / s / m / l | 2.4 / 9.5 / 20.4 / 24.8 | 5.5 / 20.9 / 68.4 / 86.8 | AGPL-3.0 | n, s: 1; m: 2; l: 3 | Primary candidate family |
| Y11 | YOLO11 (Ultralytics) | n / s / m | 2.6 / 9.4 / 20.1 | 6.5 / 21.5 / 68.0 | AGPL-3.0 | n: 1; s: 2; m: 3 | Previous generation, needs NMS |
| Y8 | YOLOv8 (Ultralytics) | n / s / m | 3.2 / 11.2 / 25.9 | 8.7 / 28.6 / 78.9 | AGPL-3.0 | n: 1; s: 2; m: 3 | Named in DT3; most published leaf baselines |
| RFD | RF-DETR (Roboflow, DINOv2 backbone) | N / S / M | 30.5 / 32.1 / see release notes | 18.2 @384 / 32.4 @512 / – | Apache-2.0 | N: 1; S: 2; M: 3 | License-safe alternative, NMS-free |
| RTM | RTMDet (OpenMMLab) | tiny / s / m | 4.8 / 8.9 / 24.7 | 8.1 / 14.8 / 39.3 | Apache-2.0 | tiny: 2; s, m: 3 | Second license-safe family |
| SEG | YOLO26-seg (instance segmentation) | n / s / m | 2.7 / 10.4 / 23.6 | 9.3 / 34.5 / 121.7 | AGPL-3.0 | n: 1; s: 2; m: 3 | Box + mask; mask gives clean crops for T2 |
| L5 | ShuffleNetV2 + YOLOv5-Lite | e / s | small (< 2) | – | GPL-3.0 | 3 | Only if the DT3 report needs this exact comparison |
| REF | JK-TK PlantDiseaseDetection (YOLO11x, plant-domain weights) | x | 56.9 | 194.9 | Apache-2.0 | inference only | Accuracy upper reference; do not evaluate on FieldPlant test (it trained on it) |

Total: 4 classical variants and about 22 learned model variants. YOLO26 numbers are from the Ultralytics YOLO26 docs; the other params/FLOPs are from the publishers' model tables and the project research report, and should be checked against the downloaded weights (`info()` records them automatically).

### 3.2 Input size axis

For the 3 best models after the first round, also train and test at 416, 512, and 640 px (the frame is 640 × 480). Smaller input is the cheapest way to gain FPS and is often better than dropping one model size.

### 3.3 Offline helpers (not compared, not deployed)

Open-vocabulary detector (Grounding DINO or OWLv2, prompt "leaf") and SAM / SAM 2 for pre-labeling boxes and masks (section 5.3).

### 3.4 Preprocessing variants

Each variant is a Preprocess plugin selected by config. The same variant is applied at training and inference time, and its latency is counted in the end-to-end budget.

| ID | Method | What it targets | Cost on CPU (640×480, rough) |
|---|---|---|---|
| P0 | None (resize / letterbox only) | Reference | ~1 ms |
| P1 | CLAHE on the L channel of LAB | Harsh sun, deep shade, low contrast | ~2–3 ms |
| P2 | Gray-world white balance | Color cast at morning / evening, shade under net | ~1 ms |
| P3 | Auto gamma from mean brightness | Under or over exposure | ~1 ms |
| P4 | Multi-scale Retinex (MSRCR) | Strong uneven lighting | 15–30 ms (may be too slow; test anyway, then drop if it fails the budget) |
| P5 | Bilateral / fast NL-means denoise | Sensor noise in low light | 5–20 ms |
| P6 | Vegetation mask (ExG + Otsu) to darken non-green background | Soil, gravel, plastic false positives | ~2 ms |
| P7 | Best two combined (chosen after P1–P6) | – | sum |

Quick screen without retraining: run the stage-1 winner on the validation set with each variant applied only at inference. Variants that do not hurt are then retrained with the variant applied in training as well, because a preprocessing step that is not seen in training usually lowers accuracy.

### 3.5 ROI (region of interest) variants

| ID | Method | Purpose |
|---|---|---|
| R0 | Full frame | Reference |
| R1 | Static ROI from camera geometry (polygon or crop that excludes the robot body, sky, far background) | Fewer false positives, fewer pixels to process; fixed per camera mount, stored with the camera config |
| R2 | Dynamic vegetation ROI: bounding box of the ExG mask, padded by 10%, re-computed each frame | Skip empty frames quickly, focus on the plant |
| R3 | Bed / row ROI from the row-detection task (when it exists) | Only leaves on the target bed |
| R4 | Tiling (2 × 2 with 20% overlap, SAHI-style) inside the ROI, results merged with NMS / WBF | Small or far-away leaves; about 4× detector cost |

Scoring rule for ROI: metrics are always computed against all ground-truth leaves of the full frame, so leaves cut out by the ROI count as misses. A second number is reported only for leaves inside the ROI. This stops an ROI from looking good just by hiding hard regions.

### 3.6 Flip variants

Flip appears in three places, and each is tested separately:

| ID | Where | Variants | Note |
|---|---|---|---|
| F-train | Training augmentation | F0 no flip; F1 horizontal flip p = 0.5; F2 horizontal + vertical flip p = 0.5; F3 F2 + 90° rotation | Vertical flip and rotation only make sense if the camera looks top-down; for a side or angled view leaves have a gravity direction and F2 / F3 may hurt. That is exactly what the test shows |
| F-tta | Test-time augmentation | T0 off; T1 original + horizontal flip, merged with WBF | Costs about 2× detector time; keep only if the gain is clear and FPS still ≥ 10 |
| F-cam | Camera orientation | Config flag in FrameSource (`flip_h`, `flip_v`, `rotate`) | Not an experiment; fixes mounting so every model sees upright images |

Other augmentations (HSV jitter, scale, mosaic, blur) stay at the framework defaults and are identical for all models, so they do not confuse the comparison.

### 3.7 Experiment protocol (one factor at a time)

The full grid (22 models × 8 preprocessing × 5 ROI × 4 flip × 2 TTA) is far too large, so the comparison is staged. Each stage keeps everything else fixed, uses the validation split only, and passes its winner(s) to the next stage.

| Stage | Varies | Fixed | Runs (approx.) |
|---|---|---|---|
| S1 | Model family × size (section 3.1) | 640 px, P0, R0, F1, T0 | ~22 trainings + 4 classical |
| S2 | Input size 416 / 512 / 640 | Top 3 from S1 | 6 extra trainings |
| S3 | Preprocessing P1–P7 | Top 2 after S2 | inference screen for all, ~6 retrains for survivors |
| S4 | ROI R0–R4 | Best config after S3 | inference only (R1–R4 do not need retraining, except R4 if tiles change object scale a lot) |
| S5 | Flip F0–F3 and TTA T0/T1 | Best config after S4 | 3 retrains + 1 inference run |
| S6 | Final candidate(s), 3 seeds | Best config | 3–6 trainings |

To save GPU time, every learned model is first trained once on the public data (section 5), then fine-tuned on the local data; later stages fine-tune from that checkpoint. All runs go through one resumable training queue on Colab (section 3.8).

All variants are described as one sweep file that the harness expands:

```yaml
# configs/sweeps/s3_preprocess.yaml
base: configs/pipeline/best_after_s2.yaml
vary:
  preprocess.method: [none, clahe_lab, grayworld, auto_gamma, msrcr, bilateral, exg_mask]
mode: inference_only        # or: retrain
split: val
```

Each run in a sweep is one leaderboard row, so every method, size, preprocessing, ROI, and flip setting is compared on the same table and the same metrics.

### 3.8 Training on Google Colab: checkpoints and auto-resume

All training and validation sweeps run on Colab. Colab sessions disconnect (idle timeout, usage limits, about 12 h maximum), so the training code must survive being killed at any moment and continue where it stopped.

**Storage layout on Google Drive** (the single source of truth for everything produced by training):

```
MyDrive/leafbot/
  data/exports/<dataset_version>/        # zipped COCO + YOLO / RF-DETR exports, with SHA256SUMS
  runs/train/<run_id>/
    run.json                             # config, config hash, dataset version, git SHA, GPU type, seed
    status.json                          # pending | running | interrupted | done | failed, epoch, heartbeat
    checkpoints/last.pt                  # overwritten every epoch
    checkpoints/best.pt                  # best val mAP@0.5 so far
    checkpoints/epoch_<NNN>.pt           # snapshot every 10 epochs, keep the last 3
    results.csv                          # per-epoch losses and val metrics, minutes per epoch
  runs/eval/<run_id>/                    # metrics.json, plots, failure gallery (same format as section 4.4)
  queue/<sweep_name>.json                # the training queue: run_ids with status
  registry/models.yaml                   # finished models: weights, ONNX, calibrator, metrics; read by the web app
  reports/leaderboard.md, leaderboard.csv
```

**Rules**

1. `run_id` is derived from the config hash (model, size, imgsz, preprocessing, flip setting, dataset version, seed). Starting the same config again finds the same run instead of creating a new one.
2. Training writes to the Colab local disk (fast) and, at the end of every epoch, copies `last.pt`, `best.pt`, `results.csv`, and `status.json` to Drive. Copies are atomic (write to a temp file, then rename), so a disconnect never leaves a half-written checkpoint.
3. On start, for each run in the queue: `done` → skip; `running` or `interrupted` with a `last.pt` on Drive → copy it to local disk and **resume from it** (optimizer state, LR schedule, epoch counter, EMA restored); `pending` → start fresh (fine-tune runs start from their public-pretrain `best.pt`); `failed` → skip unless `retry_failed=True`.
4. Resume per framework: Ultralytics `YOLO(last.pt).train(resume=True)`; RF-DETR `train(resume=<checkpoint.pth>)`; MMDetection `--resume`. One wrapper function `train(run_cfg, resume="auto")` hides these differences.
5. A heartbeat updates `status.json` every few minutes. A `running` run whose heartbeat is older than 30 minutes is treated as `interrupted`, which covers Colab dying without any shutdown hook.
6. Dataset exports are copied from Drive to local disk once per session and checked against `SHA256SUMS` before training.
7. GPU type is recorded per run. Accuracy is comparable across T4 / L4 / A100; training time is not. Latency is never measured on Colab, only on the laptop.

**Compute budget.** The project has Colab Pro, so L4 / A100 GPUs are normally available and Tier 1 plus Tier 2 should fit in the two weeks. Compute units are still finite: run Tier 1 first; the notebook logs minutes per epoch and GPU type for every run and shows the estimated hours left for the queue, so Tier 3 is started only if the numbers allow. Pro sessions still disconnect when the browser tab closes or a time limit is hit, so checkpoints and auto-resume stay mandatory.

## 4. Evaluation harness

The harness is the most important part for "examining various methods": one command, one dataset definition, one metric implementation, and one results table for every backend.

### 4.1 Principles

1. **One metric implementation for all.** Compute mAP with pycocotools (or faster-coco-eval) from each backend's raw detections. Never compare numbers reported by each framework's own validator, because they differ in matching rules and interpolation.
2. **Frozen inputs.** Dataset version, split lists, and weights are referenced by hash. Each run records git SHA, config hash, weights hash, dataset version, hardware, driver, and precision.
3. **Same hardware, same protocol.** Latency is measured on the laptop with the same power mode, 640 × 480 input, 50 warm-up + 500 timed frames.
4. **Test set is touched once.** All tuning (thresholds, calibration, NMS IoU) uses the validation split. The test split is evaluated at the freeze point only.

### 4.2 Commands

```bash
leafbot-eval detect  --pipeline configs/pipeline/default.yaml --detector configs/detectors/yolo26n.yaml \
                     --dataset data/leaf_local_v1 --split val --out runs/eval/
leafbot-eval bench   --detector configs/detectors/yolo26n.yaml --frames 500 --warmup 50
leafbot-eval robust  --detector ... --split val --perturb configs/perturb/default.yaml
leafbot-eval video   --detector ... --replay recordings/s05/            # tracking / stability metrics
leafbot-eval compare runs/eval/*/metrics.json --out reports/leaderboard.md
```

### 4.3 Metrics

| Group | Metric | Why |
|---|---|---|
| Accuracy | mAP@0.5 (acceptance metric), mAP@0.5:0.95, precision and recall at the operating threshold | Matches DT3 target; operating point is what the robot actually uses |
| Size | Recall for small / medium / large leaves (thresholds set from local data) | Far-away leaves are the usual failure |
| False positives | FP per image on the negative set (≥ 200 leaf-free frames) | Avoids acting on soil, stones, or shadows |
| Slices | All of the above split by lighting (sun / shade / overcast), occlusion (low / medium / high), background (soil / mulch / weeds), session | Shows where a method breaks, not just its average |
| Robustness | Relative mAP drop under brightness ±40%, motion blur, Gaussian noise, JPEG q=40, color temperature shift | Proxy for field conditions not yet captured |
| Calibration | ECE (15 bins) of detection confidence before and after calibration; reliability diagram | Confidence must mean what it says |
| Rejection | Risk-coverage curve and AURC; accepted-set precision at the chosen threshold (target: errors ≤ 5% of accepted) | Measures the value of the reject state |
| Temporal | ID switches per 100 frames, detection flicker rate (track present/absent toggles), confidence jitter | Matters for a moving robot |
| Cascade | T2 macro-F1 on detector crops vs. on ground-truth crops | Shows how much detection errors hurt T2 |
| Speed | p50 / p95 latency per stage and end to end, FPS, peak VRAM, CPU %, GPU temperature, dropped frames | ≥ 10 FPS target |

Uncertainty: bootstrap 95% confidence intervals resampled by plant (not by image), and 3 to 5 training seeds for the final two candidates if time allows.

### 4.4 Outputs per run

```
runs/eval/2026-12-06_yolo26n_v1_val/
  run.json          # git sha, config hash, weights hash, dataset version, hardware
  detections.json   # COCO-format raw detections
  metrics.json      # every metric above, plus per-slice tables
  pr_curve.png  reliability.png  risk_coverage.png
  failures/         # top-N false positives and false negatives as overlay images
```

`compare` merges `metrics.json` files into one leaderboard (markdown table plus CSV) with the acceptance targets highlighted. The `failures/` gallery is the quickest way to understand why one method beats another.

## 5. Data and labeling plan

The DT3 proposal targets 2,000 images over 3 months. Inside 2 weeks that is not realistic; the plan below is a scaled version that keeps the same rules (split by plant and session, double-checked labels, held-out test set).

### 5.1 Available datasets and image counts

Only datasets usable for leaf detection (T1) or leaf-side classification (T2) on RGB images are listed. Disease-only classification sets (one leaf per image, no boxes), hyperspectral sets, and image-level counting sets are left out on purpose.

"Status" says where the count comes from: **verified** means read from the dataset's own page or paper during this planning; **report** means taken from the project research report and not re-checked; **recount** means the exact image count must be taken after download. The `tools/dataset_stats.py` script (in the implementation plan) recounts every dataset after download and writes the real numbers into `data/INVENTORY.md`; those replace this table.

**A. Leaf boxes in field / real-scene RGB images (main training data for T1)**

| Dataset | Images | Leaf annotations | Plants / domain | Annotation | License | Status |
|---|---|---|---|---|---|---|
| FieldPlant | 5,170 | 8,629 leaves (27 disease classes, merged to `leaf`) | Plantation field photos (Cameroon) | Boxes | CC BY 4.0 (report) | verified counts |
| PlantDoc | 2,569 | 8,851 leaves | 13 species, 30 classes; field + web images | Boxes | CC BY 4.0 | verified |
| RoCoLe | 1,560 | 2,329 objects | Robusta coffee, field, phone camera | Polygons → boxes | CC BY 4.0 | report |
| BRACOT | 300 | thousands (not stated exactly) | Arabica coffee canopy, field | Polygons (VIA) → boxes | CC BY 4.0 | report |
| **Subtotal A** | **9,599** | **≥ 19,809** | | | | |

**B. Leaf instance masks, top-down view (use only if the Leafbot camera looks down at the bed)**

| Dataset | Images | Leaf annotations | Plants / domain | Annotation | License | Status |
|---|---|---|---|---|---|---|
| PhenoBench | 2,872 (per paper; recount) | > 30,000 crop leaves | Sugar beet, UAV, real field | Leaf instance masks | check on download | leaf count verified, images recount |
| GrowliFlower | recount | leaf masks on 2,587 plants | Cauliflower, real field | Leaf instance masks | check on download | plant count verified |
| CropAndWeedAndLeaf (ReLeaf) | 345 patches | leaf masks, 23 species | Crops and weeds, real field | Leaf instance masks | academic use | verified |
| CVPPP LSC | recount | leaf masks on 810 plants | Rosette plants, lab | Leaf instance masks | research use | plant count verified |
| KOMATSUNA | recount | leaf masks on 1,200 plant views | Komatsuna, lab, RGB-D | Leaf instance masks | research use | plant count verified |

Masks convert to boxes directly, and they are the only public source for training the segmentation models (SEG in 3.1). Lab sets (LSC, KOMATSUNA) are lowest priority because of the domain gap.

**C. Negatives (no leaves)**

| Source | Images | Use | Status |
|---|---|---|---|
| Open Images backgrounds (soil, gravel, concrete, greenhouse floor) | 500 | Hard negatives in training | report |
| Local negatives (bare soil, furrows, shade, gravel, robot parts) | ≥ 200 | FP test set (never trained on) | to capture |

**D. Leaf side, upper vs lower surface (T2)**

| Dataset | Images | Label | Domain | Status |
|---|---|---|---|---|
| RoCoLe (side metadata) | 1,560 (same images as A) | adaxial / abaxial | Field coffee | report |
| Acer nigrum IFML 004 | 480 scans (paired sides) | adaxial / abaxial | Flatbed scanner, white background | report |
| BRACOL | 1,747 | abaxial only | Semi-controlled, white paper | report; cannot be used alone (one class only) |

**E. Local Leafbot data (the only data that counts for acceptance)**

| Set | Images | Notes |
|---|---|---|
| Local labeled frames | 600–1,000 (target) | ≥ 30 plants, ≥ 4 sessions, split 70/10/20 by plant and session |
| Local test set | 150–200 of the above | Locked on day 4, touched once at freeze |
| Local recorded sequences | 3–5 clips of 30–60 s | Tracking and stability metrics |

**Totals**

| Group | Images |
|---|---|
| A. Field leaf boxes | 9,599 |
| B. Top-down leaf masks (known counts only: PhenoBench + CropAndWeedAndLeaf) | ~3,217 + recount of GrowliFlower, LSC, KOMATSUNA |
| C. Negatives | ~700 |
| D. Leaf side (excluding RoCoLe, already counted in A) | 2,227 |
| E. Local | 600–1,000 + clips |
| **Public total available for T1 (A + B known + C public)** | **≈ 13,300** |

Public data initializes models only; acceptance numbers come from the local test set.

### 5.2 Local capture targets (2-week version)

- At least 4 capture sessions on different days or times (morning sun, midday, overcast or shade).
- At least 30 distinct plants, each with a plant ID written in the manifest.
- Record video while the robot moves at operating speed, then sample frames (about 1 to 2 FPS) and drop near-duplicates (perceptual hash) before labeling.
- About 600 to 1,000 labeled frames total. Split 70 / 10 / 20 by plant and session. Test set: about 150 to 200 frames from plants and at least one session never seen in training.
- Keep a few full recorded sequences (30 to 60 s each) unlabeled or sparsely labeled for tracking and stability evaluation.

### 5.3 Labeling

- Tool: CVAT or Label Studio (self-hosted, so field images stay local). Export COCO as the canonical format; convert to YOLO format with a script.
- Model-assisted labeling: pre-label with the public-data model (or open-vocabulary detector) and refine with SAM for masks; annotators only correct. This roughly halves labeling time.
- Labeling rules (write once on day 1, keep in `docs/labeling_guide.md`):
  - Single class `leaf`. Box the visible extent of each leaf blade (exclude petiole).
  - Label a leaf if at least about 30% of it is visible and it is larger than about 16 px on its short side; smaller or more hidden leaves are marked `ignore` (excluded from both FP and FN counting).
  - Leaves cut by the image border are labeled and flagged `truncated`.
  - Per-image tags: lighting, occlusion level, background, session, plant ID.
- Quality: 20% of images labeled independently by a second person; measure agreement (box-level F1 at IoU 0.5). If below about 0.85, fix the guide and relabel the disputed cases.

### 5.4 Where data lives (decided 2026-12-01: Google Drive)

- **No data in the codebase.** Every dataset, export, recording, and label file lives under `ARTIFACT_ROOT = MyDrive/leafbot/` on Google Drive. The repo holds only dataset cards (`datasets/<name>.yaml`: source URL, license, version, sha256), split lists, manifests' schema, and scripts.
- **Data preparation runs in the cloud.** Public datasets are downloaded and converted inside Colab, never on the laptop. Processed exports (resized so the long side is ≤ 1280 px) are stored on Drive as one zip per dataset version, with `SHA256SUMS`.
- **Training reads a local copy.** Each Colab session copies the zip from Drive to the Colab local SSD and checks the hash before training (Drive is slow with many small files).
- **Field captures** are written by the laptop recorder into a Google Drive for desktop folder, so they go to Drive without passing through the repo. Labeling uses CVAT (cloud) or Label Studio launched from Colab; exports go back to Drive.
- Tests and smoke tests use synthetic images generated at runtime.

### 5.5 Dataset layout (under ARTIFACT_ROOT)

```
data/leaf_local_v1/
  images/<session>/<frame>.jpg
  annotations/coco_all.json
  manifest.csv          # image, plant_id, session_id, lighting, occlusion, background, labeler, label_version
  splits/{train,val,test,negatives}.txt
  SHA256SUMS
```

## 6. Confidence and rejection design

1. **Calibrate** each backend's scores on the validation split (temperature scaling for logit-based scores, isotonic regression otherwise). Store the calibrator next to the weights; it is part of the model version.
2. **Leaf-level rules**: reject if calibrated confidence < accept threshold, box too small, truncated (unless the downstream task allows it), or the track is younger than N frames.
3. **Frame-level rules**: reject the whole frame if it is too blurry, over or under exposed, or the camera is blocked (very low green fraction plus very low texture).
4. **Temporal smoothing**: exponential moving average of confidence per track; accept a leaf only after it has been seen in k of the last n frames (e.g. 3 of 5).
5. **Thresholds** are chosen on validation so that errors among accepted leaves stay ≤ 5%, then frozen. The same mechanism carries over to T2 (temperature scaling plus conformal prediction, returning "unclear" when the prediction set holds both sides or none).

## 7. Edge deployment notes (laptop, inference only)

- Weights come from `MyDrive/leafbot/registry/models.yaml` (synced to the laptop with Google Drive for desktop or `rclone`). The laptop never trains.

- Export path: PyTorch → ONNX (opset 17) → TensorRT FP16 engine built on the laptop itself (engines are not portable across GPUs or driver versions). Keep ONNX Runtime CUDA as a fallback and ONNX Runtime CPU as a last resort.
- Run capture, inference, and output in separate threads with a size-1 queue (always process the newest frame, drop stale ones) and count dropped frames.
- Keep the detector and T2 classifier both resident on the GPU; budget about 3 GB of the 4 GB VRAM. Batch the up-to-5 crops into one T2 call.
- Latency budget at 10 FPS (100 ms): capture + preprocess ≤ 10 ms, detector ≤ 15 ms, postprocess + tracking ≤ 5 ms, crops + T2 ≤ 25 ms, sinks ≤ 5 ms, leaving roughly 40 ms headroom.
- Fix the laptop power plan (plugged in, high-performance mode) during benchmarks and record GPU clocks and temperature, since laptop GPUs throttle.
- Version everything in `run.json`: CUDA, TensorRT, driver, ONNX opset, precision.
- Licensing decision needed before shipping: YOLO26n / YOLOv8n are AGPL-3.0; RF-DETR-N is Apache-2.0.

## 8. Proposed repository layout

```
leafbot/perception/
  types.py  registry.py  pipeline.py
  sources/      camera.py  video.py  folder.py  replay.py  recorder.py
  preprocess/   basic.py  quality.py
  detectors/    classical_exg.py  yolo_ultralytics.py  rfdetr.py  onnx_trt.py
  postprocess/  filters.py
  tracking/     bytetrack.py  iou_tracker.py
  confidence/   calibrate.py  reject.py
  crops/        selector.py
  sinks/        jsonl.py  mqtt.py  overlay.py
leafbot/eval/   detect_eval.py  bench.py  robust.py  video_eval.py  compare.py  slices.py
configs/        pipeline/  detectors/  perturb/
tools/          convert_coco_yolo.py  dedup.py  make_splits.py  sample_frames.py
docs/           labeling_guide.md  output_contract.md
tests/          (interface contract tests that every backend must pass)
```

A contract test suite runs every registered backend on a few fixed images and checks output types, coordinate ranges, determinism, and that `info()` is complete. A new method is "integrated" when it passes those tests and produces a leaderboard row.

## 9. Two-week schedule

Day 1 is the day work starts. Vision and motion share these two weeks, so the plan front-loads the interface contract so the motion work can proceed against recorded outputs.

| Days | Phase | Deliverables | Exit check |
|---|---|---|---|
| 1 | P0. Lock the spec | Camera mount and angle, crop species, labeling guide, output contract (section 2.3), license choice | Written decisions in `docs/` |
| 1–3 | P1. Skeleton and baseline | Interfaces, registry, sources (camera / video / replay / recorder), JSONL + overlay sinks, C0 classical backend, eval harness with COCO metrics and leaderboard | C0 runs end to end on a video; first leaderboard row |
| 2–4 | P2. Data | Capture sessions 1–2 plus negatives; public data converted; pre-labeling; first 300 labeled frames; splits frozen for val/test | Manifest and split files with hashes |
| 3–6 | P3. Model comparison S1–S2 | Public pretraining then local fine-tune for every model in 3.1 (on Colab, Tier 1 first, resumable queue); input-size sweep for top 3; sessions 3–4 captured and labeled | ~26 leaderboard rows (val) |
| 6–8 | P4. Preprocessing, ROI, flip (S3–S5) and confidence | Sweeps from 3.4–3.6; tracker, calibration, reject rules, slice and perturbation reports, failure galleries | Best config chosen; ECE and risk-coverage reported |
| 7–9 | P5. T2 hook and integration | CropSelector feeding T2; cascade metric; MQTT sink; dry run with the motion team on recorded data | Motion code consumes live messages |
| 9–11 | P6. Edge optimization | ONNX / TensorRT FP16, threading, latency bench on the laptop | ≥ 10 FPS end to end, p95 reported |
| 12 | P7. Freeze and final test | Lock weights, thresholds, calibrators, config; run the test split once | Acceptance table (mAP@0.5, FP/img, FPS) |
| 13 | P8. Field run | Full system on the robot; record everything; collect failure cases | Recorded run plus log |
| 14 | Buffer and demo | Fix blockers, demo, short report from the leaderboard | Demo done |

If time gets short, cut in this order: m / l sizes, L5 and REF models, P4 Retinex and R4 tiling, perturbation suite, multi-seed runs. Do not cut: split-by-plant test set, negatives, latency bench, reject state.

Fits the existing workflow: each phase can be one handoff (plan → implementer → review), with phase tasks written into CLAUDE.md for the implementer.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Not enough local labeled data in time | Model-assisted labeling, prioritize test set quality over train set size, lean on public pretraining |
| Field lighting very different from training | Capture across times of day, perturbation tests, reject state for over/under exposure |
| Overlapping leaves merge into one box | Labeling rule for occlusion, size/recall slices, try segmentation models (SEG) |
| Laptop throttling misses 10 FPS | TensorRT FP16, smaller imgsz (512) as a measured fallback, classify only new tracks |
| AGPL incompatible with project goals | RF-DETR-N kept as a ready alternative behind the same interface |
| Motion integration late | Output contract fixed on day 1; motion team tests against recorded JSONL replay |

## 11. Open questions for the team

1. Camera mount: top-down over the bed, or low and angled up into the canopy? This changes leaf size distribution and the labeling rules.
2. Which crop (species) is the demo target, and is a single crop enough for the 2-week demo?
3. Open-source / academic release, or closed product? This settles YOLO (AGPL) vs RF-DETR (Apache).
4. Does the motion module need only boxes in image space, or physical positions (which needs camera calibration, a DT3 task outside this plan)?
5. Can the team capture 100 to 200 leaf-free negative frames in the field early in week 1?
