# Leafbot Pipeline v2 — Software & ML System Design

> **Status:** Phase D Design (NO implementation code).
> **Binding Inputs:**
> - `docs/superpowers/handoffs/2026-12-05-pipeline-v2/general-pipeline.md` (APPROVED 2026-12-05)
> - `docs/research/pipeline_v2_research.md` (Phase R1 technology stack)
> - `docs/research/datasets_v2.md` (Phase R2 audited datasets & split plan)
> **Target Machine:** 11th Gen Intel Core i7-11800H (8C/16T, Tiger Lake-H, AVX-512/VNNI silicon), NVIDIA GeForce RTX 3050 Ti Laptop GPU (**4 GB VRAM**), **16 GB** host RAM (~9.7 GiB in WSL2). Dual-use work & training PC.
> **Design Principles:** Strict backward compatibility at `L1`, small SOLID `Protocol`-based plugins, strict Pydantic v2 configs (`ConfigDict(extra="forbid")`), zero leakage, zero OOM inside 4 GB VRAM, and thermal/RAM-safe training.

---

## 1. Architecture Overview & Layer Dependence (`L1`–`L4`)

Pipeline v2 extends the existing `leafbot.core.pipeline.Pipeline` without breaking `L1` detection behavior. Every frame executes the fast synchronous path (**Stage 0 Preprocess → Stage 1 Detect → Postprocess → Track → Confidence**), while heavy coffee-specific stages (**L2 Classify → L3 Segment → L4 Health**) run selectively per new `track_id` or every $N$ frames through an asynchronous single-worker cache so the live stream maintains Stage 1 CPU FPS (`>= 25 FPS` target).

### 1.1 Depth Levels & Strict Dependency Graph

| Level | Active Stages | Mandatory Prerequisites | Per-Leaf Output Populated | Stops Early If |
| --- | --- | --- | --- | --- |
| **`L1`** *(default)* | `0 (opt) → 1 Detect (+Track/Conf)` | `detector` | `id`, `box`, `conf`, `status`, `reason?` (**exact v1 schema `1`**) | Frame rejected or `det.status == "rejected"` |
| **`L2`** | `L1 + 2 Classify` | `detector`, `classifier` | `+ species` (`coffee`\|`other`\|`uncertain`), `species_conf` | `species != "coffee"` (`other` or `uncertain` stops here) |
| **`L3`** | `L2 + 3 Segment` | `detector`, `classifier`, `segmenter` | `+ mask_rle` / `mask_polygon`, `leaf_area_px`, `mask_quality` | `mask_quality < min_mask_quality` or `leaf_area_px < min_leaf_area_px` |
| **`L4`** | `L3 + 4 Health` | `detector`, `classifier`, `segmenter`, `health` | `+ disease[]`, `disease_scores{}`, `disease_conf`, `severity_pct`, `severity_grade` (`0–5`), `health_status` (`accepted`\|`uncertain`) | End of pipeline |

### 1.2 Config Validation Rules (`PipelineConfig`)
`leafbot/core/config.py` adds `level: Literal["L1", "L2", "L3", "L4"] = "L1"`, optional plugin blocks `classifier`, `segmenter`, `health`, and `schedule: HeavyScheduleConfig`. Inside `@model_validator(mode="after")`:
1. **Default `L1` compatibility:** Existing v1 YAML configs omit `level`, `classifier`, `segmenter`, `health`, and `schedule`. They validate cleanly with `level="L1"` and produce the **exact v1 execution path and `schema: 1` JSON output**.
2. **Forward prerequisite check (fail-fast `ValueError`):**
   - `level in {"L2", "L3", "L4"}` requires `classifier is not None` and `classifier.type != "none"`.
   - `level in {"L3", "L4"}` requires `segmenter is not None` and `segmenter.type != "none"`.
   - `level == "L4"` requires `health is not None` and `health.type != "none"`.
3. **Orphan-stage guard (fail-fast `ValueError`):** Configuring an enabled `segmenter` when `level == "L1"` or `classifier is None`, or configuring an enabled `health` module without `segmenter` and `classifier`, raises `ValueError("Stage <X> requires prerequisites <Y> and level >= <Lk>")` (matches `general-pipeline.md`: *"Enabling a stage without its dependencies is a config error"*).
4. **Device pinning guard:** When `LEAFBOT_WEB_CPU_ONLY=1` or `cpu_only=True`, config overrides cannot enable CUDA/TRT on any stage (consistent with existing `leafbot/web/services/pipeline_service.py`).

---

## 2. Module Interfaces, Dataclasses & Registries

All new plugins follow the exact conventions of `leafbot/core/types.py` (`typing.Protocol` + lightweight dataclasses) and `leafbot/core/registry.py` (`Registry[T]` + `StrictConfig` Pydantic schemas).

### 2.1 Stage 0 — Preprocessor Presets (`leafbot/preprocess/`)
Existing `leafbot/preprocess/` provides `none`, `clahe_lab`, `grayworld`, `auto_gamma`, `msrcr`, `bilateral`, `exg_mask`, `compose`, and `compute_quality_stats(frame)` (`mean_brightness`, `overexposed_frac`, `blur_laplacian`, `exg_frac`). Pipeline v2 adds a thin **`preset`** plugin (`@PREPROCESSORS.register("preset", config_model=PresetPreprocessConfig)`) — keeping all existing methods unchanged:

| Preset Name | Expanded Transform Chain | Intended Case | Est. CPU Cost (`640×480`) |
| --- | --- | --- | --- |
| **`none`** | Pass-through (`BasicPreprocessor`) | Clean diffused daylight / default fast path | ~0 ms |
| **`light`** | `compose([grayworld, auto_gamma])` | Mild white-balance drift or mild under/over-exposure | `to measure` (~1–3 ms LUT) |
| **`full`** | `compose([grayworld, clahe_lab, bilateral])` | Harsh canopy shadows + sensor noise (still avoids slow `msrcr`) | `to measure` (~5–12 ms) |
| **`auto`** | Dynamic per-frame router reading `compute_quality_stats(frame)`: if `mean_brightness < 65` or `mean_brightness > 195` → `auto_gamma` + `clahe_lab`; else if `overexposed_frac > 0.15` → `clahe_lab`; else if `blur_laplacian < 25` → pass-through (don't amplify blur); else → `none` | Uncontrolled field lighting on UGV | `to measure` (~1–5 ms) |
| **Custom list** | Existing `method: "compose"` with `steps: [...]` | Arbitrary user-specified chain | Sum of steps |

### 2.2 Stage 1–4 Protocols (`leafbot/core/types.py`)

```python
class Detector(Protocol):  # EXISTING — unchanged
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def warmup(self, n: int = 10) -> None: ...
    def detect(self, frames: list[Frame]) -> list[list[Detection]]: ...
    def info(self) -> dict[str, Any]: ...


class LeafClassifier(Protocol):  # NEW (Stage 2 / L2)
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def warmup(self, n: int = 4) -> None: ...
    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]: ...
    def info(self) -> dict[str, Any]: ...


class LeafSegmenter(Protocol):  # NEW (Stage 3 / L3)
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def warmup(self, n: int = 2) -> None: ...
    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]: ...
    def info(self) -> dict[str, Any]: ...


class DiseaseClassifier(Protocol):  # NEW (Stage 4a sub-component)
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def predict(
        self,
        masked_crops_bgr: Sequence[np.ndarray],
        masks: Sequence[np.ndarray],
    ) -> list[DiseaseResult]: ...
    def info(self) -> dict[str, Any]: ...


class SeverityEstimator(Protocol):  # NEW (Stage 4b sub-component)
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def estimate(
        self,
        masked_crops_bgr: Sequence[np.ndarray],
        leaf_masks: Sequence[np.ndarray],
        disease_results: Sequence[DiseaseResult],
    ) -> list[SeverityResult]: ...
    def info(self) -> dict[str, Any]: ...


class HealthAssessor(Protocol):  # NEW (Stage 4 / L4 facade composing 4a + 4b)
    name: str
    def load(self, cfg: dict[str, Any]) -> None: ...
    def warmup(self, n: int = 2) -> None: ...
    def assess(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
        leaf_masks: Sequence[np.ndarray],
    ) -> list[HealthResult]: ...
    def info(self) -> dict[str, Any]: ...
```

**Design note (SOLID):**
- **Single Responsibility:** `DiseaseClassifier` predicts multi-label disease probabilities; `SeverityEstimator` computes pixel lesion ratio (`lesion_px / leaf_area_px * 100`) and `0–5` grade; `CompositeHealthAssessor` composes them, handles glare masking, and resolves the final `accepted | uncertain` status.
- **Efficiency at Stage 3:** `LeafSegmenter.segment(frame_bgr, boxes_xyxy)` takes the **full frame once** plus all confirmed `coffee` boxes so `sam2.1_hiera_tiny` / `Light HQ-SAM` / `EfficientSAM-Ti` runs its image encoder **once per keyframe** and batch-decodes all boxes in a few ms.

### 2.3 Per-Leaf Result Dataclasses & JSON Schema v2 (`leafbot/core/types.py`, `leafbot/sinks/jsonl.py`)

```python
@dataclass(frozen=True)
class SpeciesResult:
    species: Literal["coffee", "other", "uncertain"]
    species_conf: float          # calibrated probability in [0, 1]
    ood_score: float | None = None
    status: Literal["accepted", "rejected", "uncertain"] = "accepted"
    reason: str | None = None

@dataclass(frozen=True)
class MaskResult:
    mask: np.ndarray             # H_box x W_box or H x W bool
    leaf_area_px: int
    mask_quality: float          # predicted IoU / boundary confidence in [0, 1]
    polygon: list[list[float]] | None = None
    rle: dict[str, Any] | None = None
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None

@dataclass(frozen=True)
class DiseaseResult:
    diseases: list[str]                  # active labels from 6-class taxonomy
    scores: dict[str, float]             # per-class calibrated probability
    disease_conf: float                  # max active prob (or healthy prob)
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None

@dataclass(frozen=True)
class SeverityResult:
    severity_pct: float                  # 0.0..100.0 (lesion_px / leaf_area_px * 100)
    severity_grade: int                  # unified 0..5 scale
    lesion_area_px: int | None = None
    ordinal_grade: int | None = None     # Track-B cross-check grade (0..5)
    glare_frac: float = 0.0
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None

@dataclass(frozen=True)
class HealthResult:
    disease: DiseaseResult
    severity: SeverityResult
    status: Literal["accepted", "uncertain"]
    reason: str | None = None
```

`Detection` in `leafbot/core/types.py` adds **optional default-`None` fields** so all existing v1 constructors (`Detection(box_xyxy=..., score_raw=...)`) stay 100% compatible:
- `species: SpeciesResult | None = None`
- `mask_result: MaskResult | None = None`
- `health: HealthResult | None = None`
- `heavy_cache_age: int | None = None`

**JSON Output Schema Contract (`frame_result_to_record`):**
- When `cfg.level == "L1"`: emits **`"schema": 1`** with the exact existing keys (`schema`, `frame_id`, `ts`, `session`, `status`, `leaves[{id, box, conf, status, reason?}]`, `latency_ms`, `backend`, `reason?`) — **zero v1 regression**.
- When `cfg.level in {"L2", "L3", "L4"}`: emits **`"schema": 2`**, which is a **strict superset of v1**:
  - Top-level v1 keys preserved verbatim + `"level": "L2"|"L3"|"L4"`, `"timings_ms": {...}`, `"live_fps": float`.
  - Per-leaf v1 keys preserved verbatim (`id`, `box`, `conf`, `status`, `reason?`) + optional stage fields populated strictly up to `cfg.level`:
    - `L2+`: `"species"`, `"species_conf"`, `"species_status"`, `"ood_score"`
    - `L3+` *(when `species == "coffee"`)*: `"leaf_area_px"`, `"mask_quality"`, `"mask_polygon"` (simplified contour for UI/JSON) or `"mask_rle"` (COCO uncompressed RLE)
    - `L4` *(when `species == "coffee"` and L3 accepted)*: `"disease"` (list of active labels), `"disease_scores"` (dict), `"disease_conf"`, `"severity_pct"`, `"severity_grade"` (`0–5`), `"health_status"` (`"accepted"|"uncertain"`), `"health_reason"` (if uncertain), `"cache_age_frames"`.

### 2.4 New Registries (`leafbot/core/registry.py`)
Reuse `Registry[T]` identically alongside existing `SOURCES`, `PREPROCESSORS`, `ROIS`, `DETECTORS`, `TRACKERS`, `SINKS`:

| Registry Constant | Stage Key | Built-in / Planned Plugin Names |
| --- | --- | --- |
| `DETECTORS` *(existing)* | `"detector"` | Existing + **`openvino`** (new in I1: OpenVINO FP32/INT8 for YOLO26n/YOLO11n), `onnx` (enhanced with `sess_options` thread pinning & static INT8) |
| `PREPROCESSORS` *(existing)* | `"preprocess"` | Existing + **`preset`** (`none`, `light`, `full`, `auto`) |
| `CLASSIFIERS` *(new)* | `"classifier"` | **`none`**, **`timm_species`** (`ConvNeXt-Atto`, `MobileNetV4-Conv-Small`, `MobileNetV3-Small` ONNX/PyTorch + OOD gate), **`bioclip`** (Day-1 zero-shot baseline), **`dummy_classifier`** (testing) |
| `SEGMENTERS` *(new)* | `"segmenter"` | **`none`**, **`sam2_image`** (`sam2.1_hiera_tiny` / `small`, single-frame image predictor only — VOS memory bank disabled), **`hq_sam`** (`Light HQ-SAM`), **`efficient_sam`** (`EfficientSAM-Ti`), **`classical_grabcut`** (sanity baseline), **`dummy_segmenter`** (testing) |
| `HEALTH` *(new)* | `"health"` | **`none`**, **`composite_health`** (composes `DiseaseClassifier` [`timm_multilabel`] + `SeverityEstimator` [`color_lab_hsv`, `smp_unet`, `ordinal_head`]), **`dummy_health`** (testing) |

---

## 3. UML Class Diagram & L4 Frame Sequence Diagram

### 3.1 UML Class Diagram (Core & v2 Plugins)

```mermaid
classDiagram
    class Pipeline {
        +cfg: PipelineConfig
        +preprocessor: Preprocessor
        +detector: Detector
        +tracker: Tracker
        +heavy_worker: HeavyStageWorker
        +cache: TrackResultCache
        +process_frame(frame: Frame) FrameResult
        +close() void
    }

    class PipelineConfig {
        +level: Literal["L1","L2","L3","L4"]
        +preprocess: PreprocessConfig
        +detector: DetectorConfig
        +tracker: TrackerConfig
        +classifier: ClassifierConfig
        +segmenter: SegmenterConfig
        +health: HealthConfig
        +schedule: HeavyScheduleConfig
        +validate_dependencies() PipelineConfig
    }

    class HeavyStageWorker {
        -classifier: LeafClassifier
        -segmenter: LeafSegmenter
        -health: HealthAssessor
        -cache: TrackResultCache
        -queue: Queue
        +submit_if_due(frame, detections) bool
        +attach_cached(detections, frame_id) list
        +shutdown() void
    }

    class TrackResultCache {
        +max_entries: int
        +ttl_frames: int
        +get(track_id: int, frame_id: int) CachedLeafV2
        +put(track_id: int, result: CachedLeafV2) void
        +evict_stale(frame_id: int) void
    }

    class Detector {
        <<Protocol>>
        +name: str
        +load(cfg) void
        +detect(frames) list
    }

    class OpenVinoDetector {
        +name: str
        +imgsz: int
        +num_threads: int
        +detect(frames) list
    }

    class LeafClassifier {
        <<Protocol>>
        +name: str
        +classify(crops_bgr) list
    }

    class TimmSpeciesClassifier {
        +calibrator: TemperatureCalibrator
        +ood_gate: EnergyCosineOodGate
        +classify(crops_bgr) list
    }

    class LeafSegmenter {
        <<Protocol>>
        +name: str
        +segment(frame_bgr, boxes) list
    }

    class Sam2ImageSegmenter {
        +single_frame_only: bool
        +segment(frame_bgr, boxes) list
    }

    class HealthAssessor {
        <<Protocol>>
        +name: str
        +assess(frame_bgr, boxes, masks) list
    }

    class CompositeHealthAssessor {
        -disease_cls: DiseaseClassifier
        -sev_est: SeverityEstimator
        +assess(frame_bgr, boxes, masks) list
    }

    class DiseaseClassifier {
        <<Protocol>>
        +predict(crops, masks) list
    }

    class SeverityEstimator {
        <<Protocol>>
        +estimate(crops, masks, diseases) list
    }

    Pipeline *-- PipelineConfig
    Pipeline o-- Detector
    Pipeline o-- HeavyStageWorker
    HeavyStageWorker *-- TrackResultCache
    HeavyStageWorker o-- LeafClassifier
    HeavyStageWorker o-- LeafSegmenter
    HeavyStageWorker o-- HealthAssessor
    Detector <|.. OpenVinoDetector
    LeafClassifier <|.. TimmSpeciesClassifier
    LeafSegmenter <|.. Sam2ImageSegmenter
    HealthAssessor <|.. CompositeHealthAssessor
    CompositeHealthAssessor o-- DiseaseClassifier
    CompositeHealthAssessor o-- SeverityEstimator
```

### 3.2 Sequence Diagram — One Frame at `L4` (Async Live Mode)

```mermaid
sequenceDiagram
    autonumber
    participant Src as FrameSource
    participant Pipe as Pipeline (Main Thread / CPU)
    participant Det as OpenVinoDetector (CPU INT8)
    participant Trk as ByteTrackTracker
    participant Cache as TrackResultCache
    participant Wkr as HeavyStageWorker (GPU FP16 Thread)
    participant Sink as Jsonl/Overlay/WS Sinks

    Src->>Pipe: Frame (640x480 BGR)
    Pipe->>Pipe: Stage 0 Preprocess preset (auto/light/none) + quality stats
    Pipe->>Det: detect([frame]) [<= 40 ms target]
    Det-->>Pipe: raw leaf boxes
    Pipe->>Trk: update(detections, frame)
    Trk-->>Pipe: tracked detections with track_id
    Pipe->>Pipe: apply_confidence_and_reject (L1 calibrated)
    Pipe->>Cache: lookup(track_id, frame_id)
    Cache-->>Pipe: cached L2/L3/L4 attributes (if fresh)
    alt new track_id OR frame_id % heavy_every_n == 0
        Pipe-->>Wkr: non-blocking submit_latest(frame.copy(), due_detections)
        Note over Wkr: Runs asynchronously on RTX 3050 Ti (FP16)
        Wkr->>Wkr: Stage 2 LeafClassifier (coffee/other/uncertain)
        Wkr->>Wkr: Filter to species == "coffee" (max_leaves_per_frame)
        Wkr->>Wkr: Stage 3 LeafSegmenter (1 encode + batch box decode)
        Wkr->>Wkr: Stage 4 HealthAssessor (4a multi-label + 4b lesion seg & ordinal)
        Wkr->>Cache: put(track_id, CachedLeafV2)
    end
    Pipe->>Sink: write(FrameResult schema v2) [main loop stays >= 25 FPS]
```

*(In `mode: "sync"` — used for single-image upload `/api/infer/image`, offline evaluation, and deterministic unit tests — `Pipeline` invokes `HeavyStageWorker.run_sync(...)` inline so every returned frame has fresh L2–L4 outputs with zero cache lag.)*

---

## 4. Scheduling, Device Placement & 4 GB VRAM Budget

### 4.1 Heavy-Stage Scheduling & Cache (`HeavyScheduleConfig`)
- **Config fields (`StrictConfig`):**
  - `mode: Literal["sync", "async"] = "async"` (automatically forced `"sync"` when `PipelineConfig.mode == "sync"` or single-image inference).
  - `every_n_frames: int = Field(default=10, ge=1)` — re-evaluates tracked leaves every $N$ frames (at 25 FPS, `N=10` = 2.5 Hz heavy refresh).
  - `trigger_on_new_track: bool = True` — immediately schedules newly confirmed tracks (`track.hits >= min_track_hits`, default `2`) so a newly appearing leaf gets classified/diagnosed within ~100–250 ms.
  - `max_leaves_per_job: int = Field(default=5, ge=1)` — bounds per-keyframe Stage 2–4 work using top-K priority (reusing `leafbot/crops/selector.py` score/area ranking + uncached tracks prioritized first).
  - `cache_ttl_frames: int = Field(default=60, ge=1)` and `cache_max_entries: int = Field(default=128, ge=1)` — prevents stale diagnoses and bounds RAM.
  - `stale_box_iou_reset: float = Field(default=0.3, ge=0.0, le=1.0)` — invalidates a cached mask if a track's bounding box shifts by IoU `< 0.3` (or rescales polygon/box offset on small motion).
- **Queue semantics:** Single-slot latest-wins queue (`maxsize=1`, drop older unstarted request when a newer keyframe arrives) + single GPU worker thread → **zero GPU memory multiplication, zero unbounded RAM growth, and L1 main loop never blocks**.

### 4.2 Device Placement & 4 GB VRAM Budget (RTX 3050 Ti)

| Stage | Primary Device & Runtime | Precision | Fallback Device | Est. Weights Disk | Est. Peak GPU VRAM (`to measure`) |
| --- | --- | --- | --- | ---: | ---: |
| **L1 Detect** (`YOLO26n` / `YOLO11n`) | **CPU** (i7-11800H, OpenVINO `LATENCY`, 4–6 physical threads, HT off) | INT8 (Accuracy-Aware NNCF) | CPU ORT Static INT8 `QOperator` / OV FP32 | ~3.3 MB IR | **0 MB** *(strictly CPU)* |
| **L2 Classify** (`ConvNeXt-Atto` / `MobileNetV4-Conv-Small`) | **GPU** (PyTorch/ORT CUDA) | FP16 | CPU (ORT FP32/INT8) | ~15 MB | ~50–120 MB |
| **L3 Segment** (`sam2.1_hiera_tiny` **single-frame image predictor only**, no VOS memory bank) | **GPU** (PyTorch CUDA) | FP16 (`autocast`) | CPU (`EfficientSAM-Ti` / `Light HQ-SAM`) | ~150 MB *(or ~40 MB HQ/EffSAM)* | ~250–500 MB |
| **L4a Disease** (`EfficientNet-B0` / `ConvNeXt-Tiny`, multi-label) | **GPU** (PyTorch CUDA) | FP16 | CPU (ORT) | ~21–100 MB | ~100–300 MB |
| **L4b Severity** (`smp.Unet(efficientnet-b0)` + ordinal head) | **GPU** (PyTorch CUDA) | FP16 | CPU (`color_lab_hsv` fallback: 0 VRAM) | ~25 MB | ~150–300 MB |
| **CUDA Context + Workspace + Activations (`batch <= 5`)** | RTX 3050 Ti | FP16 | — | — | ~500–700 MB |
| **Total Co-Resident Peak at `L4`** | **CPU (L1) + GPU (L2–L4)** | — | Full CPU mode (`cpu_only=True`) | ~215–300 MB | **~1.1–1.9 GB est.** (`< 3.5 GB` hard ceiling, `to measure`) |

**VRAM Guardrails:**
1. **`sam2.1_hiera_tiny` MUST disable VOS video memory bank** (use `SAM2ImagePredictor`, never `SAM2VideoPredictor`, which otherwise grows to 1.0–2.5 GB).
2. All L2–L4 forward passes run under `torch.inference_mode()` + `torch.amp.autocast("cuda", dtype=torch.float16)` with hard batch cap `max_leaves_per_job <= 5`.
3. **Dynamic level unloading:** Switching from `L4` down to `L1`/`L2` unloads inactive stage models and calls `gc.collect()` + `torch.cuda.empty_cache()` (matching `leafbot/web/services/pipeline_service.py`).
4. **Automatic CPU fallback:** If `torch.cuda.is_available()` is False, `cpu_only=True`, or CUDA OOM occurs, heavy stages fall back cleanly to CPU (`HeavyStageWorker` runs at lower refresh rate `every_n_frames`, L1 stays uninterrupted).

---

## 5. `uncertain` / `other` Gating & Calibration Policy

Every stage emits an explicit status so low-confidence inputs NEVER trigger a silent guess (`general-pipeline.md`: *"Low confidence at any stage marks the leaf `uncertain` instead of guessing"*).

| Stage | Calibration / Gate Mechanism | Trigger Condition | Emitted Status & Downstream Behavior |
| --- | --- | --- | --- |
| **Stage 0 (Frame)** | Existing `evaluate_frame_rejection` (`leafbot/confidence/reject.py`) | `CAMERA_BLOCKED`, `BLURRY_FRAME`, `OVEREXPOSED`, `UNDEREXPOSED` | `frame_status = "rejected"`; skip L2–L4 |
| **Stage 1 (L1)** | Existing `TemperatureCalibrator` / `IsotonicCalibrator` + `RejectPolicy` | `score_cal < accept_threshold` (`0.55`), `TRUNCATED`, or `UNSTABLE_TRACK` | `det.status = "rejected"`; skip L2–L4 |
| **Stage 2 (L2)** | **Background-neutralized leaf crop** (leaf mask/cutout filled with neutral `RGB(114,114,114)` or field-matched box crop, preventing plain-background shortcuts — see Section 6.2) + **Temperature Scaling** (`leafbot/confidence/calibrate.py` fit on val split only) + **OOD Gate**: Energy score $E(x; T) = -T \log \sum_i \exp(f_i(x)/T)$ AND/OR cosine similarity to `coffee` penultimate-layer prototype(s) | (a) `p_coffee < tau_other` OR `ood_score > tau_ood_reject` → **`species = "other"`**;<br>(b) `tau_other <= p_coffee < tau_coffee` OR `tau_ood_warn < ood_score <= tau_ood_reject` → **`species = "uncertain"`** | **`other`**: stops immediately after L2.<br>**`uncertain`**: stops after L2 (`species_status="uncertain"`, `reason="LOW_SPECIES_CONF"` or `"OOD_SUSPECT"`).<br>Only **`species == "coffee"`** proceeds to L3! |
| **Stage 3 (L3)** | SAM predicted IoU (`mask_quality`) + area sanity ratio (`mask_area / box_area`) + border-clip check | `mask_quality < min_mask_quality` (`0.65`) OR `leaf_area_px < min_leaf_area_px` (`400` px) OR `mask_area / box_area < 0.15` or `> 0.98` | `mask_result.status = "uncertain"` (`reason="LOW_MASK_QUALITY"` / `"MASK_AREA_SANITY"`); **skip L4** (prevent corrupted `leaf_area_px` denominator from skewing severity!) |
| **Stage 4a (Disease)** | **Per-class Temperature Scaling** (6 independent temperatures fit on val split for multi-label BCE) + hysteresis band `[tau_low, tau_high]` per class | Any class probability falls inside `[tau_low, tau_high]`, OR all 6 classes (including `healthy`) fall below `tau_low` | `disease.status = "uncertain"` (`reason="AMBIGUOUS_DISEASE_PROB"`) |
| **Stage 4b (Severity)** | **Glare mask** (`V > 0.95 & S < 0.15` inside HSV excluded from lesion numerator) + **Track-A vs Track-B concordance check** (`|grade(pixel_pct) - ordinal_grade|`) | `glare_frac > max_glare_frac` (`0.25`) OR `|grade_A - grade_B| >= 2` grades | `severity.status = "uncertain"` (`reason="EXCESSIVE_GLARE"` / `"SEVERITY_TRACK_DISAGREEMENT"`); final `health_status = "uncertain"` if either 4a or 4b is uncertain |

**L2 Background-Shortcut Guard (Inference & OOD Evaluation):** Because lab coffee datasets (`bracol`, `coleaf`) have plain white backgrounds while public `other` sets (`deepweeds`, `plantdoc`, `blackgram`) have field backgrounds — and OOD `citrus_lemon` v4 is also white-background cutouts — Stage 2 MUST NOT rely on background texture or color. At inference, L2 operates on tight leaf box crops with consistent background neutralization (fixed neutral `RGB(114,114,114)` fill when a foreground mask/cutout is available, and trained with randomized field/neutral backgrounds so plain white backgrounds carry zero class signal). All L2 validation and OOD reports break out metrics **per source** and include a **background-swapped invariance check** (`AC-L2-07`).

---

## 6. Training Design per Trainable Module (R2 Datasets & Leakage-Safe Splits)

All datasets live read-only under `<datasets_v2>\` and `<colab_datasets>\`. Training data loaders stream from raw zips/manifests into canonical group-split indices stored under `<artifact_root>/data_v2/<stage>/splits.json`.

### 6.1 Universal Anti-Leakage Rules
1. **Mandatory pre-split deduplication:**
   - **JMuBEN + JMuBEN2:** MUST use **D4 dihedral (8-symmetry) canonical pHash** ($h \le 6$) keeping **1 representative per cluster** (`1,004` unique leaves out of `58,549` raw files — eliminating the `98.29%` duplicate trap discovered in R2!). Corrupt `Healthy/2 (691).jpg` excluded.
   - **RoCoLe:** Group by connected components of **`C{x}P{y}` plant prefix $\cup$ pHash cluster ($h \le 6$)** (eliminates all 67 cross-plant exact byte duplicates and keeps abaxial `E` / adaxial `H` views in the same split).
   - **CoLeaf-DB:** Deduplicate all 33 exact SHA-256 duplicates (removing the 7 cross-class duplicates) + group by pHash ($h \le 6$).
   - **BRACOT:** Group by **capture date** (`20191208` → train/val pool, `20190831` → strictly held-out OOD field test; automatically removes the `20190831_164920/21` burst cross-split leak).
   - **DeepWeeds:** Group by the **60 `YYYYMMDD` capture dates** $\cup$ pHash ($h \le 6$).
   - **BRACOL (L4a + L4b shared split):** Group by pHash cluster ($h \le 6$) over the `1,747` leaf IDs; the `500` segmentation masks (`100%` subset of the `1,747` leaf IDs) inherit the **exact same train/val split assignment** so no leaf appears in L4a train and L4b val (or vice versa).
2. **Strict validation/test augmentation ban:** **ZERO geometric or photometric augmentation on val, calibration, or test splits** (deterministic resize + normalize + EXIF correction only).
3. **Locked cross-domain test sets:** `paper_clr_cv` (100 field masks/leaves), `citrus_lemon` (1,959), `cocoa_swolset` (`Leaves/` when provided), and `bracot` `20190831` session are **NEVER touched during training or hyperparameter tuning**.

### 6.2 Per-Stage Training Specification

| Module | Model(s) | Training / Val Data (from R2) | Augmentation Policy (Train Only) | Loss, Optimizer & Metrics |
| --- | --- | --- | --- | --- |
| **L1 Detect (Optimization)** | Existing S1/S2 `YOLO26n` (640/512/416) & `YOLO11n` weights | Existing `wsl_v2` (503 val images for OpenVINO NNCF Accuracy-Aware INT8 calibration subset — ~200–300 train images for PTQ calibration, 503 val strictly for eval) | None (PTQ calibration uses clean resize/letterbox) | NNCF Accuracy-Aware PTQ (`max_drop <= 0.015` on val `mAP@0.5`); no retraining unless INT8 drop `> 0.02` (then short QAT) |
| **L2 Classify (`coffee` vs `other`)** | Primary: `ConvNeXt-Atto` (~3.7M); Co-candidate: `MobileNetV4-Conv-Small` (~3.8M); Zero-shot ref: `BioCLIP v1` | **Train/Val (80/20 group split):** `coffee` = **field** (`rocole` 1,467 + `bracot` `20191208` ~970 crops) + **lab** (`bracol` 1,627 + `coleaf` 973), **sampled so field coffee (`rocole` + `bracot`) is `>= 50%` of positive coffee samples per epoch** (preventing 2,600 plain-background lab images from dominating); `other` = `deepweeds` (17,397, balanced sampling per epoch) + `plantdoc` (2,593) + `blackgram` (587). **OOD Test:** `bracot` `20190831`, `paper_clr_cv`, `citrus_lemon` (background-neutralized/swapped), `cocoa_swolset` | **Mandatory background removal / randomization (anti-shortcut):** Use GT leaf polygons/masks (`rocole`, `bracot`, `bracol` seg) to strip backgrounds and paste leaves onto random field backgrounds (`deepweeds` negative/soil/canopy patches) or fixed neutral fill `RGB(114,114,114)`; for unmasked lab crops (`bracol` rest, `coleaf`), strip white paper/lightbox via HSV/Lab foreground mask and paste onto random field backgrounds or fixed neutral fill; for unmasked `other` crops (`plantdoc`, `blackgram`, `deepweeds`), apply random fixed-color fill / synthetic plain borders (`p=0.25`) so plain backgrounds occur on both classes. Plus random resized crop (`0.7–1.0`), H/V flip, ±30° rotation, ColorJitter, shadow/glare, Gaussian blur. **Zero aug on val/test** (except deterministic background-swap invariance eval copy). | Binary BCE / 2-class CE with label smoothing `0.05` + **source-stratified sampler (`field_coffee >= 50%` of positives)**; AdamW (`lr=3e-4`, cosine decay, 25 epochs, FP16); post-hoc Temp Scaling + Energy/Cosine prototype fit on val; **metrics reported overall AND per source** (`rocole`, `bracot`, `bracol`, `coleaf`, `deepweeds`, `plantdoc`, `blackgram`) + background-swapped val invariance (`AC-L2-07`), ECE, OOD `FPR@95TPR` & AUROC |
| **L3 Segment** | `sam2.1_hiera_tiny` (single-frame), `Light HQ-SAM`, `EfficientSAM-Ti` | **Zero-shot only** (no training in v2). Eval on `bracot` (1,662 polygons), `rocole` (1,560 polygons), `bracol` seg (500 masks) | None | Eval metrics: Mask IoU, Boundary IoU, relative area error `\|pred - gt\| / gt`, latency, peak VRAM |
| **L4a Disease (6-class multi-label)** | Primary: `EfficientNet-B0` (~5.3M) & `ConvNeXt-Tiny` (~28.6M) on **Stage-3-masked leaves** | **Train/Val (80/20 group split):** `bracol` (1,627 pHash-unique, synced leaf-ID split) + D4-deduped `jmuben/2` (1,004, sample weight `0.5` for `128×128` ROI crops) + `rocole` (1,467) + `coleaf` (973 abiotic all-zero controls). **Cross-domain test:** `paper_clr_cv` (100), held-out `rocole` & `bracol` groups | Stage-3 background masking (black/mean/random-field-patch background to close lab→field gap!), H/V flip, ±180° rotation, scale `0.8–1.1`, strong ColorJitter + shadow/glare + motion/Gaussian blur + CutMix/MixUp disabled when masks change severity | **Partial-label masked `BCEWithLogitsLoss`** with per-class `pos_weight`: loss mask $m_{i,c} \in \{0,1\}$ masks out unannotated classes (BRACOL/JMuBEN: mask `red_spider_mite`; RoCoLe: mask `{leaf_miner, phoma, cercospora}`; CoLeaf: all 6 infectious bits = `0` with `m=1`). AdamW (`lr=3e-4`, cosine, 35 epochs, FP16). Metrics: per-class F1, macro-F1, mAP, per-class ECE |
| **L4b Severity (Track-A Lesion Seg + Track-B Ordinal)** | Track-A: `smp.Unet(efficientnet-b0)` (MIT); Track-B: auxiliary ordinal head on L4a backbone (Esgario MIT pattern); Day-1 baseline: CIE Lab + HSV + ExG | **Track-A Train/Val (80/20 synced BRACOL leaf-ID split):** `bracol` 500 3-class masks (~400 train / ~100 val). **Track-A Field Test (zero training exposure):** `paper_clr_cv` (100 gold-standard masks). **Track-B Train/Val:** `bracol` (1,747 CSV `0–4`) + `rocole` (1,560, interval loss on `L2 ∈ {2,3}`) + `coleaf` (973 grade `0`) | Same field-shift photometrics (shadow, glare, color jitter, blur) + H/V flip + ±180° rotation + scale `0.8–1.2` applied identically to image & mask; zero aug on val/test | **Track-A:** `0.5 * DiceLoss + 0.5 * FocalLoss` restricted inside leaf mask; AdamW (`lr=3e-4`, 50 epochs, FP16). **Track-B:** CORAL / cumulative ordinal BCE (supports interval-censored RoCoLe `L2`). Metrics: Lesion Dice/mIoU, continuous MAE/RMSE/Lin's CCC, ordinal `0–5` QWK |

---

## 7. Resource-Aware Laptop Training Queue (`leafbot/train/`)

Because this laptop (`i7-11800H`, RTX 3050 Ti 4 GB, 16 GB RAM) is simultaneously a work PC, `leafbot/train/queue.py` is extended with a **`ResourceGuard`**, **`QueueFileLock`**, and **`AdaptiveBatchManager`** while reusing the existing `RunStateStore`, `HeartbeatThread`, `CheckpointSyncer`, and `leafbot/train/progress.py`.

### 7.1 Guards & Preemption State Machine

| Guard | Measurement Source | Pause / Block Threshold | Resume Threshold | Action |
| --- | --- | --- | --- | --- |
| **Single-Job Lock** | OS file lock `<artifact_root>/queue/queue.lock` (`msvcrt` on Win / `fcntl` on Linux + PID) | Another queue process holds lock | Lock released | Refuse concurrent start cleanly (exit non-zero with owner PID) |
| **GPU Temperature** | `nvidia-smi` (`collect_gpu_stats().temp_c`) | **`>= 83 °C`** | **`<= 75 °C`** (hysteresis) | Set `trainer.stop_after_current_epoch` (or pause between epochs), save `last.pt`, transition status to `"paused_thermal"`, sleep 30 s polling until `<= 75 °C`, then resume from `last.pt` |
| **Free Host RAM** | `get_free_ram_gb()` / `collect_host_ram()` | **`< 1.2 GiB`** pre-run or **`< 0.8 GiB`** mid-run | **`>= 1.8 GiB`** | Pause cleanly at epoch boundary, transition to `"paused_ram"`, poll every 30 s (max wait configurable) |
| **Free GPU VRAM** | `torch.cuda.mem_get_info()` / `nvidia-smi` | **`< 1.0 GiB`** free pre-run (e.g., user opened GPU app) | **`>= 1.8 GiB`** free | Transition to `"paused_vram"` before launching job; never crash an existing work app |
| **Host CPU Load** | `os.getloadavg()` / `psutil.cpu_percent(interval=1)` | **`>= 85%`** sustained 30 s pre-run | **`<= 65%`** | Clamp `workers = 0` or `1` and `torch.set_num_threads(4)` (leave >= 4 physical cores for work PC responsiveness) |
| **Free Disk Space** | `shutil.disk_usage(artifact_root)` | **`< 3.0 GiB`** free | **`>= 5.0 GiB`** | Refuse new run (`paused_disk`), prune old `epoch_*.pt` snapshots keeping `last.pt` + `best.pt` |
| **Manual Control File** | `<artifact_root>/queue/PAUSE` or `STOP` | File present | File removed | Cleanly stop at epoch boundary (`status="interrupted"`), keeping `last.pt` resumable |

### 7.2 Auto Batch/Worker Sizing, OOM Recovery & `progress.py` Integration
- **Auto batch/worker sizing (`AdaptiveBatchManager`):** Starts from conservative 4 GB VRAM defaults (e.g. `batch=16` for `ConvNeXt-Atto @ 224`, `batch=8` for `EfficientNet-B0 @ 384`, `batch=4` for `smp.Unet @ 512`, `workers=2` if free RAM `>= 3 GiB` else `0`, `amp=True` FP16 mandatory). On `torch.cuda.OutOfMemoryError`, frees cache (`del`, `gc.collect()`, `torch.cuda.empty_cache()`), halves `batch` (preserving effective batch size via `grad_accum_steps *= 2`), logs adjustment to `run.json`, and retries down to `batch=1`.
- **Clean Resume (`last.pt`):** Every trainable v2 trainer (`timm_species`, `timm_multilabel`, `smp_unet`) writes `checkpoints/last.pt` (model, optimizer, scheduler, scaler, epoch, best metric, RNG state) + `checkpoints/best.pt` + `results.csv` atomically via `CheckpointSyncer` after every epoch, so pausing for `>= 83 °C`, low RAM, or user `Ctrl+C` loses at most 1 epoch.
- **Progress Tracker Integration (`leafbot/train/progress.py`):**
  - Extend `RunStatus` / `RunTrackerStatus` with `"paused"` (plus `pause_reason: "thermal"|"ram"|"vram"|"disk"|"manual"` in `status.json`) so `progress.json`, `progress.md`, `progress.html`, and `herdr` alerts display active guard pauses transparently without falsely flagging them as `"stale"` or `"failed"`.
  - Add a new `TRAINERS` entry per v2 task (`"species_cls"`, `"disease_cls"`, `"lesion_seg"`) writing the same `results.csv` + `status.json` contract that `progress.py` already parses!

---

## 8. Proposed File & Package Layout

```text
leafbot/
  core/
    types.py              # + LeafClassifier/LeafSegmenter/HealthAssessor Protocols & v2 result dataclasses
    registry.py           # + CLASSIFIERS, SEGMENTERS, HEALTH registries + new builtins
    config.py             # + level (L1..L4), classifier/segmenter/health/schedule configs + dependency validator
    pipeline.py           # + HeavyStageWorker integration (strictly bypassed when level == "L1")
    scheduler.py          # NEW: TrackResultCache + HeavyStageWorker (async single-worker + sync fallback)
  preprocess/
    presets.py            # NEW: PresetPreprocessConfig / PresetPreprocessor (none/light/full/auto)
  detectors/
    openvino_det.py       # NEW (I1): OpenVINO FP32/INT8 detector plugin (4-6 threads, LATENCY hint)
    onnx_det.py           # ENHANCED (I1): SessionOptions thread pinning + static INT8 QOperator support
  classifiers/            # NEW (I2): Stage 2 coffee/other
    __init__.py
    timm_species.py       # ConvNeXt-Atto / MobileNetV4-Conv-Small + Temp Scaling + Energy/Cosine OOD
    bioclip.py            # Zero-shot BioCLIP v1 baseline
    dummy.py
  segmenters/             # NEW (I3): Stage 3 leaf instance segmentation from box
    __init__.py
    sam2_image.py         # sam2.1_hiera_tiny / small (single-frame SAM2ImagePredictor only)
    hq_sam.py             # Light HQ-SAM
    efficient_sam.py      # EfficientSAM-Ti
    classical_grabcut.py  # Sanity baseline
    dummy.py
  health/                 # NEW (I4): Stage 4 disease + severity
    __init__.py
    composite.py          # CompositeHealthAssessor (orchestrates 4a + 4b + glare & uncertainty gating)
    disease_timm.py       # Multi-label BCE (6 classes, masked leaves, per-class temp scaling)
    severity_color.py     # Day-1 CIE Lab + HSV + ExG baseline inside Stage 3 mask
    severity_unet.py      # Track-A smp.Unet(efficientnet-b0) + Track-B ordinal cross-check
    scales.py             # Unified 0-5 severity grade mapping & concordance checks
    dummy.py
  data/
    audit.py              # EXISTING (R2)
    v2_splits.py          # NEW (I2/I4): Leakage-safe group splits (D4-JMuBEN, RoCoLe C*P* U pHash, synced BRACOL)
    v2_loaders.py         # NEW (I2/I4): Streaming zip/dir PyTorch Datasets + train-only field-shift augmentations
  train/
    resource_guard.py     # NEW (I4): RAM / VRAM / temp (>=83 C) / CPU / disk guards + OS QueueFileLock
    queue.py              # ENHANCED (I4): ResourceGuard polling, pause/resume from last.pt, AdaptiveBatchManager
    progress.py           # ENHANCED (I4): paused_* status rendering in progress.{json,md,html}
    v2_trainers.py        # NEW (I2/I4): species_cls, disease_cls (masked BCE), lesion_seg (Dice+Focal)
  sinks/
    jsonl.py              # ENHANCED (I5): schema v1 unchanged at L1; schema v2 superset at L2-L4
    overlay.py            # ENHANCED (I5): optional species badges, semi-transparent masks, disease/severity labels
  web/                    # ENHANCED (I5): see Section 10
configs/
  pipeline/
    v2_l1_cpu_fast.yaml   # NEW (I1)
    v2_l2_coffee.yaml     # NEW (I2)
    v2_l4_full.yaml       # NEW (I5)
```

---

## 9. Concrete Config Examples (`L1`, `L2`, `L4`)

### 9.1 `L1` — Fast CPU Detection (`configs/pipeline/v2_l1_cpu_fast.yaml`)
```yaml
level: L1
mode: realtime
source:
  type: camera
  device: 0
  width: 640
  height: 480
preprocess:
  method: preset
  preset: none
roi:
  type: full
detector:
  type: openvino
  weights: models/yolo26n_512_ov_int8/model.xml
  imgsz: 512
  conf: 0.25
  iou: 0.65
  device: CPU
  num_threads: 6
  performance_hint: LATENCY
postprocess:
  min_box_px: 24
  nms_iou: 0.6
tracker:
  type: bytetrack
  enabled: true
confidence:
  calibrator: models/yolo26n_512_ov_int8/calibrator.json
  accept_threshold: 0.55
crops:
  max_per_frame: 5
  pad: 0.1
sinks:
  - type: jsonl
    path: runs/l1_live
    filename: results.jsonl
  - type: overlay
    show: false
```

### 9.2 `L2` — Detection + `coffee`/`other` Species Gate (`configs/pipeline/v2_l2_coffee.yaml`)
```yaml
level: L2
mode: realtime
source:
  type: camera
  device: 0
  width: 640
  height: 480
preprocess:
  method: preset
  preset: auto
roi:
  type: full
detector:
  type: openvino
  weights: models/yolo26n_512_ov_int8/model.xml
  imgsz: 512
  conf: 0.25
  device: CPU
  num_threads: 6
tracker:
  type: bytetrack
  enabled: true
confidence:
  calibrator: models/yolo26n_512_ov_int8/calibrator.json
  accept_threshold: 0.55
classifier:
  type: timm_species
  backbone: convnext_atto
  weights: models/l2_convnext_atto_v1/model.pt
  calibrator: models/l2_convnext_atto_v1/calibrator.json
  ood_prototypes: models/l2_convnext_atto_v1/prototypes.npz
  device: cuda:0
  half: true
  tau_coffee: 0.70
  tau_other: 0.30
  ood_energy_max: -2.5
schedule:
  mode: async
  every_n_frames: 10
  trigger_on_new_track: true
  max_leaves_per_job: 5
  cache_ttl_frames: 60
sinks:
  - type: jsonl
    path: runs/l2_live
    filename: results.jsonl
  - type: overlay
    show: false
```

### 9.3 `L4` — Full Coffee Leaf Health & Severity Pipeline (`configs/pipeline/v2_l4_full.yaml`)
```yaml
level: L4
mode: realtime
source:
  type: camera
  device: 0
  width: 640
  height: 480
preprocess:
  method: preset
  preset: auto
roi:
  type: full
detector:
  type: openvino
  weights: models/yolo26n_512_ov_int8/model.xml
  imgsz: 512
  conf: 0.25
  device: CPU
  num_threads: 6
tracker:
  type: bytetrack
  enabled: true
confidence:
  calibrator: models/yolo26n_512_ov_int8/calibrator.json
  accept_threshold: 0.55
classifier:
  type: timm_species
  backbone: convnext_atto
  weights: models/l2_convnext_atto_v1/model.pt
  calibrator: models/l2_convnext_atto_v1/calibrator.json
  ood_prototypes: models/l2_convnext_atto_v1/prototypes.npz
  device: cuda:0
  half: true
  tau_coffee: 0.70
  tau_other: 0.30
segmenter:
  type: sam2_image
  variant: sam2.1_hiera_tiny
  weights: models/l3_sam2_1_tiny/sam2.1_hiera_tiny.pt
  device: cuda:0
  half: true
  single_frame_only: true
  min_mask_quality: 0.65
  min_leaf_area_px: 400
health:
  type: composite_health
  device: cuda:0
  half: true
  disease:
    type: timm_multilabel
    backbone: efficientnet_b0
    weights: models/l4a_effnet_b0_v1/model.pt
    calibrator: models/l4a_effnet_b0_v1/calibrator.json
    classes: [healthy, rust, leaf_miner, cercospora, phoma, red_spider_mite]
    tau_low: 0.35
    tau_high: 0.60
  severity:
    type: smp_unet
    encoder: efficientnet-b0
    weights: models/l4b_unet_effb0_v1/model.pt
    ordinal_head_weights: models/l4a_effnet_b0_v1/model.pt
    glare_v_min: 0.95
    glare_s_max: 0.15
    max_glare_frac: 0.25
    max_track_grade_diff: 1
schedule:
  mode: async
  every_n_frames: 10
  trigger_on_new_track: true
  max_leaves_per_job: 5
  cache_ttl_frames: 60
  stale_box_iou_reset: 0.3
sinks:
  - type: jsonl
    path: runs/l4_live
    filename: results.jsonl
  - type: overlay
    show: false
```

---

## 10. Web Demo Changes (`leafbot/web/`)

Minimal, backward-compatible updates to the existing FastAPI + vanilla JS web demo:
1. **`GET /api/configs` (`leafbot/web/api/routes.py`):**
   - Return `levels: ["L1", "L2", "L3", "L4"]`, `preprocess_presets: ["none", "light", "full", "auto"]`, and new plugin lists `plugins.classifiers`, `plugins.segmenters`, `plugins.health`, plus per-stage eligible model lists from `registry/models.yaml` (keyed by stage: `detect`, `classify`, `segment`, `health`).
2. **`PipelineService` (`leafbot/web/services/pipeline_service.py`):**
   - Accept `level` (`L1..L4`), `preprocess_preset`, and optional per-stage model IDs (`classifier_id`, `segmenter_id`, `health_id`) in `overrides`.
   - Enforce `self._cpu_only` across all stages (when CPU-only demo mode is pinned, L2–L4 also pin CPU or disable GPU `autocast`).
   - Unload inactive stages cleanly when switching down from `L4` to `L1` (staying inside 4 GB VRAM).
3. **Inference & Live Payloads (`/api/infer/image`, `/api/live/start`, `WS /ws/live`):**
   - `frame_result_to_record(result)` returns `schema: 1` at `L1` and `schema: 2` at `L2–L4` (keeping all v1 keys intact so existing JS/clients don't break!).
   - `POST /api/live/start` accepts `level` and `heavy_every_n` inside `overrides`.
4. **Server-Side Overlay (`leafbot/sinks/overlay.py`):**
   - `L1`: unchanged green/orange boxes + `#id`, `conf`, `[reason]`.
   - `L2`: color-code `coffee` (green), `other` (gray, dimmed), `uncertain` (amber) with species badge.
   - `L3`: blend semi-transparent leaf mask contour/fill on `coffee` leaves.
   - `L4`: annotate top active disease(s), `severity_pct%` (`G0–G5`), and amber badge if `health_status == "uncertain"`.
5. **Frontend Controls & Leaf Table (`leafbot/web/static/common.js`, `templates/{live,image,video,compare}.html`):**
   - Add **Depth Level selector (`L1` / `L2` / `L3` / `L4`)** and **Preprocess Preset selector (`none` / `light` / `full` / `auto` / custom)** plus collapsible per-stage model dropdowns (shown only when `level >= Lk`).
   - Update `LeafbotUI.renderLeafRows` to replace the unused `Side` column with conditional v2 columns: `Species (Conf)` (`L2+`), `Mask Area / Qual` (`L3+`), `Disease` & `Severity (% / G0–5)` (`L4`), and `Health Status` badge.
   - Display per-stage `timings_ms` breakdown including `heavy_worker_ms` vs `live_fps` on `/live`.

---

## 11. Implementation Phase Plan (`I1`–`I5`)

Each phase is scoped to a single reviewable branch/PR with its own unit tests and acceptance gates (defined in `docs/design/acceptance_criteria.md`):

| Phase | Scope & Deliverables | Key Tests & Gate |
| --- | --- | --- |
| **I1 — L1 Fast CPU Detection** | Add `leafbot/detectors/openvino_det.py` (`openvino` plugin), add ORT `SessionOptions` thread pinning + static INT8 export helper in `onnx_det.py`, add `leafbot/preprocess/presets.py` (`none`/`light`/`full`/`auto`), run OpenVINO NNCF Accuracy-Aware INT8 export & sustained 60 s CPU benchmark on existing S1/S2 `YOLO26n`/`YOLO11n` (640/512/416) weights. | Unit tests for `openvino_det` + `presets`; **L1 `>= 25 FPS` sustained 60 s CPU @ `640×480`, val `mAP@0.5` drop `<= 0.02`**, v1 regression pass. |
| **I2 — L2 Species Classifier (`coffee` vs `other`)** | Add `CLASSIFIERS` registry, `LeafClassifier` Protocol, `leafbot/data/v2_splits.py` (group-split generator + zero-leakage checker), `leafbot/classifiers/{bioclip,timm_species,dummy}.py`, temperature scaling + Energy/Cosine OOD gate, `species_cls` trainer. Benchmark BioCLIP v1 zero-shot vs fine-tuned `ConvNeXt-Atto` / `MobileNetV4-Conv-Small`. | Zero-leakage tests; L2 Coffee Recall, ECE, and OOD `FPR@95TPR` on `citrus_lemon` (+ `cocoa_swolset` if provided). |
| **I3 — L3 Leaf Instance Segmentation** | Add `SEGMENTERS` registry, `LeafSegmenter` Protocol, `leafbot/segmenters/{sam2_image,hq_sam,efficient_sam,classical_grabcut,dummy}.py`. Zero-shot benchmark on `bracot` (1,662 polygons), `rocole` (1,560 polygons), and `bracol` (500 masks); measure RTX 3050 Ti VRAM & ms; select default L3 model. | Unit tests with synthetic masks; Mask IoU, Boundary IoU, relative area error, and single-frame VRAM gate (`< 0.8 GB` L3 standalone). |
| **I4 — L4 Disease, Severity & Resource-Aware Queue** | Add `leafbot/train/resource_guard.py` (RAM/VRAM/temp `>= 83 °C`/CPU/disk guards + `QueueFileLock` + `AdaptiveBatchManager` + `progress.py` `paused_*` status), `HEALTH` registry, `CompositeHealthAssessor`, `disease_timm.py` (masked BCE), `severity_color.py`, `severity_unet.py`, `scales.py`, `v2_trainers.py`. Train L4a & L4b via resource-aware queue; evaluate on `paper_clr_cv` (100 field masks). | Guard/pause/resume unit tests; L4a macro-F1 + ECE; L4b lesion Dice/IoU, MAE, Lin's CCC, and `0–5` QWK on `paper_clr_cv` + CoLeaf abiotic false-positive check. |
| **I5 — Full v2 Pipeline Integration, Async Scheduler & Web UI** | Extend `PipelineConfig` (`level: L1..L4` + dependency validator), `leafbot/core/scheduler.py` (`HeavyStageWorker` + `TrackResultCache`), `jsonl.py` (`schema: 2` superset; `schema: 1` unchanged at `L1`), `overlay.py`, and `leafbot/web/` UI/API updates. End-to-end 4 GB VRAM co-residency & live FPS stress test. | Config dependency validation tests, L1 byte-identical regression test, end-to-end L4 VRAM `< 3.5 GB` & live FPS `>= 25 FPS` test, web UI smoke tests. |
