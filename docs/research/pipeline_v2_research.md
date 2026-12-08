# Leafbot Pipeline v2 — Phase R1 Technical Research

> **Scope:** Objective technical research for the switchable 4-level coffee-leaf perception pipeline drafted in `general-pipeline.md` (L1 Detect -> L2 Classify `coffee`/`other` -> L3 Segment leaf mask -> L4 Disease + Severity).
> **Rules:** No code changes, no package installs, no downloads, no invented numbers. Every external figure, model size, license, and benchmark carries a verified source URL; every unmeasured local metric is explicitly marked **`to measure`** or **`unverified`**.

---

## 0. Target Hardware & Current Codebase Baseline

### Measured Target Machine Specs (2026-12-05)

```text
$ python -c "import platform, os; print('processor:', platform.processor(), 'cpu_count:', os.cpu_count())"
processor: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel cpu_count: 16

Name                      : 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz
NumberOfCores             : 8
NumberOfLogicalProcessors : 16
MaxClockSpeed             : 2304
```

- **CPU:** Intel Core i7-11800H (Tiger Lake-H, 8 physical cores / 16 logical threads on Windows; 8 vCPUs allocated to WSL2). Silicon supports **AVX-512 + AVX-512 VNNI** ([Intel ARK](https://www.intel.com/content/www/us/en/products/sku/213803/intel-core-i711800h-processor-24m-cache-up-to-4-60-ghz/specifications.html), [Notebookcheck](https://www.notebookcheck.net/Intel-Core-i7-11800H-Processor-Benchmarks-and-Specs.525586.0.html)) — **must verify OS/BIOS exposure of `avx512_vnni`** before assuming full INT8 VNNI acceleration.
- **GPU & RAM:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (**4 GB VRAM**), **16 GB** host RAM (~9.7 GiB in WSL2).
- **Current Stage 1 Baseline (`leafbot-vision`):**
  - Unified `Pipeline` (`leafbot/core/pipeline.py`) with strict Pydantic plugin registries (`SOURCES`, `PREPROCESSORS`, `ROIS`, `DETECTORS`, `TRACKERS`, `SINKS` in `leafbot/core/registry.py`) and top-K crop selector (`leafbot/crops/selector.py`).
  - Existing detectors (`leafbot/detectors/`): `classical_exg`, `dummy`, `ultralytics_det`, `onnx_det`, `trt_det`, `tta`, `rfdetr_det`, `mmdet_det` (no `openvino` detector plugin yet).
  - Shipped/measured `YOLO11n` @ 640 px (`wsl_v2`, `runs/eval`, 503 val images, single-seed): val **`mAP@0.5 = 0.8158`**, `mAP@0.5:0.95 = 0.598`. Web demo ONNX Runtime FP32 CPU warm detector latency was ~89–128 ms/frame (~8–11 FPS), **measured under load while GPU training was running and including 12–16 MP inputs (not a clean benchmark)**; a clean single-frame CPU baseline at 640x480 is **`to measure`**.
  - S1/S2 sweeps already trained and evaluated (`runs/eval`, val, 503 images, **single-seed**) locally in WSL2 (`mAP@0.5`): `YOLO26n` — 640 px **`0.8095`**, 512 px **`0.8141`**, 416 px **`0.8102`**; `YOLO11n` — 640 px **`0.8158`**, 512 px **`0.8066`**, 416 px **`0.8037`**; `YOLOv8n` — 640 px **`0.8190`**.
  - Existing verified datasets in repo (`docs/DATA.md`): `rocole` (1,560 field Robusta coffee images + Labelbox polygons + 6 classes), `bracot` (300 field Arabica canopy images + 1,662 VIA polygons), `plantdoc` (2,593 images, 13 non-coffee crop species), and `blackgram` (587 non-coffee images).

---

## T1. Fast CPU Detection (~25 FPS @ 640x480, 1-Class `leaf`)

### Candidate & Technique Comparison

| Candidate / Technique | Source URL | Licence | Size (params / MB) | Reported Accuracy / Speed (with source & hardware) | Decision |
| --- | --- | --- | --- | --- | --- |
| **YOLO11n** (current baseline) | [Ultralytics YOLO11](https://docs.ultralytics.com/compare/yolov8-vs-yolo11), [ONNX CPU](https://www.habiledata.com/blog/yolo-object-detection/) | AGPL-3.0 (commercial option) | 2.6M params / ~5.5 MB `.pt`, ~10.5 MB ONNX FP32 (6.5B FLOPs) | COCO mAP50-95: 39.5; ~56.1 ms ONNX CPU (Intel Xeon @ 2.0 GHz). Local leaf `runs/eval` (val, 503 images, single-seed): `mAP@0.5 = 0.8158` @ 640, `0.8066` @ 512, `0.8037` @ 416. Web demo ONNX FP32 CPU observed 89–128 ms (**measured under load during GPU training with 12–16 MP inputs, not a benchmark**; clean 640x480 baseline: `to measure`). | **adopt** (existing weights; export to OpenVINO INT8 + test 416/512) |
| **YOLO26n** (NMS-free end-to-end) | [Ultralytics YOLO26](https://docs.ultralytics.com/datasets/detect/coco), [CPU](https://docs.ultralytics.com/models/yolo26), [OV INT8](https://academy.ultralytics.com/courses/yolo-in-production/openvino-on-cpu) | AGPL-3.0 | 2.4M params / ~5.5 MB `.pt`, ~9.9 MB ONNX FP32 (5.4–5.5B FLOPs) | COCO mAP50-95: 40.9 (NMS) / 40.1 (NMS-free E2E); ~38.9 ms ONNX CPU (Xeon @ 2.0 GHz, up to ~43% faster than YOLO11n). OpenVINO @ 640 px on Intel Core Ultra: ~13.43 ms FP32 / ~9.8–11.40 ms INT8 (~1% mAP drop). Local `runs/eval` (val, 503 images, single-seed) `mAP@0.5`: `0.8095` @ 640, `0.8141` @ 512, `0.8102` @ 416. Laptop speed: `to measure`. | **adopt / fine-tune** (top architecture; already trained in S1/S2 at 640/512/416!) |
| **YOLOv10n** (NMS-free) | [Ultralytics YOLOv10](https://docs.ultralytics.com/models/yolov10) | AGPL-3.0 | 2.3M params / ~11.4 MB `.pt`, ~22 MB ONNX FP32 (6.7B FLOPs) | COCO mAP50-95: 38.5%; CPU latency `unverified / to measure`. Superseded by YOLO26n in both mAP and FLOPs. | **skip** (prefer YOLO26n) |
| **YOLOv8n** | [Ultralytics YOLOv8](https://docs.ultralytics.com/compare/yolov8-vs-yolov10) | AGPL-3.0 | 3.2M params / ~6.5 MB `.pt`, ~12.5 MB ONNX FP32 (8.7B FLOPs) | COCO mAP50-95: 37.3%; ~80.4 ms ONNX CPU baseline; local `runs/eval` (val, 503 images, single-seed) `mAP@0.5 = 0.8190` @ 640; heavier/slower than YOLO11n & YOLO26n. | **skip** |
| **OpenVINO FP32 / FP16** | [Ultralytics OV](https://www.ultralytics.com/blog/export-and-optimize-a-yolov8-model-for-inference-on-openvino), [OpenVINO precision](https://docs.openvino.ai/2024/openvino-workflow/running-inference/optimize-inference/precision-control.html) | Apache-2.0 | FP32 ~1x ONNX; FP16 ~0.5x on disk | ~2x–3x speedup over PyTorch on Intel CPU. Note: on CPUs without AVX-512 FP16, OpenVINO FP16 upconverts to FP32 at runtime (~FP32 speed). Laptop speed: `to measure`. | **adopt** (zero-accuracy-loss runtime upgrade) |
| **OpenVINO NNCF INT8 (PTQ & Accuracy-Aware)** | [NNCF YOLO benchmark](https://github.com/mino19790622-dot/openvino-yolo-benchmark), [Ultralytics OV INT8](https://docs.ultralytics.com/integrations/openvino) | Apache-2.0 | ~3.3 MB IR (~1/4 FP32) | Intel CPU nano YOLO benchmark: FP32 60.7 ms (0.4035 mAP) -> standard NNCF INT8 33.1 ms (1.83x, -5.8% mAP) -> **Accuracy-Aware NNCF INT8 34.7 ms (1.75x, -1.4% mAP)**. General OV INT8: 1.2–3.8x vs PyTorch. Laptop speed/mAP: `to measure`. | **adopt** (primary quantization method; use accuracy-aware PTQ on coffee-leaf val set) |
| **ONNX Runtime Static INT8 (`QOperator` / `QDQ`)** | [ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [ORT YOLO](https://www.hivenet.com/post/onnx-quantization), [ORT vs OV EP](https://github.com/ultralytics/ultralytics/issues/4097) | MIT | ~2.8–3.0 MB (~3.5–4x smaller) | Static INT8 on AVX-512 VNNI: ~1.5–2.5x speedup vs FP32 (`QOperator` usually beats `QDQ` on x86 CPU); naive PTQ drops 1–5% mAP. **Dynamic INT8 is poor/often slower on CNNs.** Laptop speed: `to measure`. | **adopt (fallback)** (benchmark `QOperator` static INT8 vs OpenVINO NNCF; skip dynamic INT8) |
| **Input Resolution Scaling (`imgsz` 512 / 416 / 384 / 320)** | [Scaling](https://www.emergentmind.com/topics/yolo-detection-benchmarks), [YOLOv8n scaling](https://community.ultralytics.com/t/yolo-to-lighter-versions-conversion-for-cpu-deployement/1175) | N/A | Same weights; ~64% FLOPs @ 512, ~42% @ 416, ~25% @ 320 | CPU speedup vs 640 px: ~1.5–2.0x @ 416 (~1–4% COCO mAP drop), ~2.5–3.5x @ 320 (~6–10% COCO drop). Local `runs/eval` (val, 503 images, single-seed) `mAP@0.5`: **YOLO26n** 640 `0.8095`, 512 `0.8141`, 416 `0.8102`; **YOLO11n** 640 `0.8158`, 512 `0.8066`, 416 `0.8037`; **YOLOv8n** 640 `0.8190`. CPU ms: `to measure`. | **adopt** (benchmark 512 & 416 S2 models directly) |
| **NanoDet-Plus (`m` / `m-1.5x`)** | [GitHub](https://github.com/RangiLyu/nanodet) | Apache-2.0 | `m`: 1.17M / 2.3 MB FP16; `m-1.5x`: 2.46M / 4.7 MB FP16 | Intel i7-8700 CPU: `m` @ 416 = 30.4% COCO mAP, 8.32 ms; `m-1.5x` @ 416 = 34.1% mAP, 11.50 ms. Lower accuracy ceiling than YOLO11n/26n. | **train (backup)** (only if AGPL-3.0 is disallowed) |
| **PP-PicoDet (`S` / `M`)** | [Paper](https://arxiv.org/abs/2111.00902), [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection/blob/develop/configs/picodet/README_en.md) | Apache-2.0 | `S`: 1.18M (1.65G FLOPs @ 416); `M`: 3.46M (4.34G FLOPs) | `S` @ 416: 32.5% COCO mAP (~6.6 ms); `M` @ 416: 37.5% COCO mAP (~12.7 ms); requires Paddle stack. | **train (backup)** (Apache-2.0 alternative if Paddle acceptable) |
| **RT-DETRv2-S / D-FINE-N / DEIM-N** | [RT-DETRv2 CPU](https://www.reddit.com/r/computervision/comments/1wiyw28/rtdetrv2s_in_327_mb_int8_onnx_457_coco_ap_on/), [D-FINE](https://github.com/Peterande/D-FINE), [DEIM-N](https://www.visionanalysis.org/articles/deim-n-vs-yolov9t), [DEIMv2 Lic](https://modelsthatrun.dev/models/deimv2/) | RT-DETRv2 / D-FINE / DEIM v1: Apache-2.0; DEIMv2: Non-Commercial | RT-DETRv2-S: 20M / 81 MB; D-FINE-N: 4.0M / ~14 MB | RT-DETRv2-S Intel AVX-VNNI @ 640: ~76.5 ms (13.1 FPS) even in OV INT8 — too slow. D-FINE-N COCO AP 42.8%, CPU latency `unverified / to measure`. | **reject RT-DETRv2 / DEIMv2**; defer D-FINE-N |
| **Structured Pruning (DepGraph) + KD** | [DepGraph](https://arxiv.org/abs/2301.12900), [YOLO Prune+KD](https://arxiv.org/pdf/2509.12918) | Apache-2.0 / varies | -25–40% params, -30–50% FLOPs | Naive prune drops 3–7% mAP@0.5; CWD/MGD KD recovers to ~0.5–1.5% drop; high 3-stage engineering cost. Speedup: `to measure`. | **defer** (only if OpenVINO INT8 + `imgsz` fails) |
| **Tracker-Based Frame Skipping (`K=2..3`, ByteTrack / Sparse LK Optical Flow)** | [ByteTrack](https://arxiv.org/html/2110.06864v3), [LK Flow / KCF](https://www.geeksforgeeks.org/python/python-opencv-optical-flow-with-lucas-kanade-method/) | ByteTrack: MIT; OpenCV: Apache-2.0 | 0 extra weights | ByteTrack tracker-only: ~1–3 ms/frame; Sparse LK (`calcOpticalFlowPyrLK`, 100–200 pts): ~1–6 ms/frame (avoid KCF: ~3–12 ms *per box*, scales poorly in dense canopies). `K=2` multiplies display FPS ~2x. | **adopt (safety net)** if single-frame detector < 25 FPS |

### Ranked Shortlist to Benchmark on Intel Core i7-11800H

1. **`YOLO26n` (existing S2 512 px & 416 px checkpoints, NMS-free) -> OpenVINO Accuracy-Aware NNCF INT8 (`LATENCY` hint, HT off, 4–8 threads):** Combines YOLO26n's ~43% CPU speedup over YOLO11n + NMS-free head + ~1.75–3.8x OpenVINO INT8 speedup + ~1.5–2.0x resolution reduction — highest probability of **>= 25–40+ FPS** with minimal mAP loss (`to measure`).
2. **`YOLO26n` (existing S1 640 px) -> OpenVINO Accuracy-Aware NNCF INT8:** Preserves full 640 px small-leaf detail; Core Ultra benchmark reached ~9.8–11.4 ms @ 640 px (`to measure` on i7-11800H).
3. **`YOLO11n` (existing S1/S2 640 / 512 / 416 px) -> OpenVINO Accuracy-Aware NNCF INT8:** Direct drop-in upgrade over shipped `yolo11n_wsl_v2` baseline (`to measure`).
4. **`YOLO26n` / `YOLO11n` @ 416 or 512 px -> OpenVINO FP32:** Zero quantization noise fallback if INT8 degrades small-leaf recall or BIOS disables AVX-512 VNNI (`to measure`).
5. **`YOLO26n` / `YOLO11n` -> ONNX Runtime Static INT8 (`QOperator`, per-channel, Entropy calibration) @ 416/512 px:** Keeps existing `onnx_det.py` runtime with ~1.5–2.5x expected speedup (`to measure`).
6. **Any 14–20 FPS single-frame detector + `K=2` Frame Skip (ByteTrack Kalman + Sparse LK flow):** Guarantees >= 25 FPS smooth live rate (~27 ms average if keyframe = 50 ms, skip frame = 4 ms; `to measure` drift under UGV motion).

---

## T2. Coffee Leaf Classification (`coffee` vs `other`, Stage 2 / L2)

### Candidate Comparison

| Candidate | Source URL | Licence | Size (params / MB) | Reported Accuracy / Speed (with source & hardware) | Decision |
| --- | --- | --- | --- | --- | --- |
| **BioCLIP (`imageomics/bioclip`, ViT-B/16)** | [HF model](https://huggingface.co/imageomics/bioclip), [Paper](https://arxiv.org/html/2311.18803v1) | **MIT** | ~86.2M params / ~599 MB | +16–20% abs over CLIP/OpenCLIP on fine-grained biology zero/few-shot (TreeOfLife-10M). *Coffea* zero-shot accuracy: `unverified`; laptop speed: `to measure`. | **adopt (baseline / zero-shot probe)** |
| **BioCLIP-2 (`imageomics/bioclip-2`, ViT-L/14)** | [HF model](https://huggingface.co/imageomics/bioclip-2), [Files](https://huggingface.co/imageomics/bioclip-2/tree/main) | **MIT** | ~428M params / ~1.71 GB | +18.1% zero-shot species accuracy over BioCLIP v1. Too heavy for 4 GB VRAM runtime co-residency. | **offline teacher / pseudo-labeler only** |
| **Pl@ntNet-300K-v2 (`v2-cnxt` / `v2-vitb`)** | [v2-cnxt](https://huggingface.co/PlantNet/plantnet-300k-v2-cnxt/blob/main/README.md), [v2-vitb](https://huggingface.co/PlantNet/plantnet-300k-v2-vitb), [GitHub](https://github.com/plantnet/PlantNet-300K) | **Gated (`dinov3-license`)** weights; BSD-2-Clause code | `v2-cnxt`: 28.6M / ~115 MB; `v2-vitb`: 86.6M / ~346 MB | 82.16% (`v2-cnxt`) / 84.57% (`v2-vitb`) Top-1 on 1,000 European-skewed species. *Coffea* presence in 1,000-class head: `unverified`. | **skip** (gated license + European flora skew) |
| **`timm` iNat21 (`eva02_large...ft_inat21`)** | [HF model](https://huggingface.co/timm/eva02_large_patch14_clip_336.merged2b_ft_inat21) | **`cc-by-nc-4.0`** (Non-Commercial) | ~304M params / ~2.51 GB | 92.05% Top-1 on iNat21 (10,000 spp.). 2–3 GB VRAM alone + NC license. | **reject** (NC license + exceeds 4 GB budget) |
| **SigLIP / OpenCLIP (`ViT-B-16`)** | [SigLIP](https://huggingface.co/timm/ViT-B-16-SigLIP), [OpenCLIP](https://huggingface.co/laion/CLIP-ViT-B-16-DataComp.L-s1B-b8K) | Apache-2.0 / MIT | ~86–88M params / ~600–813 MB | General web zero-shot; outperformed by BioCLIP on biological taxa at identical ViT-B/16 cost. *Coffea*: `unverified`. | **skip** (prefer BioCLIP for zero-shot) |
| **DINOv2-Small (`facebook/dinov2-small`)** | [HF model](https://huggingface.co/facebook/dinov2-small) | **Apache-2.0** | ~22.1M params / ~88 MB | 81.1% ImageNet-1k linear probe (79.0% k-NN). Strong frozen features for cosine-prototype OOD; coffee/speed: `to measure`. | **fine-tune / frozen probe** (strong OOD embedding option) |
| **ConvNeXt-Atto (`timm/convnext_atto.d2_in1k`)** | [HF model](https://huggingface.co/timm/convnext_atto.d2_in1k) | **Apache-2.0** | **~3.7M params / ~14.8 MB** (0.55 GMACs @ 224) | ~75.7% ImageNet-1K Top-1 @ 224 (~77.0% @ 288). Coffee accuracy & laptop speed: `to measure`. | **fine-tune (primary Stage 2 candidate)** |
| **MobileNetV4-Conv-Small (`timm/mobilenetv4_conv_small...`)** | [HF model](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/tree/main) | **Apache-2.0** | **~3.8M params / ~15 MB** (0.2 GMACs @ 224) | ~73.8% ImageNet-1K Top-1. Coffee accuracy & laptop speed: `to measure`. | **fine-tune (fast CPU/GPU co-candidate)** |
| **EfficientNet-B0 / Lite0** | [B0 HF](https://huggingface.co/timm/efficientnet_b0.ra_in1k), [Lite0 HF](https://huggingface.co/timm/efficientnet_lite0.ra_in1k) | **Apache-2.0** | B0: ~5.3M / ~21 MB; Lite0: ~4.7M / ~19 MB | B0: ~77.7% ImageNet-1K Top-1. Coffee accuracy & laptop speed: `to measure`. | **fine-tune (mature baseline)** |
| **MobileNetV3-Small / Large** | [Small HF](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), [Large HF](https://huggingface.co/timm/tf_mobilenetv3_large_100.in1k) | **Apache-2.0** | Small: ~2.5M / ~10 MB (0.06 GMACs); Large: ~5.5M | Small: ~67.5–68.2% IN-1K; Large: ~74.0–75.2% IN-1K. Speed: `to measure`. | **fine-tune (ultra-fast CPU fallback)** |
| **FastViT-T8** | [HF model](https://huggingface.co/timm/fastvit_t8.apple_in1k) | **Apple ASCL** | ~4.0M / ~16–18 MB (0.7 GMACs @ 256) | ~76.2% IN-1K Top-1; 1.7 ms TRT BS=8 on RTX 2080 Ti. Laptop speed: `to measure`. | **skip** (restrictive Apple ASCL vs Apache-2.0 ConvNeXt-Atto) |

### Key Stage 2 Findings & Open-Set `"other"` Rejection
- **Adopt without retraining:** **BioCLIP v1 (`ViT-B/16`, MIT, ~599 MB)** is the only practical zero-shot / frozen-embedding baseline for immediate *Coffea* evaluation without retraining. However, ~600 MB weights are relatively heavy alongside Stage 3/4 on a 4 GB GPU, and zero-shot accuracy on diseased/occluded field coffee leaves is `unverified`.
- **Production recommendation:** Use **BioCLIP v1** as a zero-shot/few-shot R2 benchmark, and fine-tune **ConvNeXt-Atto (~14.8 MB, Apache-2.0)** or **MobileNetV4-Conv-Small (~15 MB, Apache-2.0)** on `coffee` positives (`rocole`, `bracot`, `bracol`, deduplicated `jmuben`, `coleaf`) vs diverse `other` negatives (`plantdoc`, `blackgram`, `deepweeds`), holding out glossy look-alikes (**citrus**, **cocoa**) strictly as unseen OOD evaluation!
- **Open-set rejection & `uncertain` band:** Plain softmax MSP is systematically overconfident on OOD species ([Liu et al., NeurIPS 2020](https://arxiv.org/abs/2010.03759)). Combine **Temperature Scaling** (reusing `leafbot/confidence/calibrate.py`) for calibrated `species_conf` + an **Energy score** $E(x; T) = -T \log \sum_i \exp(f_i(x)/T)$ or **cosine similarity to coffee penultimate-layer prototypes** so unseen foliage routes to `other` or `uncertain`.

---

## T3. Leaf Instance Segmentation from a Box (Stage 3 / L3)

### Candidate Comparison

| Candidate | Source URL | Licence | Size (params / MB) | Reported Accuracy / Speed & VRAM (with source & hardware) | Decision |
| --- | --- | --- | --- | --- | --- |
| **`sam2.1_hiera_tiny`** | [GitHub](https://github.com/facebookresearch/sam2), [HF](https://huggingface.co/facebook/sam2.1-hiera-tiny) | **Apache-2.0** | **38.9M** params / **~148–156 MB** | SA-V J&F **76.5**, MOSE Val **71.8**, LVOS v2 **77.3**; 91.2 FPS on A100 (`torch.compile`); **~240–460 MB** single-image FP16 peak VRAM ([GitHub](https://github.com/facebookresearch/sam2/issues/118)) (note: VOS memory bank grows to ~1.0–2.5 GB). RTX 3050 Ti & CPU: `to measure`. | **adopt (primary Stage 3 candidate, single-frame image predictor only)** |
| **`sam2.1_hiera_small`** | [GitHub](https://github.com/facebookresearch/sam2), [HF](https://huggingface.co/facebook/sam2.1-hiera-small) | **Apache-2.0** | **46.0M** params / **~176–184 MB** | SA-V J&F **76.6**, MOSE Val **73.5** (+1.7 on occlusion vs Tiny); 84.8 FPS on A100. RTX 3050 Ti VRAM & latency: `to measure`. | **adopt (accuracy upgrade if Tiny struggles on overlap)** |
| **Light HQ-SAM (`TinyViT` + HQ decoder)** | [GitHub](https://github.com/SysCV/sam-hq), [arXiv](https://arxiv.org/html/2306.01567v2) | **Apache-2.0** | ~10M params / **~40.3 MB** | Zero-shot COCO AP **45.0** (FocalNet-DINO boxes); >10 pt boundary mBIoU boost on fine structures vs SAM; 41.2 FPS (hw unspecified). RTX 3050 Ti & VRAM: `to measure`. | **adopt (co-benchmark for crisp leaf borders)** |
| **EfficientSAM-Ti / S** | [GitHub](https://github.com/yformer/EfficientSAM) | **Apache-2.0** | Ti: **~9.8–10M / ~38–48 MB**; S: ~25M / ~100 MB | Zero-shot COCO box AP: **Ti 42.3**, **S 44.4** (vs SAM ViT-H 46.5). A100: Ti ~18.5 ms, S ~21.3 ms. RTX 3050 Ti VRAM & speed: `to measure`. | **adopt (low-VRAM fallback)** |
| **MobileSAM (`ViT-Tiny`)** | [GitHub](https://github.com/chaoningzhang/mobilesam) | **Apache-2.0** | ~10.1M / ~38.6–40.7 MB | COCO box AP **38.7** (ViTDet) / 44.3 (FocalNet-DINO); ~12 ms GPU; unoptimized CPU is slow (~seconds). Superseded by Light HQ-SAM & EfficientSAM-Ti. | **fallback (secondary)** |
| **EdgeSAM** | [GitHub](https://github.com/chongzhou96/EdgeSAM), [HF Paper](https://huggingface.co/papers/2312.06660) | **NTU S-Lab 1.0 (Non-Commercial)** | ~9.6M enc / ~38.8 MB | COCO box AP **42.1**; ~164 FPS on RTX 2080 Ti; ~250–300 ms CPU. | **reject** (non-commercial license) |
| **FastSAM (`-s` / `-x`)** | [GitHub](https://github.com/CASIA-LMC-Lab/FastSAM) | **AGPL-3.0** | `s`: 11.8M / ~24–45 MB; `x`: ~68M / ~276 MB | `x` COCO AP **37.9** (lowest of SAMs); `x` uses ~2.6 GB VRAM; unprompted IoU matching can return empty masks. | **reject** |
| **YOLO26n-seg / YOLO11n-seg** | [YOLO26](https://docs.ultralytics.com/tasks/segment), [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) | **AGPL-3.0** | 26n: 2.7M / 6.4 MB; 11n: 2.9M / 5.9 MB | COCO Mask mAP: 33.9% (26n) / 32.0% (11n); ~53.3 ms / ~65.9 ms CPU ONNX; <0.4 GB VRAM. Requires polygon training data. | **train (future v3 consolidation option)** |
| **Classical (`cv2.grabCut` / ExG + Otsu + GrabCut)** | [PyImageSearch](https://pyimagesearch.com/2020/07/27/opencv-grabcut-foreground-segmentation-and-extraction/), [Overlap failure](https://www.journalcra.com/article/modified-excess-green-vegetation-index-uneven-illumination) | Apache-2.0 (OpenCV) | 0 params / 0 MB | Fails on overlapping green leaves (merges clusters) & drops brown/yellow rust lesions as background -> corrupts `leaf_area_px`. CPU `iterCount=5`: ~50–150 ms per 256 px crop. | **reject as primary** (zero-VRAM sanity baseline only) |

### Key Stage 3 Insights
- **Why zero-shot promptable SAM beats classical ExG/GrabCut:** Stage 4's `severity = lesion_area / leaf_area_px` fails catastrophically if Stage 3 either merges overlapping green leaves (inflating denominator -> under-reporting disease) or excludes yellow/brown rust lesions from the leaf mask (shrinking denominator -> inflating disease). Promptable SAM models encode the keyframe **once** and batch-decode all confirmed `coffee` boxes in a few ms, learning object boundaries rather than green-only color heuristics.
- **4 GB VRAM discipline:** Run **`sam2.1_hiera_tiny`** strictly in **single-frame image-predictor mode** (disable the VOS multi-frame memory bank, which otherwise grows to 1.0–2.5 GB). Co-benchmark **Light HQ-SAM** (~40 MB, stronger edge fidelity) and **EfficientSAM-Ti** (~40 MB) on our **already-converted BRACOT (1,662 polygons) and RoCoLe (1,560 polygons)** field coffee masks right away in Phase R2!

---

## T4. Coffee Leaf Disease Recognition (Stage 4a / L4)

### Candidate Models & Pretrained Checkpoints

| Candidate / Model | Source URL | Licence | Size (params / MB) | Reported Accuracy / Speed (with source & dataset) | Decision |
| --- | --- | --- | --- | --- | --- |
| **`ixrbhii/coffee-disease-convnext`** (ConvNeXt-Small, 7 classes) | [HF Model](https://huggingface.co/ixrbhii/coffee-disease-convnext) | CC-BY-4.0 (note: upstream LeafNet is CC BY-NC-ND 4.0) | ~49.5M / 99 MB FP16 | 94.7% test acc, 0.809 macro-F1 on 506 photos (Rust F1 0.949, Miner 1.000, Phoma 0.978, Red Spider Mite 0.812, **Cercospora F1 = 0.167**). Speed: `to measure`. | **benchmark / reference only** (weak Cercospora F1, softmax single-label, upstream NC-ND provenance risk) |
| **`esgario/lara2018`** (ResNet-50 multi-task: stress + severity) | [GitHub](https://github.com/esgario/lara2018) | **MIT** | ~25.6M / ~102 MB FP32 | BRACOL: **95.24%** whole-leaf stress acc, **>97%** isolated symptom acc, **86.51%** severity acc ([arXiv](https://arxiv.org/abs/1907.11561), [DOI](https://doi.org/10.1016/j.compag.2019.105162)). Speed: `to measure`. | **adopt pattern & train** (swap to lighter backbone + multi-label head + field/masked data) |
| **`timm` `convnext_tiny` / `resnet50`** (ImageNet pretrained) | [timm](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/resnet.py) | Apache-2.0 (`timm`) | `convnext_tiny`: ~28.6M; `resnet50`: ~25.6M / ~102 MB | ResNet50: **95.24%** BRACOL, **99.41%** RoCoLe binary, **>0.93 F1** cross-setting ([Scitepress](https://www.scitepress.org/PublishedPapers/2026/144852/)). Speed: `to measure`. | **train (primary accuracy candidate, multi-label BCE)** |
| **`timm` `efficientnet_b0` / `mobilenetv2_100`** (ImageNet pretrained) | [EffNet-B0](https://huggingface.co/timm/efficientnet_b0.ra_in1k), [MNv2](https://huggingface.co/timm/mobilenetv2_100.ra_in1k) | Apache-2.0 | `effnet_b0`: ~5.3M / ~21 MB; `mnv2`: ~3.54M / ~14 MB | EffNet-B0: 99.72% JMuBEN ([Frontiers](https://www.frontiersin.org/journals/agronomy/articles/10.3389/fagro.2026.1767554/full)); MNv2: up to 99.93% RoCoLe binary, drops 6–10+ pp lab->field ([Scitepress](https://www.scitepress.org/PublishedPapers/2026/144852/)). Speed: `to measure`. | **train (lightweight 4 GB co-candidate)** |
| **Other HF checkpoints** (`Huyt/arabica-...`, `ConnorLee08/...`, `brainer-fp66/vit-...`, `joshuarwanda/...`) | [Huyt](https://huggingface.co/Huyt/arabica-coffee-leaf-disease-efficientnet-b0), [ConnorLee08](https://huggingface.co/ConnorLee08/coffee-leaf-efficientnet-b2), [brainer-fp66](https://huggingface.co/brainer-fp66/vit-coffee-leaf-diseases), [joshuarwanda](https://huggingface.co/joshuarwanda/coffee-disease-classifier) | `unverified` | 4.1M – 85.8M | Card accuracy & license `unverified`; JMuBEN-only ROI crops overfit heavily. | **reject** |
| **`MaryPazRB/Paper_CLR_CV`** (YOLOv8 + SAM2 + DeepLabV3+) | [HF Repo](https://huggingface.co/MaryPazRB/Paper_CLR_CV) | Code: MIT; Masks: CC-BY-4.0 | Multi-model | Rust-only field severity quantification (1,285 field images + 606 pixel masks; exact metrics `unverified` from summary). | **reference / rust field validation set** |

### Coffee Leaf Disease Datasets Summary

| Dataset | Source URL | Licence | Images | Classes | Setting (Field vs Lab) | Key Caveat |
| --- | --- | --- | ---: | --- | --- | --- |
| **RoCoLe** *(already in repo)* | [Mendeley](https://data.mendeley.com/datasets/c5yvn32dzg) | CC BY 4.0 | 1,560 | 6 (Healthy 791, Red Spider Mite 167, Rust L1–L4) | **Field** (Robusta, smartphone, leaf polygons) | Missing Miner, Phoma, Cercospora; class skew |
| **BRACOT** *(already in repo)* | [Mendeley](https://data.mendeley.com/datasets/pmkbyjpf6k/1) | CC BY 4.0 | 300 (1,662 leaves) | Healthy + Miner, Rust, Brown Spot/Phoma, Cercospora | **Field** (Arabica trees, VIA polygons) | Small image count; verify per-leaf class labels in R2 |
| **BRACOL** | [Mendeley](https://data.mendeley.com/datasets/yy2k5y8mxg) / [GitHub](https://github.com/esgario/lara2018) | CC BY 4.0 | 1,747 leaves / 2,147 symptoms | 5 (Healthy, Miner, Rust, Brown Spot/Phoma, Cercospora) | **Lab** (detached abaxial on white paper) | Multi-label co-occurring stresses; Mendeley zip previously flagged damaged locally — check clean mirror |
| **JMuBEN & JMuBEN2** | [JMuBEN](https://data.mendeley.com/datasets/t2r6rszp5c), [JMuBEN2](https://data.mendeley.com/datasets/tgv3zb82nd), [AgML HF](https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification) | CC BY 4.0 | ~58,549 combined | 5 (Healthy, Miner, Rust, Cercospora, Phoma) | **Field, heavily ROI-cropped & pre-augmented** | **Severe split-leakage trap** if split randomly — must pHash-deduplicate first! |
| **CoLeaf-DB** | [Mendeley](https://data.mendeley.com/datasets/brfgw46wzb) | CC BY 4.0 | 1,006 | 10 (Healthy + 9 mineral deficiencies) | **Lab box** (shadow-free) | Abiotic nutrient deficiency (not infectious disease) — use as chlorosis negative control |
| **`MaryPazRB/Paper_CLR_CV`** | [HF Repo](https://huggingface.co/MaryPazRB/Paper_CLR_CV) | CC BY 4.0 masks | 1,285 (+606 masks) | Coffee Leaf Rust severity | **Field** | Rust-only; strong field validation benchmark |
| **`enalis/LeafNet`** (Coffee) | [HF Dataset](https://huggingface.co/datasets/enalis/LeafNet) | **CC BY-NC-ND 4.0** | 49,375 coffee | Multi-crop VLM | Mixed | **Exclude** from production training due to NC-ND license |

### Recommended Disease Class Taxonomy & Lab-to-Field Strategy
- **Candidate 6-class multi-label taxonomy** (matching BRACOL + RoCoLe union): `healthy`, `coffee_leaf_rust` (*Hemileia vastatrix*), `coffee_leaf_miner` (*Leucoptera coffeella*), `cercospora_brown_eye_spot` (*Cercospora coffeicola*), `phoma_brown_leaf_spot`, `red_spider_mite` (*Oligonychus coffeae*). Use **multi-label `BCEWithLogitsLoss`** (not mutually exclusive softmax), because BRACOL documents co-occurring stresses (e.g., rust + miner on the same leaf).
- **Critical domain risks:**
  1. **Lab-to-field drop (6–10+ pp):** Masking leaves via **Stage 3** removes background shortcuts (aligning field leaves to BRACOL), but must still be paired with strong color/shadow/blur augmentations and strict validation on held-out **field** data (`rocole`, `bracot`, `Paper_CLR_CV`).
  2. **Species-disease confounding:** `red_spider_mite` appears only in RoCoLe (*Robusta*), whereas `miner`/`phoma`/`cercospora` appear in BRACOL/JMuBEN (*Arabica*) — watch for classifiers learning *Robusta vs Arabica* texture instead of disease symptoms!
  3. **Naming ambiguity:** Verify exact "Brown Leaf Spot" vs "Phoma" vs "Cercospora" label mappings directly from dataset files in Phase R2.

---

## T5. Severity Scoring & Lesion Segmentation (Stage 4b / L4)

### Candidate Methods & Models

| Candidate / Method | Source URL | Licence | Size (params / MB) | Reported Accuracy / Speed (with source & dataset) | Decision |
| --- | --- | --- | --- | --- | --- |
| **Classical Color-Space Lesion Thresholding** (CIE $L^*a^*b^*$ $a^*/b^*$, HSV Hue, ExG inside Stage 3 mask) | [Leaf Doctor APS](https://doi.org/10.1094/PDIS-03-15-0319-RE) | Apache-2.0 / BSD (OpenCV) | 0 params / <1 MB | Leaf Doctor interactive severity $R^2 \ge 0.79$, $C_b \ge 0.959$ ([APS](https://doi.org/10.1094/PDIS-03-15-0319-RE)); non-interactive field accuracy under shadows/glare: `unverified / to measure`. Speed: `to measure`. | **adopt (Day-1 zero-shot baseline & fallback)** |
| **`smp.Unet` (`efficientnet-b0` encoder)** | [`segmentation_models.pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch) | **MIT** (Apache-2.0 encoder) | **~6.3–6.6M** params (~20 MB enc) | Vanilla U-Net on coffee lesions: **94.25% mIoU** (Tassis et al. 2021, [USDA](https://search.nal.usda.gov/discovery/fulldisplay/alma9915622382407426/01NAL_INST:MAIN)), **94.85% mIoU** (Esgario et al. 2022, [DOI](https://doi.org/10.1016/j.inpa.2021.01.004)). `effnet-b0` speed/IoU: `to measure`. | **train (primary Track-A lesion segmenter)** |
| **`smp.Unet` (`mobilenet_v3_large` / `resnet18`)** | [`segmentation_models.pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch) | **MIT** | MNv3-L: ~9.0M; ResNet18: ~14.3M | Coffee lesion IoU & RTX 3050 Ti speed: `to measure`. | **train (lightweight ablation)** |
| **`smp.UnetPlusPlus` (`efficientnet-b0`)** | [`segmentation_models.pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch) | **MIT** | ~7.5–9.0M (~4.5–6.5 GFLOPs @ 256) | Nested skips help tiny rust pustules at higher FLOPs. Coffee IoU & speed: `to measure`. | **train (secondary ablation if U-Net misses tiny spots)** |
| **`smp.DeepLabV3Plus` (`mobilenet_v2`)** | [`segmentation_models.pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch) | **MIT** | ~5.8M params | PlantSeg R50 = 25.08% mIoU ([PlantSeg](https://github.com/tqwei05/PlantSeg)); ASPP output stride can blur tiny rust spots. Coffee IoU/speed: `to measure`. | **train (ablation only)** |
| **SegFormer-B0 / B1** | [arXiv](https://arxiv.org/html/2105.15203v3), [License](https://github.com/NVlabs/SegFormer) | **NVIDIA Non-Commercial** (weights) | B0: ~3.8M; B1: ~13.7M | B0: 37.4% ADE20K, 47.6 FPS @ 512. | **reject for production** (Non-Commercial weights) |
| **Direct Multi-Task Ordinal Head (Esgario et al. pattern)** | [`esgario/lara2018`](https://github.com/esgario/lara2018) | **MIT** | ~5.3–25.6M (depending on backbone) | BRACOL ResNet-50: **84.13%–86.51%** 0–4 severity accuracy without pixel masks ([DOI](https://doi.org/10.1016/j.compag.2019.105162), [arXiv](https://arxiv.org/abs/1907.11561)). Speed: `to measure`. | **train (Track-B cross-check & uncertainty gate)** |

### Standard Phytopathology Diagrammatic Severity Scales

| Scale / Source | Target | Exact Cutoffs / Grades | Source URL |
| --- | --- | --- | --- |
| **Horsfall-Barratt (1945)** | General foliar (12-grade log scale) | `0%`, `>0–3%`, `3–6%`, `6–12%`, `12–25%`, `25–50%`, `50–75%`, `75–88%`, `88–94%`, `94–97%`, `97–<100%`, `100%` | [APS DOI](https://doi.org/10.1094/PHYTO-11-23-0435-LE) |
| **Kushalappa & Chaves (1980)** | Coffee leaf rust | Standard area diagrams commonly cited at `1%, 3%, 5%, 7%, 10%` (full original upper tier `unverified`) | [KU Leuven](https://lirias.kuleuven.be/retrieve/a23caa3a-968d-4a5b-8342-18791db9b871) |
| **Capucho et al. (2011)** | Coffee leaf rust (*Arabica* & *Robusta*) | Cited diagram steps: `2.5%, 5%, 10%, 20%, 40%, 80%` *(paywall original `unverified`)* | [DOI 10.1111/j.1365-3059.2011.02472.x](https://doi.org/10.1111/j.1365-3059.2011.02472.x) |
| **Esgario et al. (2020) / BRACOL** | Coffee biotic stresses (5 classes, `0–4`) | `0` Healthy (`<0.1%`), `1` Very low (`0.1–5%`), `2` Low (`>5–10%`), `3` High (`>10–15%`), `4` Very high (`>15%`) | [Mendeley](https://data.mendeley.com/datasets/yy2k5y8mxg/1) |
| **RoCoLe / OIRSA (2019)** | Robusta coffee leaf rust (`L1–L4`) | `L1`: `1–5%`, `L2`: `6–20%`, `L3`: `21–50%`, `L4`: `>50%` | [NIH/PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6727496/) |

- **Proposed unified `0–5` scale for `general-pipeline.md`:** `0` Healthy (`<0.1%`), `1` Very low (`0.1–5%`), `2` Low (`>5–10%`), `3` Moderate (`>10–20%`), `4` Severe (`>20–50%`), `5` Very severe (`>50%`) — preserves exact compatibility with BRACOL grades 0–2, Capucho 10%/20%/40%, and RoCoLe/OIRSA L3–L4.
- **Validation metrics (plant pathology standard):** **MAE / RMSE / $R^2$ / Lin's CCC ($\rho_c$)** for continuous `%` ([Bock, Chiang & Del Ponte 2022](https://link.springer.com/article/10.1007/s40858-021-00439-z)), **Quadratic Weighted Kappa (QWK)** + macro-F1 for `0–5` ordinal class ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)), and **IoU / Dice** for lesion masks.

---

## Recommended Stack per Stage (L1–L4) & System Architecture

### Hardware Split Strategy (Staying Inside 4 GB VRAM + 25 FPS CPU)
Run **L1 (Detect)** strictly on the **i7-11800H CPU** via OpenVINO INT8 (`~25+ FPS` target, 4–6 physical threads pinned, HT off), keeping **all 4 GB VRAM free** for **L2–L4**, which run asynchronously **per new track or every $N$ frames** on the **RTX 3050 Ti (FP16)**!

| Level / Stage | Primary Choice | Fallback / Benchmark Co-Candidate | Action | Target Device | Est. Footprint |
| --- | --- | --- | --- | --- | --- |
| **L1 — Detect** | **`YOLO26n`** (512 or 416 px, NMS-free) exported via **OpenVINO Accuracy-Aware NNCF INT8** | `YOLO11n` OpenVINO INT8 @ 416/512; ORT Static INT8 `QOperator`; `K=2` ByteTrack + Sparse LK flow | **adopt existing S1/S2 weights** + add `openvino` detector plugin | **CPU** (i7-11800H, 4–6 threads) | ~3.3 MB IR / 0 MB VRAM |
| **L2 — Classify (`coffee`/`other`)** | **`ConvNeXt-Atto`** (~3.7M, Apache-2.0) + Temp Scaling + Energy/Cosine OOD gate | **BioCLIP v1** (`ViT-B/16`, MIT, zero-shot R2 baseline); **`MobileNetV4-Conv-Small`** (~3.8M, Apache-2.0) | **adopt** BioCLIP for Day-1 baseline; **fine-tune** ConvNeXt-Atto | **GPU FP16** (or CPU) | ~15 MB (~<100 MB VRAM) |
| **L3 — Segment (`leaf_area_px`)** | **`sam2.1_hiera_tiny`** (Apache-2.0, **single-frame image predictor**, no VOS memory bank) | **Light HQ-SAM** (~40 MB, Apache-2.0, sharper leaf edges); **EfficientSAM-Ti** (~40 MB, Apache-2.0) | **adopt** zero-shot (validate on BRACOT + RoCoLe polygons in R2) | **GPU FP16** (keyframe only) | ~150 MB (~0.25–0.5 GB VRAM) |
| **L4a — Disease** | **Multi-label `EfficientNet-B0` or `ConvNeXt-Tiny`** (Apache-2.0 `timm`, `BCEWithLogitsLoss`) on Stage-3-masked leaves | `ResNet-50` (`esgario/lara2018` MIT multi-task pattern); `MobileNetV2` | **train** on masked BRACOL + RoCoLe + BRACOT + deduped JMuBEN | **GPU FP16** | ~21–100 MB (~<0.3 GB VRAM) |
| **L4b — Severity** | **Two-track:** `smp.Unet(efficientnet-b0)` (MIT, pixel lesion % inside Stage 3 mask) + **multi-task ordinal head** cross-check for `uncertain` | **Day-1 baseline:** CIE $L^*a^*b^*$ + HSV + ExG inside Stage 3 mask (0 training needed) | **adopt** Lab/HSV Day-1; **train** `smp.Unet` once lesion masks audited in R2 | **GPU FP16** | ~25 MB (~<0.3 GB VRAM) |

- **Estimated combined co-resident GPU VRAM (L2 + L3 + L4 in FP16 + CUDA context):** ~1.2–1.8 GB (`to measure` — leaves comfortable headroom inside 4 GB VRAM!).
- **Licensing posture:** Stages L2, L3, L4a, L4b primary choices are all **Apache-2.0 / MIT** (we explicitly reject non-commercial weights: `eva02_large...inat21`, `EdgeSAM`, `SegFormer` official weights, `LeafNet`, `PlantSeg` for commercial weights). Only Stage L1 (`YOLO26n`/`YOLO11n`) carries **AGPL-3.0** (matching existing `leafbot-vision`); if a permissive Stage 1 license is ever required, `NanoDet-Plus` or `PP-PicoDet` (Apache-2.0) are the researched backups.
- **Codebase integration fit (`leafbot/core/`):** Existing `leafbot/core/registry.py` (`DETECTORS`, `TRACKERS`, `PREPROCESSORS`) and `leafbot/crops/selector.py` already isolate stage plugins via strict Pydantic configs. Pipeline v2 extends naturally with an `openvino` detector plugin + new optional registries (`CLASSIFIERS`, `SEGMENTERS`, `HEALTH_MODELS`) gated by `level: L1|L2|L3|L4`.

---

## Cross-Cutting Risks & What Must Be Measured on This Laptop

### Top Risks
1. **BIOS AVX-512 VNNI gating & thermal throttling (L1):** If BIOS disables AVX-512 VNNI or Windows throttles power, INT8 speedup shrinks — must check CPU flags and run 60 s sustained thermal tests.
2. **Error propagation across dependent layers (L1 -> L3 -> L4b):** Loose L1 boxes can cause SAM to merge overlapping leaves (inflating `leaf_area_px` -> under-reporting severity); lesion hole-out at necrotic edges shrinks `leaf_area_px` (-> over-reporting severity).
3. **Lab-to-field shift & species-disease confounding (L2 & L4):** BRACOL/CoLeaf are lab-captured, JMuBEN has ~58.5k pre-augmented near-duplicates, and `red_spider_mite` only exists in Robusta (`rocole`) while `miner`/`phoma`/`cercospora` come from Arabica (`bracol`/`jmuben`).
4. **Glare, shadows, and nutrient chlorosis (L4b):** Specular reflection on waxy coffee cuticles and CoLeaf nutrient chlorosis mimic early rust/necrosis; must include glare-pixel gating (`V > 0.95 & S < 0.15`) and `uncertain` status fallback.
5. **4 GB VRAM co-residency spikes:** Enabling SAM 2.1's VOS memory bank or running Stage 3/4 at large batch sizes risks OOM on RTX 3050 Ti.

### Measurements Required on This Laptop (All Currently `to measure`)
1. **CPU capability & L1 matrix:** Verify `avx512_vnni` flag; benchmark `YOLO26n` & `YOLO11n` at `imgsz ∈ {640, 512, 416, 384}` across ORT FP32, ORT Static INT8 (`QOperator`), OpenVINO FP32, and OpenVINO Accuracy-Aware NNCF INT8 with `num_threads ∈ {4, 6, 8}` (measure p50/p95 ms, val `mAP@0.5`, `mAP@0.5:0.95`, small-leaf recall, and 60 s sustained FPS).
2. **L1 frame-skip drift:** Measure box IoU drift and downstream crop hit-rate for `K=2` ByteTrack Kalman vs Sparse LK optical flow on real video.
3. **L2 zero-shot vs fine-tuned:** Measure BioCLIP v1 zero-shot vs fine-tuned ConvNeXt-Atto / MobileNetV4-Conv-Small latency (CPU & GPU FP16), Coffee Recall on held-out field leaves, **FPR@95TPR** / AUROC on unseen look-alikes (citrus, cocoa, weeds), and post-calibration ECE.
4. **L3 zero-shot mask quality & VRAM:** Measure `sam2.1_hiera_tiny`, `Light HQ-SAM`, and `EfficientSAM-Ti` Mask IoU, Boundary IoU, and `|pred_area - gt_area| / gt_area` on **BRACOT** (1,662 overlapping field polygons) and **RoCoLe** (1,560 diseased field polygons), plus encoder/decoder ms and peak VRAM on RTX 3050 Ti 4 GB.
5. **L4 field accuracy & co-residency stress test:** Measure masked vs unmasked multi-label disease macro-F1 on held-out field data, continuous severity MAE / RMSE / Lin's CCC, ordinal `0–5` QWK, lesion mask Dice/mIoU, and **simultaneous peak VRAM + end-to-end L4 live FPS** on RTX 3050 Ti (4 GB) + i7-11800H.

---

## Datasets Still Needed for Phase R2 (Input to Next Phase)

Already verified in `leafbot-vision` (`docs/DATA.md`): **`rocole`** (1,560 field Robusta + polygons + rust L1–L4 + mite), **`bracot`** (300 field Arabica canopy + 1,662 polygons), **`plantdoc`** (2,593 non-coffee crop leaves), **`blackgram`** (587 non-coffee leaves).

Still needed to acquire, audit, and/or annotate in **Phase R2**:

1. **BRACOL (clean archive/mirror, CC BY 4.0)** — 1,747 whole Arabica leaves + 2,147 symptom crops + 0–4 severity labels (Miner, Rust, Brown Spot/Phoma, Cercospora). *Action in R2:* locate an undamaged mirror (Mendeley v1 zip previously had a missing end-of-archive record) and verify whether pixel lesion masks are bundled or only derived severity CSVs.
2. **JMuBEN & JMuBEN2 (CC BY 4.0)** — ~58,549 Arabica disease crops (Healthy, Miner, Rust, Cercospora, Phoma). *Action in R2:* run mandatory pHash deduplication to eliminate augmented near-duplicates before any train/val split.
3. **`MaryPazRB/Paper_CLR_CV` (CC BY 4.0 masks)** — 1,285 field coffee leaf rust images + 606 pixel-level rust masks + 100 gold-standard eval masks. *Action in R2:* primary field pixel-level lesion segmentation & severity holdout dataset!
4. **CoLeaf-DB (CC BY 4.0)** — 1,006 coffee leaves with 9 nutrient deficiencies + healthy. *Action in R2:* audit as L2 `coffee` positives (chlorotic leaves) and L4 abiotic negative controls (preventing nutrient yellowing from triggering false rust alerts).
5. **Hard look-alike & field-weed negatives for L2 `other` / unseen OOD validation (CC BY 4.0):**
   - **DeepWeeds** (17,509 in-situ field weed images, 8 species — training negatives)
   - **Citrus leaf dataset** (Mendeley CC BY 4.0 — glossy elliptical look-alike; hold out for OOD eval)
   - **Cocoa leaf dataset** (e.g., *CocoaSwolSet*, Mendeley — agroforestry look-alike; verify exact license & hold out for OOD eval)
6. **Small local field validation subset (~50–100 frames, self-annotated):** Overlapping, shaded canopy coffee leaves from the target camera with leaf masks + lesion masks, to close the single-leaf/lab bias in public datasets and measure true overlapping `leaf_area_px` & severity CCC.
7. *(Evaluation-only, DO NOT train redistributable weights)* **PlantSeg (`CC BY-NC-ND 4.0`)** coffee-leaf-rust subset — optional read-only benchmark only if license permits internal evaluation.
