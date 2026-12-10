# Leafbot Vision — Model Cards (Pipeline v2)

Every number, threshold, and SHA-256 digest below is traced to a measured artifact file (`metrics.json`, `test_metrics.json`, `sha256.json`, or direct file hash). Anything without a measured source is explicitly marked **`not measured`**.

---

## 1. L1 Leaf Detector — YOLO26n 512 OpenVINO INT8

| Field | Value |
| --- | --- |
| **Role** | Stage 1 (L1) single-class `leaf` bounding-box detector |
| **Architecture** | Ultralytics YOLO26n, single class `leaf`, NNCF PTQ INT8 OpenVINO IR |
| **Input & Preprocess** | `512×512` RGB letterbox (`0..1` float); pipeline `preprocess: none` |
| **Thresholds & Calibration** | Detector `conf: 0.25`, `iou: 0.65`; temperature-scaled `calibrator.json`, operating `accept_threshold: 0.55` |
| **Training Data & Licenses** | `wsl_v2` combined detection set (`3,519` train / `503` val / `1,006` locked test): PlantDoc (`CC BY 4.0`), RoCoLe (`CC BY 4.0`), BRACOT (`CC BY 4.0`), BlackGram (`CC BY 4.0`). Model weights inherit Ultralytics **AGPL-3.0**. |
| **Validation Metrics (`wsl_v2` val, `n=503`, `1,288` GT boxes, seed 42)** | `mAP@0.5 = 0.8274`, `mAP@0.5:0.95 = 0.5799` (FP32 was `0.6042`), `recall_small = 0.4273` (FP32 was `0.4545`), at `0.55`: precision `0.8452`, recall `0.6995`, F1 `0.7655` (`metrics.json`, `2026-12-05-i1-fast-detect/fix-01.md`). |
| **Locked Test Split** | **Not measured** (locked `wsl_v2` test split untouched). |
| **CPU Latency** | Sustained 60 s full L1 pipeline (`640×480` MP4, 6 threads `LATENCY`): **`51.75 FPS`**, mean `19.33 ms`, p95 `28.46 ms` (`detector` mean `12.12 ms`; `2026-12-05-i1-fast-detect/fix-01.md`). On 13 webcam snapshots (`bench_l2_l4.json`): detector mean `15.35 ms`, median `13.15 ms`. |
| **File SHA-256 (`yolo26n_512_ov_int8/`)** | `model.xml` (`748,594 B`): `7944d6aafd382da502b8108d4f644ab34a39b3f0fb8cc9ad1af061609d7c46f7`<br>`model.bin` (`2,500,784 B`): `44e00fff8e0858e90233a59e3014bb8dce6ac0c4db0d2e4ede8af0becaf8d5c5`<br>`calibrator.json` (`268 B`): `c0457551dec6b0516c6bdabd6a378fa99a05dcda1d632b4cafdd43e66bf97f72` |
| **Intended Use & Limits** | Real-time CPU leaf proposal generator for L1–L4. Single-class `leaf` only (cannot distinguish coffee from non-coffee or indoor green distractors on its own — pair with L2 `onnx_species` or `LeafnessGuard`). INT8 drops `mAP@0.5:0.95` by `-0.0243` and `recall_small` by `-0.0272` vs FP32. Single seed; cross-domain field recall not measured. |

---

## 2. L2 Species Classifier — I2 MobileNetV4-Conv-S (`mnv4_s42`)

| Field | Value |
| --- | --- |
| **Role** | Stage 2 (L2) `coffee` vs `other` leaf crop verifier (`onnx_species`) |
| **Architecture** | `timm` `mobilenetv4_conv_small` (pretrained `timm/mobilenetv4_conv_small.e2400_r224_in1k`, 1 logit -> sigmoid `p_coffee`), ONNX opset 17 (`9,950,144 B`) |
| **Input & Preprocess** | `224×224` RGB (`cv2.INTER_AREA`), ImageNet mean/std in `0–255` (`leafbot/runtime/v2_models.py`) |
| **Classes & Thresholds** | `coffee` if `p >= 0.818` (val max balanced accuracy); `uncertain` if `0.5 <= p < 0.818` (`SPECIES_UNCERTAIN`); `other` if `p < 0.5` (`NON_COFFEE`). |
| **Training Data & Licenses** | `i2_species` (`10,342` train / `2,183` val / `2,160` test, `datasets/derived/i2_species_card.yaml`). Coffee (`CC BY 4.0`): BRACOL, RoCoLe, BRACOT, CoLeaf, JMuBEN, JMuBEN2. Other: Citrus Lemon (`CC BY 4.0`), CocoaSwolSet (`CC BY 4.0`), DeepWeeds (`CC BY 4.0` images / Apache-2.0 code), COCO 2017 val DEV crops (per-image Flickr CC licences incl. NC/ND — do not redistribute derived crops). |
| **Metrics (seed 42)** | **Val (`n=2,183`):** acc `0.9991`, F1 `0.9990`, AUROC `1.0000`; field-only (`n=1,443`): acc `0.9986`, F1 `0.9984`.<br>**Test one-shot (`n=2,160`):** acc `0.9986` (CI `0.9968–1.0000`), F1 `0.9985` (`0.9967–1.0000`); field-only (`n=1,429`): acc `0.9979` (`0.9951–1.0000`), F1 `0.9975` (`0.9943–1.0000`). |
| **CPU Latency** | ONNX Runtime CPU (`bench_l2_l4.json`): mean `3.52 ms`, median `3.49 ms`, p95 `4.54 ms` (batch-1 export bench: `2.72 ms` median). |
| **SHA-256 (`i2/mnv4_s42/sha256.json`)** | `model.onnx`: `e9e9ec9f83e1031bcfcbf30ffa0ac7c68d647ea84fa80ad32fb63995753ca5cf` |
| **Intended Use & Limits** | Gates non-coffee leaves and background false positives before L3/L4. **Major caveat (P6 tripwire):** near-perfect in-domain score likely reflects source style differences despite plain-border background swapping; **cross-domain field accuracy is not measured**. Single seed. |

---

## 3. L3 Leaf Segmenter — I3 U-Net ResNet18 (`unet_r18_s42`)

| Field | Value |
| --- | --- |
| **Role** | Stage 3 (L3) box-prompted leaf instance segmenter (`onnx_unet_box`) |
| **Architecture** | `segmentation_models_pytorch` `Unet(encoder="resnet18", in_channels=4, classes=1)` (ImageNet encoder init), ONNX opset 17 (`57,330,326 B`) |
| **Input & Preprocess** | Per-box padded crop (`pad_frac=0.15`), `256×256` RGB (`PIL.Image.BILINEAR`, ImageNet mean/std in `0–255`) concatenated with binary float32 box prompt channel; output sigmoid upsampled via `cv2.INTER_LINEAR`, threshold `0.5`. |
| **Quality & Rejection** | `mask_quality = mean(prob)` inside foreground mask; rejects `leaf_area_px < 200` (`SMALL_MASK_AREA`) or `mask_quality < 0.5` (`LOW_MASK_QUALITY`). |
| **Training Data & Licenses** | `i3_leafmask` (`4,147` train / `559` val / `553` test, `datasets/derived/i3_leafmask_card.yaml`). All sources `CC BY 4.0`: BRACOL (`500` real 3-class masks + `868` train-only Otsu pseudo), RoCoLe (`1,558` real polygons), BRACOT (`1,662` real polygons), CoLeaf (`671` train-only Otsu pseudo). Val/test use real masks only. |
| **Metrics (seed 42, jittered GT boxes)** | **Val (`n=559`):** mIoU `0.9561` (BRACOL `0.9857`, BRACOT `0.9573`, RoCoLe `0.9462`) vs GrabCut `0.6238`.<br>**Test one-shot (`n=553`):** mIoU **`0.9554`** (CI `0.9519–0.9586`) vs GrabCut `0.6275` (`0.6020–0.6503`), diff `+0.3279` (`0.3052–0.3525`). |
| **CPU Latency** | ONNX Runtime CPU (`bench_l2_l4.json`): mean `66.69 ms`, median `67.50 ms`, p95 `87.63 ms` (batch-1 export bench: `60.37 ms` median; batch-8: `433.9 ms`). Scheduled L3 (`every_n_frames=15`): `51.12 FPS`. |
| **SHA-256 (`i3/unet_r18_s42/sha256.json`)** | `model.onnx`: `45028f6ef98107ea44925659a081f465156cffa29a8a5cb02876b1029ce06d27` |
| **Intended Use & Limits** | Isolates leaf pixels inside each detected coffee box. Evaluated on jittered ground-truth boxes; **IoU on live detector boxes is not measured** (no pixel GT on webcam clips). Trained on coffee leaves only; outputs binary leaf mask only (no lesion channel). Single seed. |

---

## 4. L4 Disease Assessor — I4 ConvNeXt-Atto (`cnatto_s42`)

| Field | Value |
| --- | --- |
| **Role** | Stage 4 (L4) multi-label coffee disease classifier (`onnx_disease`) |
| **Architecture** | `timm` `convnext_atto` (pretrained `timm/convnext_atto.d2_in1k`, 6 sigmoid outputs, partial-label masked BCE with `pos_weight`), ONNX opset 17 (`13,558,802 B`) |
| **Input & Preprocess** | `256×256` RGB crop (`cv2.INTER_AREA`, unmasked background matching training), ImageNet mean/std in `0–255` |
| **Classes & Val-F1 Thresholds** | `healthy` (`0.049`), `rust` (`0.865`), `leaf_miner` (`0.796`), `cercospora` (`0.828`), `phoma` (`0.790`), `red_spider_mite` (`0.792`). Active infectious classes take priority over `healthy`. |
| **Severity Scale** | **BRACOL native grade `0–4`** (never mapped to 0–5); train-fit lesion-% cut points `[0.38, 4.57, 9.98, 14.14]`. |
| **Training Data & Licenses** | `i4_disease` (`3,691` train / `794` val / `786` test, `datasets/derived/i4_disease_card.yaml`). All sources `CC BY 4.0`: BRACOL, RoCoLe, CoLeaf, JMuBEN, JMuBEN2. |
| **Metrics (seed 42)** | **Val (`n=794`):** macro AP `0.9164`, macro F1 `0.8677`.<br>**Test one-shot (`n=786`):** direct macro AP `0.9127`, direct macro F1 `0.8362` (macro CI omitted due to RV01-2 defect in `test_metrics.json`). Per-class test F1 (95% CI) / AP:<br>• `healthy` (`n_pos=162`): `0.942` (`0.914–0.965`) / `0.986`<br>• `rust` (`n_pos=265`): `0.913` (`0.887–0.938`) / `0.985`<br>• `leaf_miner` (`n_pos=115`): `0.904` (`0.857–0.942`) / `0.968`<br>• `phoma` (`n_pos=78`): `0.930` (`0.886–0.970`) / `0.990`<br>• `cercospora` (`n_pos=57`): `0.685` (`0.593–0.762`) / `0.857`<br>• `red_spider_mite` (`n_pos=25`): `0.643` (`0.489–0.771`) / `0.692`<br>**BRACOL 0–4 mask severity (test, `n=76`):** acc `0.868`, MAE `0.132`, QWK `0.917`, Spearman `0.901`. |
| **CPU Latency** | ONNX Runtime CPU (`bench_l2_l4.json`): mean `19.41 ms`, median `18.20 ms`, p95 `28.52 ms` (batch-1 export bench: `15.81 ms` median). Scheduled L4 (`every_n_frames=15`): `46.40 FPS`. |
| **SHA-256 (`i4/cnatto_s42/sha256.json`)** | `model.onnx`: `2b81eb43206c66408fd2795020fa0ba3cb3112a6f3f85080640290bcc3023821` |
| **Intended Use & Limits** | Multi-label disease screening on confirmed coffee leaf crops. **Severity is `n/a` live** until a pixel-level lesion segmenter is trained. Trained heavily on plain-background lab leaves (BRACOL/CoLeaf) and 128 px patches (JMuBEN); **field video disease accuracy is not measured**. `red_spider_mite` (RoCoLe-only, 25 test positives) and `cercospora` have weak recall/wide CIs. Single seed. |
