# Fix Round 1 Report — `2026-12-05-r1-research`

- **Worktree:** `<workspace>\leafbot-vision-r1` (branch `phase/r1-research`, base `060cacd`)
- **Edited file:** `docs/research/pipeline_v2_research.md` (no code changes, no installs, no downloads, no commits)
- **Addressed findings:** `RV01-001`, `RV01-002`, `RV01-003` from `review-01.md`

---

## Fixes Applied

### RV01-001 (MAJOR) — Replaced all `vertexaisearch` grounding redirects with canonical final URLs
- Extracted all **81 unique `vertexaisearch.cloud.google.com/grounding-api-redirect/...` URLs (83 occurrences)** from `docs/research/pipeline_v2_research.md` and resolved every redirect hop via a Python `urllib` script (inspecting `Location` headers across hops). All **81/81** resolved to destination URLs (`STILL_VERTEX: 0`).
- Audited every resolved destination URL and cleaned up broken, timed-out, bot-blocked, or mis-grounded links:
  - **Broken HTTP 404** (`huggingface.co/imageomics/bioclip-2/tree/refs%2Fpr%2F1`) → replaced with live canonical `https://huggingface.co/imageomics/bioclip-2/tree/main` (HTTP 200).
  - **Gitee SSL timeout** (`gitee.com/paddlepaddle/PaddleDetection/.../picodet/README_en.md`) → replaced with GitHub mirror `https://github.com/PaddlePaddle/PaddleDetection/blob/develop/configs/picodet/README_en.md` (HTTP 200).
  - **Unreachable Medium post** (`medium.com/@gkhndmn4/yolov10-performance-with-openvino-e798eed252f8`, connection reset) → removed the unverified YOLOv10n CPU latency range (`~35–55 ms / ~40–75 ms`), kept official `https://docs.ultralytics.com/models/yolov10` (HTTP 200), and marked YOLOv10n CPU latency `unverified / to measure`.
  - **Mis-grounded MDPI *Water* URL** (`www.mdpi.com/2073-4441/10/11/1634`, HTTP 403) on Classical Color-Space Lesion Thresholding → removed the link and the unverified `75–88%` figure, marked non-interactive field accuracy `unverified / to measure`, and retained the verified Leaf Doctor APS citation (`https://doi.org/10.1094/PDIS-03-15-0319-RE`).
  - **Bot-blocked / secondary mirrors replaced with canonical DOIs / official docs (all verified HTTP 200):**
    - ResearchGate (Esgario et al. 2020) → `https://arxiv.org/abs/1907.11561` + `https://doi.org/10.1016/j.compag.2019.105162`
    - ResearchGate (Bock, Chiang & Del Ponte 2022) → `https://link.springer.com/article/10.1007/s40858-021-00439-z`
    - FHSU thesis mirror (Esgario et al. 2022) → `https://doi.org/10.1016/j.inpa.2021.01.004`
    - Intel developer article 403 → `https://docs.openvino.ai/2024/openvino-workflow/running-inference/optimize-inference/precision-control.html`
    - Preprints.org 403 (QWK metric) → `https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html`
    - Unofficial SAM2 mirrors / `/blame/` URL / AlphaSignal / renamed `CASIA-IVA-Lab` → official `facebookresearch/sam2`, `huggingface.co/facebook/sam2.1-hiera-{tiny,small}`, `huggingface.co/timm/ViT-B-16-SigLIP`, `huggingface.co/timm/efficientnet_b0.ra_in1k`, `github.com/CASIA-LMC-Lab/FastSAM`.

### RV01-002 (MINOR) — Replaced training-time mAP with `runs/eval` val numbers (503 images, single-seed)
- Removed all occurrences of Ultralytics training-time mAP (`0.8545`, `0.8534`, `0.8441` — grep count now `0`).
- Updated Section 0 (lines 27–28) and the T1 table (`YOLO11n`, `YOLO26n`, `YOLOv8n`, and `Input Resolution Scaling` rows, lines 39–46) with the exact `runs/eval` (val, 503 images, **single-seed**) `mAP@0.5` figures:
  - `YOLO26n`: 640 `0.8095`, 512 `0.8141`, 416 `0.8102`
  - `YOLO11n`: 640 `0.8158`, 512 `0.8066`, 416 `0.8037`
  - `YOLOv8n`: 640 `0.8190`

### RV01-003 (MINOR) — Qualified the local ONNX CPU latency (`89–128 ms`)
- Updated both occurrences (Section 0 line 27 and T1 `YOLO11n` row line 39) to explicitly state that `89–128 ms` was observed in the web demo **measured under load while GPU training was running and including 12–16 MP inputs (not a clean benchmark)**, and marked the clean 640x480 single-frame CPU baseline as **`to measure`**.

---

## Verification Evidence

### 1. Exact `vertexaisearch` Grep Count
```powershell
$c = (Select-String -Path '<workspace>\leafbot-vision-r1\docs\research\pipeline_v2_research.md' -Pattern 'vertexaisearch' -AllMatches).Count; Write-Host "VERTEXAISEARCH_MATCH_COUNT=$c"
```
Output:
```text
VERTEXAISEARCH_MATCH_COUNT=0
```

### 2. Full Report Audit & Link Reachability Check
```text
GREP_VERTEXAISEARCH: 0
GREP_GROUNDING_REDIRECT: 0
GREP_OLD_TRAIN_MAPS: 0
GREP_NEW_EVAL_MAPS: {'0.8095': 3, '0.8141': 3, '0.8102': 3, '0.8158': 4, '0.8066': 3, '0.8037': 3, '0.8190': 3}
GREP_SINGLE_SEED: 6
GREP_UNDER_LOAD: 2
GREP_12_16_MP: 2
TOTAL_UNIQUE_URLS: 98
HTTP_2XX_3XX: 93 NON_2XX: 5
```
The 5 non-2xx responses from automated `urllib` GETs are all valid canonical endpoints:
- 3 registered publisher DOIs behind Cloudflare/Wiley bot-blocking: `https://doi.org/10.1094/PDIS-03-15-0319-RE`, `https://doi.org/10.1094/PHYTO-11-23-0435-LE`, `https://doi.org/10.1111/j.1365-3059.2011.02472.x` (Capucho et al. remains explicitly marked paywall `unverified`).
- 1 canonical Intel ARK SKU page behind Akamai bot-blocking (`intel.com/.../sku/213803/...`), paired alongside Notebookcheck (HTTP 200).
- 1 transient `HTTP 429` rate limit from 16-way parallel requests to `https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/resnet.py` (confirmed HTTP 200 in prior pass).

### 3. Clean Worktree Check
```text
$ git -C <workspace>\leafbot-vision-r1 status -s
?? docs/research/
?? docs/superpowers/handoffs/2026-12-05-r1-research/
?? general-pipeline.md
```
No tracked files modified, no code changes, no commits/pushes/tags/merges.
