# Phase R3 Research Report: Handcrafted "Leaf-ness" Priors, Guards & Hard-Negative Evaluation

- **Branch / Worktree:** `phase/r3-leaf-priors` (base `main` `58a31f7`)
- **Constraints Honored:** **Zero training, zero model modifications, zero access to locked test splits (`wsl_v2` `coco_test.json` and Part C negative `test` half are strictly untouched), zero commits.** All Part B rule thresholds were fitted strictly on `wsl_v2` **TRAIN** detections and evaluated on **VAL**; all Part C FPPI measurements ran strictly on the **`dev`** half (`50%`) of the negative benchmark.
- **Trigger:** Boss webcam testing of the single-class `leaf` detectors (`YOLO11n` / `YOLO26n`, trained on `PlantDoc + RoCoLe + BRACOT + blackgram` with zero non-plant background images) exposed high false-positive rates on everyday indoor/webcam scenes.

---

## 1. Executive Summary & Decision Table

### Headline Takeaways
1. **How bad is the non-leaf false-positive problem before any guard (Part C, public COCO 2017 `dev` half, `n = 1,250` non-leaf images + `86` potted-plant images; does NOT measure the boss's webcam directly):**
   - At the L1 calibrated operating threshold (`score_cal >= 0.55`):
     - **Shipped `YOLO11n 640 ONNX FP32`:** **`0.489 FPPI`** (`39.5%` of indoor/people images emit `>= 1` false leaf box, max `5` boxes/image) on `easy` indoor scenes and **`0.504 FPPI`** (`41.2%` image FPR) on `hard` green non-leaf scenes (`0.492 FPPI` combined; `1.774 FPPI` / `80.2%` image FPR at raw `conf >= 0.25`).
     - **Selected `YOLO26n 512 OpenVINO INT8`:** cuts non-leaf FPs nearly in half relative to `YOLO11n`, yet still fires at **`0.256 FPPI`** (`21.3%` image FPR) on `easy` indoor scenes and **`0.320 FPPI`** (`28.0%` image FPR) on `hard` green non-leaf scenes (`0.269 FPPI` combined; `0.784 FPPI` / `51.8%` image FPR at `conf >= 0.25`).
2. **Why handcrafted colour/shape/texture rules alone cannot solve the problem (Parts A, B, and C):**
   - **Plain green thresholds pass hundreds of non-plant scenes (Part C harvest evidence):** Scanning `3,014` non-plant COCO 2017 val images (excluding all plant, food, wildlife, and park classes), **`706 / 3,014` (23.4%)** pass `hsv_green_frac >= 0.05`, **`485 / 3,014` (16.1%)** pass `hsv_green_frac >= 0.10`, and **`1,082 / 3,014` (35.9%)** pass `exg_otsu_frac >= 0.10` (green walls, clothing, buses, signs, sports courts, toys, glass).
   - **Hard green cutoffs fail on plant scenes & hurt diseased leaves (Part B, `wsl_v2` val):** In-domain FPs on plant photos are `~70%` background/unlabeled foliage (`IoU < 0.1`) and `~28–33%` partial/mislocalized boxes, which are **actually greener than TPs** (`YOLO26n` val `hsv_green_frac` median `0.921` FP vs `0.884` TP; `AUROC = 0.445`) because diseased coffee/crop TPs carry orange rust, brown Cercospora/Phoma necrosis, and yellow chlorosis. Mask-free green-blob shape proxies (`blob_solidity`, `blob_ellipse_iou`, `blob_ellipse_eccentricity`) sit near chance (`AUROC 0.50–0.56`).
3. **Recommended Layered Solution (Zero-Retraining Guard + Future Retraining):**
   - **Immediate training-free layer (`LeafnessGuard`, Section 5):** Combine **ByteTrack temporal hit-streak confirmation (`min_hits >= 2..3`) + EMA smoothing** (kills 1-frame webcam flicker at `~0.33 ms/frame`) + **soft box-level plausibility & broad dual-zone foliar chromaticity** (`Lab a* < -4 OR b* > 12` / HSV `H ∈ [10, 95]` — protecting yellowed/rusted leaves while softly penalizing gray/blue/skin indoor FPs!) + **L2 `ConvNeXt-Atto` / `BioCLIP` crop verifier** (already scheduled in Phase I2, catches green non-leaf look-alikes that colour cannot reject).
   - **Highest-leverage permanent fix (when training is allowed):** Add **5–10% empty-label non-leaf background images** (drawn from our Part C `dev` half + Open Images negatives, keeping `test` half strictly locked) during YOLO fine-tuning (`0 ms` inference overhead!).

### Decision Table: Priors & Guards Evaluated

| Prior / Guard Mechanism | Expected FP Reduction | Measured / Cited CPU Cost | Recall Risk (Incl. Diseased Yellow/Brown Leaves) | Needs Training? | Decision |
| --- | --- | --- | --- | --- | --- |
| **Hard green-only colour gate** (`ExG`, `ExGR`, narrow HSV green) | Moderate on indoor non-green (`easy`); **poor on green non-leaf (`hard`)** (`23.4%` of non-plant COCO passes `hsv >= 0.05`); `0%` on `wsl_v2` val | `~0.5–1.5 ms` / 5 crops (at `640×480`; `4.54 ms/box` on 12 MP full-res crops incl. resize) | **HIGH** — drops chlorotic, senescent, rust-orange, and brown necrotic coffee leaves ([Barbedo 2016](https://doi.org/10.1016/j.biosystemseng.2016.01.017); Part B `AUROC 0.445`) | No | **skip** (as hard rule) |
| **Soft dual-zone foliar chromaticity** (`Lab a*/b*` + wide HSV `H∈[10,95]` green+yellow+rust union) | Moderate–High on achromatic/blue/gray/skin indoor FPs; low on green objects | `~0.5–1.5 ms` / 5 boxes on `640×480` | **LOW** if used as a **soft penalty / `uncertain` trigger** with wide yellow/brown band | No (fit weights/thresholds on train+dev) | **adopt** (inside `LeafnessGuard`) |
| **Texture / venation priors** (`laplacian_var`, Gabor `vein_response`, `edge_density`, structure tensor, LPQ) | Low–Moderate (`AUROC 0.62–0.67` on `wsl_v2` val bg FPs; helps reject blurry/flat walls) | `~3.12 ms/box` (`~15.6 ms` / 5 boxes) for all 5 texture ops; `<1 ms` / 5 boxes for `laplacian_var` + Sobel only | **MODERATE** under camera motion blur or `< 40 px` distant leaves ([Ojansivu & Heikkilä 2008](https://doi.org/10.1007/978-3-540-69905-7_27)) | No | **try** (`laplacian_var` / Sobel soft cue only; **skip** LBP/GLCM/FFT) |
| **Mask-free shape priors** (aspect ratio, area ratio, green-blob solidity, ellipse fit, apex/base) | **Very low** for blob shape (`AUROC 0.50–0.56` on `wsl_v2` val); moderate for **`box_area_ratio` (`AUROC 0.75–0.80`)** | `<0.1 ms` for box geometry; `~3.28 ms/box` for blob morphology + `fitEllipse` | **HIGH** for apex/base/solidity hard rules on occluded, curled, foreshortened, or insect-damaged leaves ([Scharr et al. 2016](https://doi.org/10.1007/s00138-015-0737-3)) | No | **adopt** box plausibility bounds; **skip** mask-free apex/base/blob rules pre-L3 (defer shape sanity to L3 SAM masks) |
| **Temporal consistency (`ByteTrack` `min_hits >= 2..3` + EMA confidence)** | **High** on transient 1-frame webcam flicker FPs; low on persistent static background objects | **`~0.33 ms/frame`** (measured in Phase I1 full-L1 benchmark) | **LOW** (`k-1` frame startup delay only; preserves diseased leaves 100%) | No | **adopt** (immediate, already in `Pipeline`) |
| **Second-stage crop verifier** (`L2 ConvNeXt-Atto` / `MobileNetV3-Small` ONNX, or frozen `DINOv2-S` / `BioCLIP` probe) | **HIGH** on BOTH `easy` indoor AND `hard` green non-leaf look-alikes (semantic features beat colour) | `~15–35 ms` / 5 crops CPU (`MobileNetV3-Small` `[unverified]`); `<15 ms` GPU FP16 (`ConvNeXt-Atto`); `~112 ms/crop` `MobileCLIP-S0` CPU | **LOW** if trained with diseased/chlorotic coffee positives (`RoCoLe`, `BRACOL`, `CoLeaf`) | **Yes** (`ConvNeXt-Atto` / `MobileNetV3`); **No** (`BioCLIP` / `MobileCLIP` zero-shot) | **adopt** (wired naturally via Phase I2 `L2` classifier!) |
| **Training with 5–10% empty-label hard-negative images** (from Part C `dev` half + Open Images) | **HIGH** across both `easy` indoor and `hard` green non-leaf scenes | **`0.0 ms`** extra inference latency | **LOW** if `<= 10%` of train split and strictly leaf-free ([Ultralytics Training Tips](https://docs.ultralytics.com/guides/model-training-tips/)) | **Yes** (next training phase, NOT run in R3) | **adopt** (top priority once training resumes) |

---

## 2. Part A: Literature & Practice Review

### A1. Colour Priors for Plant/Leaf Segmentation & Verification (RGB-Only)

Let $R, G, B \in [0, 255]$ and normalized chromaticity $r, g, b = \frac{R, G, B}{R+G+B}$ ([Woebbecke et al., 1995](https://doi.org/10.13031/2013.27838); [Meyer & Camargo Neto, 2008](https://doi.org/10.1016/j.compag.2008.03.009)):
- **ExG (`2g - r - b` or integer `2G - R - B`):** Fastest vegetation index; top-ranked crop-vs-soil index with Otsu/OBIA (`87.7–92.0%` UAV accuracy at 30 m; [Torres-Sánchez et al., 2015](https://doi.org/10.1016/j.compag.2015.03.019)). Unnormalized `ExG` drops under canopy shadows and auto white-balance (AWB) shifts ([Hamuda et al., 2016](https://doi.org/10.1016/j.compag.2016.04.024); [Riehle et al., 2020](https://doi.org/10.1016/j.compag.2019.105201)).
- **ExGR (`ExG - ExR = 3g - 2.4r - b`):** Built-in zero threshold (`ExGR > 0`), reaching `~0.88` quality factor on crop residue ([Meyer & Camargo Neto, 2008](https://doi.org/10.1016/j.compag.2008.03.009)), **but** its heavy `-2.4r` penalty aggressively rejects yellow, orange, and brown diseased leaf tissue ([Barbedo, 2016](https://doi.org/10.1016/j.biosystemseng.2016.01.017); [Serouart et al., 2022](https://doi.org/10.34133/2022/9803570)).
- **CIVE (`0.441r - 0.811g + 0.385b + 18.78745`), VEG (`G / (R^0.667 B^0.333)`), NGRDI (`(G-R)/(G+R)`), GLI (`(2G-R-B)/(2G+R+B)`):** `VEG` matches `ExG` accuracy ([Hague et al., 2006](https://doi.org/10.1007/s11119-005-6787-1); [Torres-Sánchez et al., 2015](https://doi.org/10.1016/j.compag.2015.03.019)) but fractional powers are slower and unstable at $R=0$ or $B=0$ ([Guijarro et al., 2011](https://doi.org/10.1016/j.compag.2010.09.013)); `CIVE` ([Kataoka et al., 2003](https://doi.org/10.1109/AIM.2003.1225492)), `NGRDI` ([Hunt et al., 2005](https://doi.org/10.1007/s11119-005-2324-5)), and `GLI` ([Louhaichi et al., 2001](https://doi.org/10.1080/10106040108542184)) all share the same green-only blind spot on chlorotic/senescent leaves.
- **Color Spaces (OpenCV 8-bit, [OpenCV Color Conversions](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html)):**
  - **CIE $L^*a^*b^*$ (`a = a* + 128`, `b = b* + 128`):** Decouples luminance from chroma; `$a^* < 0$` captures green chlorophyll while `$b^* > 0$` captures yellow chlorosis/senescence and `$a^* \ge 0, b^* > 0$` captures orange-brown rust pustules ([Serouart et al., 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9680505/); [Esgario et al., 2020](https://doi.org/10.1016/j.compag.2019.105162); [Parraga-Alava et al., 2019](https://doi.org/10.1016/j.dib.2019.104414)).
  - **HSV & YCrCb:** Adaptive HSV bounds achieved `99.04%` precision / `98.91%` recall in uniform field canopies ([Hamuda et al., 2017](https://doi.org/10.1016/j.compag.2016.11.021)), and `Cr` Otsu reached `~0.98` F-measure on mango leaves ([Prasetyo et al., 2017](https://doi.org/10.1109/ICSTC.2017.8011860)), while `2Cg - Cb - Cr` ran in `10.85 ms` at `320×237` on Core i7 ([Liao et al., 2018](https://doi.org/10.3390/agronomy8110269)).
- **Failure Modes & Literature Remedy:** Specular glare on waxy leaves clips `R≈G≈B≈255` (`ExG→0, S→0`, carving holes; [Hamuda et al., 2016](https://doi.org/10.1016/j.compag.2016.04.024)), green non-plants (clothes, walls, plastic, algae/moss) fool every pixel-level green index ([Serouart et al., 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9680505/)), and diseased coffee tissue (rust, Cercospora, Phoma, chlorosis) drops green indices sharply ([Barbedo, 2016](https://doi.org/10.1016/j.biosystemseng.2016.01.017)). Papers mitigate recall loss via **dual-zone $L^*a^*b^*$ (`a*<0` OR `b*>0`)** or **CNN mask first, colour features second** (`SegVeg`, [Serouart et al., 2022](https://doi.org/10.34133/2022/9803570)).

### A2. Texture, Venation & Lightweight Second-Stage Crop Verifiers

- **Handcrafted Texture & Vein Descriptors:**
  - **Gabor filter banks** ([OpenCV `getGaborKernel`](https://docs.opencv.org/master/d7/dbd/group__imgproc.html); [Arrasco et al., 2018](https://doi.org/10.1109/LA-CCI.2018.8625221)) and **structure-tensor orientation coherence** $C = (\lambda_1 - \lambda_2)/(\lambda_1 + \lambda_2)$ ([Rezakhaniha et al., 2012](https://doi.org/10.1007/s10237-011-0325-z); [Liu et al., 2024](https://arxiv.org/abs/2405.10041)) capture anisotropic venation ridges when crops are sharp and `>= 100 px`.
  - **LBP** ([Ojala et al., 2002](https://doi.org/10.1109/TPAMI.2002.1017623)), **GLCM** ([Haralick et al., 1973](https://doi.org/10.1109/TSMC.1973.4309314)), and raw **FFT** degrade severely under webcam motion blur, `40×40–150×150` crop downscaling, and JPEG `8×8` blocking ([Wäldchen & Mäder, 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6003396/) `[unverified exact 40x40 drop]`). **Local Phase Quantization (LPQ)** replaces LBP when blur invariance is required ([Ojansivu & Heikkilä, 2008](https://doi.org/10.1007/978-3-540-69905-7_27)), while **HOG** ([Dalal & Triggs, 2005](https://doi.org/10.1109/CVPR.2005.177)) preserves coarse silhouette/midrib gradients. Colour+texture fusion improves leaf-vs-background separation over colour alone ([Kadir et al., 2013](https://arxiv.org/abs/1401.4447); [Zhang et al., 2020](https://doi.org/10.3390/agronomy10070972)).
- **Lightweight Second-Stage Crop Verifiers ("Is This a Leaf?"):**
  - **Zero-shot frozen VLMs (no training):** Pre-compute text embeddings once ([OpenCLIP](https://github.com/mlfoundations/open_clip)). **MobileCLIP-S0** (`53.8M` total, `11.4M` vision; [Vasu et al., 2023](https://arxiv.org/abs/2311.17049); [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip)) runs `~112 ms/crop` ONNX CPU FP32 ([mobileclip2-s0-onnx](https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx)); **BioCLIP v1** (`ViT-B/16`, `~86M` vision, `+16–17%` over CLIP on biological taxa; [Stevens et al., 2023](https://arxiv.org/abs/2311.18803); [imageomics/bioclip](https://huggingface.co/imageomics/bioclip)) and **SigLIP-Base** ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343); [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)) are heavier (`~100–200 ms` CPU `[unverified]`, fast on RTX 3050 Ti GPU).
  - **Frozen self-supervised linear probe:** **DINOv2-Small** (`ViT-S/14`, `22.1M` params; [Oquab et al., 2023](https://arxiv.org/abs/2304.07193); [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small)) yields strong part-aware embeddings for a tiny logistic/cosine verifier (`~25–80 ms` CPU `[unverified]`).
  - **Tiny trained CNN verifiers:** **MobileNetV3-Small** (`2.54M` params, `0.06 GMACs`; [Howard et al., 2019](https://arxiv.org/abs/1905.02244); [torchvision](https://pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html)), **ShuffleNetV2 1.0×** (`2.28M`, `0.15 GMACs`; [Ma et al., 2018](https://arxiv.org/abs/1807.11164)), and **ConvNeXt-Atto** (`3.7M`, `0.55 GFLOPs`; [Woo et al., 2023](https://arxiv.org/abs/2301.00808); [timm](https://huggingface.co/timm/convnext_atto.d2_in1k)) run in single-digit ms/crop on ONNX/OpenVINO CPU `[unverified exact Leafbot ms]` and `<15 ms / 5 crops` on GPU FP16 — and Leafbot's Phase I2 `L2` classifier (`ConvNeXt-Atto`) can absorb non-leaf rejection directly!

### A3. Shape Priors (Contour, Apex/Base, Midrib) & Soft vs. Hard Scoring

- **Classic Leaf Morphometrics:** Flavia extracted 12 morphological features (aspect ratio, circularity $4\pi A/P^2$, rectangularity, narrow/smooth factors; [Wu et al., 2007](https://arxiv.org/abs/0707.4289)); extended by solidity $A/A_{\text{hull}}$ ([OpenCV](https://docs.opencv.org/4.x/d1/d32/tutorial_py_contour_properties.html); [PlantCV v2](https://doi.org/10.7717/peerj.4088)), direct least-squares `fitEllipse` eccentricity ([Fitzgibbon et al., 1999](https://doi.org/10.1109/34.765658); [OpenCV shape](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)), Hu moments ([Hu, 1962](https://doi.org/10.1109/TIT.1962.1057692)), Elliptic Fourier Analysis ([Kuhl & Giardina, 1982](https://doi.org/10.1016/0146-664X(82)90034-X); [Cope et al., 2012](https://doi.org/10.1016/j.eswa.2012.01.073)), Leafsnap's 25-scale Histograms of Curvature over Scale ([Kumar et al., 2012](https://doi.org/10.1007/978-3-642-33709-3_36)), Curvature Scale Space ([Mokhtarian & Abbasi, 2004](https://doi.org/10.1109/TIP.2004.826126)), and Pl@ntNet's Directional Fragment Histograms ([Goëau et al., 2011](https://inria.hal.science/hal-00642239); [Joly et al., 2014](https://doi.org/10.1016/j.ecoinf.2013.07.006)).
- **Apex/Base & Midrib Detection:** Uses contour curvature extrema validated by bilateral symmetry (`85%` within 5 mm on clean lab leaves; [Watchareeruetai et al., 2015](https://doi.org/10.1109/ICSEC.2015.7401441)), MorphoLeaf base-to-apex longitudinal partitioning ([Biot et al., 2016](https://doi.org/10.1242/dev.134619)), PCA/minAreaRect axes, or medial-axis skeletons ([Scharr et al., 2016](https://doi.org/10.1007/s00138-015-0737-3)).
- **Why Hard Shape Rules Fail in Webcams & Canopies:** Classic morphometrics require a **clean isolated binary mask**. Overlapping leaves merge contours ([Minervini et al., 2016](https://doi.org/10.1016/j.patrec.2015.10.013)), partial occlusion truncates contours ([Chaudhury & Barron, 2017](https://doi.org/10.48550/arXiv.1704.08778)), out-of-plane tilt skews aspect ratio & Hu moments ([arXiv:2409.16230](https://arxiv.org/abs/2409.16230)), and curling or insect damage destroys solidity & circularity ([Wäldchen & Mäder, 2018](https://doi.org/10.1007/s11831-016-9206-z)). Successful natural-background systems therefore use shape **only as soft energy/probabilistic penalties** balanced against appearance ([Cerutti et al., 2013](https://doi.org/10.1016/j.cviu.2013.07.003); [De Vylder et al., 2011](https://doi.org/10.1007/978-3-642-24136-9_7)) — or apply mask shape sanity **only after Stage 3 (SAM)** produces a real instance mask.

### A4. Guard & Verification Architectures for Single-Class Detectors

Closed-set detectors routinely emit high-confidence false positives on open-world objects ([Dhamija et al., WACV 2020](https://openaccess.thecvf.com/content_WACV_2020/html/Dhamija_The_Overlooked_Elephant_of_Object_Detection_Open_Set_WACV_2020_paper.html)):
- **Training-based (zero runtime cost):** Add **~0–10% background-only empty-`.txt` images** (never an explicit `background` class, which corrupts box regression; [Ultralytics Training Tips](https://docs.ultralytics.com/guides/model-training-tips/), [Detect Docs](https://docs.ultralytics.com/datasets/detect/)), iterative / video hard-negative mining ([Shrivastava et al., 2016](https://arxiv.org/abs/1604.03540); [arXiv:1808.04285](https://arxiv.org/abs/1808.04285)), or OOD-aware losses (`VFL` [Zhang et al., 2021](https://arxiv.org/abs/2008.13367), `VOS` [Du et al., 2022](https://arxiv.org/abs/2202.01197), `STUD` [Du et al., 2022](https://arxiv.org/abs/2203.03800)).
- **Training-free (immediate):**
  1. **Geometric plausibility** ([Hoiem et al., 2008](https://doi.org/10.1007/s11263-008-0137-5); [Divvala et al., 2009](https://doi.org/10.1109/CVPR.2009.5206532)): `<0.1 ms` bounds on normalized area/aspect.
  2. **Temporal consistency:** `SORT` `min_hits` ([Bewley et al., 2016](https://arxiv.org/abs/1602.00763)) / `ByteTrack` ([Zhang et al., 2022](https://arxiv.org/abs/2110.06864)) + EMA score smoothing suppresses single-frame flickers (`BoT-SORT` adds GMC for moving cameras; [Aharon et al., 2022](https://arxiv.org/abs/2206.14651)).
  3. **Log-odds / Bayesian cascade rescoring:** Combining independent detector and verifier/prior logits additively ($\text{logit}(p_{\text{fused}}) = w_1\text{logit}(p_{\text{det}}) + w_2\text{logit}(p_{\text{ver}}) + \Delta_{\text{prior}}$; [Kittler et al., 1998](https://doi.org/10.1109/34.667881); [Cheng et al., 2018](https://arxiv.org/abs/1810.04002)).
  4. **Calibration & OOD gates:** Temperature scaling ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)) / multivariate box calibration ([Küppers et al., 2020](https://arxiv.org/abs/2004.13546)) + selective reject ([Geifman & El-Yaniv, 2017](https://arxiv.org/abs/1705.08500)). **Key single-class caveat:** logit-level Energy $E(x) = -T\log(e^{z/T}+1)$ ([Liu et al., 2020](https://arxiv.org/abs/2010.03759)) is strictly monotonic in single-class BCE logit $z$, so OOD separation requires **feature-space distance** (Mahalanobis [Lee et al., 2018](https://arxiv.org/abs/1807.03888) / Deep $k$-NN cosine [Sun et al., 2022](https://arxiv.org/abs/2204.06507)) or a multi-class/verifier head!

### A5. Hard-Negative Public Sources & Negative-Set Metrics

- **Public sources surveyed:** **COCO 2017** (`val2017` 5,000 images, `CC BY 4.0` annotations / Flickr per-image licences; [cocodataset.org](https://cocodataset.org/#download), [termsofuse](https://cocodataset.org/#termsofuse)), **Open Images V7** (`~9M` images, `CC BY 2.0` images / `Apache-2.0` metadata; [openimages](https://storage.googleapis.com/openimages/web/index.html)), **HaGRID / HaGRIDv2** (`CC BY-SA 4.0`, webcam hands/faces/rooms; [hukenovs/hagrid](https://github.com/hukenovs/hagrid), [arXiv:2206.08219](https://arxiv.org/abs/2206.08219)), plus NC/research-only sets **ADE20K** ([MIT CSAIL](https://groups.csail.mit.edu/vision/datasets/ADE20K/)), **Places365** ([places2](http://places2.csail.mit.edu/download.html)), **DTD** ([VGG](https://www.robots.ox.ac.uk/~vgg/data/dtd/)), and Mendeley Artificial Plants (`1,440` images, `CC BY-NC 4.0`; [doi:10.17632/7dvdfb4mz6.1](https://doi.org/10.17632/7dvdfb4mz6.1)). *(Per Boss Decision 1, personal demo project: we do not exclude COCO images on licence, while still recording every image's exact licence string for attribution and keeping all raw images outside git.)*
- **Standard metrics for negative-only sets:** **FPPI** ($\text{FPPI}(\tau) = k(\tau)/N$; [Dollár et al., 2012](https://doi.org/10.1109/TPAMI.2011.155)) with exact 95% **Garwood Poisson CI** ([Garwood, 1936](https://doi.org/10.1093/biomet/28.3-4.437)), paired with **Empty-Image Specificity / TNR** (`%` of negative frames with `0` boxes; [Beery et al., 2019](https://arxiv.org/abs/1907.06772)) with 95% **Wilson score CI** ([Brown et al., 2001](https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial/ss/1009213286.full)).

---

## 3. Part B: Empirical Evidence on Our Data (`wsl_v2` Train → Val)

- **Script & Tests:** `scripts/analysis/leaf_priors_features.py`, `scripts/analysis/run_part_b_leaf_priors.py`, `tests/unit/test_leaf_priors_analysis.py` (`ruff` clean, all unit tests passing). Raw JSON: `~/leafbot-run/artifacts/runs/r3_leaf_priors/part_b_summary.json`.
- **Protocol:** Ran forward-pass inference (no training) on **all `3,519` `wsl_v2` TRAIN images (`9,602` active GTs)** and **all `503` `wsl_v2` VAL images (`1,288` active GTs**: `plantdoc: 979`, `rocole: 174`, `bracot_20191208: 88`, `bracot_20190831: 47`)** for both shipped `YOLO11n 640 ONNX FP32` (`models/yolo11n_wsl_v2`) and `YOLO26n 512 OpenVINO INT8` (`ov_int8`). **Locked `coco_test.json` was NEVER touched** (for `bracot 20190831`, only the `8` val images [`47` GT boxes] are reported; the remaining `106` are in train and the rest are in locked test). Every single-feature threshold was fitted strictly on **TRAIN** detections (`>= 98%` and `>= 95%` train TP retention) and evaluated frozen on **VAL**.
- **Critical Scope Caveat:** On `wsl_v2` val, **every image is a plant scene**. Our FP taxonomy shows `~68–72%` of val FPs are `background_non_gt` (`IoU < 0.1` — mostly unlabeled background leaves, stems, or distant canopy foliage), `~28–33%` are `partial_or_mislocalized` (`0.1 <= IoU < 0.5`), and `~1–2%` are `duplicate` (`IoU >= 0.5`). **These in-domain FPs do NOT represent the boss's indoor webcam FPs, and Part B makes zero claim of webcam improvement.**

### 3.1 `wsl_v2` Val Detection Breakdown & `BRACOT` Slice

| Model & Regime | Val TP | Val Duplicate FP | Val Partial/Mislocalized FP | Val Background/Unlabeled FP (`IoU<0.1`) | Precision / Recall | `BRACOT` Val (24 imgs: TP / Partial / Bg) | `BRACOT 20190831` Val (8 imgs: TP / Partial / Bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLO26n 512 OV INT8` (`conf>=0.25`) | 1,080 | 8 (1.4%) | 171 (28.9%) | 413 (69.8%) | `0.646 / 0.839` | `117 / 24 / 23` | `39 / 11 / 6` |
| `YOLO26n 512 OV INT8` (`cal>=0.55`) | 908 | 0 (0.0%) | 51 (28.3%) | 129 (71.7%) | `0.835 / 0.705` | `110 / 5 / 9` | `35 / 2 / 3` |
| `YOLO11n 640 ORT FP32` (`conf>=0.25`) | 1,042 | 7 (1.7%) | 116 (27.4%) | 301 (71.0%) | `0.711 / 0.809` | `117 / 15 / 16` | `41 / 6 / 8` |
| `YOLO11n 640 ORT FP32` (`cal>=0.55`) | 845 | 0 (0.0%) | 37 (33.3%) | 74 (66.7%) | `0.884 / 0.656` | `113 / 6 / 4` | `38 / 3 / 1` |

### 3.2 Per-Box Feature Separation & Frozen Train→Val Rules (`YOLO26n 512 OV INT8`, `wsl_v2` Val, `conf >= 0.25`)

*(Full 24-feature table for both models & operating points is saved in `part_b_summary.json`; top features by group shown below.)*

| Group | Feature | Val Median (TP / All FP / Bg FP) | Val AUROC (All FP) | Val AUROC (Bg FP) | Train Rule (`98%` TP) | Val P (`before → after`) | Val R (`before → after`) | Val FP Red. (%) | Coffee-Field TP Ret. (%) |
| --- | --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| *Ref* | **`score_cal`** | `0.883 / 0.397 / 0.402` | **0.8651** | **0.8640** | `>= 0.270` | `0.646 → 0.692` | `0.839 → 0.815` | **20.9%** | 99.7% |
| Shape | **`box_area_ratio`** | `0.115 / 0.039 / 0.034` | **0.7545** | **0.7844** | `>= 0.008` | `0.646 → 0.654` | `0.839 → 0.819` | 5.7% | 100.0% |
| Texture | **`laplacian_var`** | `1479 / 1042 / 968` | **0.6364** | **0.6594** | `>= 292.6` | `0.646 → 0.665` | `0.839 → 0.814` | 10.8% | 100.0% |
| Texture | `vein_response` | `0.185 / 0.165 / 0.163` | 0.6079 | 0.6202 | `>= 0.094` | `0.646 → 0.651` | `0.839 → 0.825` | 4.0% | 100.0% |
| Texture | `grad_energy_mean` | `91.8 / 81.2 / 80.2` | 0.6086 | 0.6187 | `>= 47.1` | `0.646 → 0.653` | `0.839 → 0.821` | 4.9% | 100.0% |
| Texture | `edge_density` | `0.240 / 0.217 / 0.211` | 0.6028 | 0.6200 | `>= 0.088` | `0.646 → 0.647` | `0.839 → 0.828` | 1.7% | 100.0% |
| Texture | `orient_coherence` | `0.258 / 0.267 / 0.267` | 0.4691 | 0.4664 | `<= 0.627` | `0.646 → 0.652` | `0.839 → 0.825` | 4.4% | 99.7% |
| Shape | `box_aspect_ratio` | `1.551 / 1.463 / 1.476` | 0.5583 | 0.5517 | `>= 1.017` | `0.646 → 0.646` | `0.839 → 0.822` | 2.0% | 99.0% |
| Colour | `exg_mean` | `90.0 / 81.3 / 80.8` | 0.5473 | 0.5548 | `<= 177.2` | `0.646 → 0.649` | `0.839 → 0.824` | 3.0% | 98.3% |
| Colour | `hsv_green_frac` | `0.884 / 0.921 / 0.920` | *0.4454* | *0.4477* | `<= 1.000` | `0.646 → 0.653` | `0.839 → 0.804` | 6.9% | 99.7% |
| Colour | `exg_frac` | `0.902 / 0.932 / 0.926` | *0.4518* | *0.4583* | `<= 1.000` | `0.646 → 0.646` | `0.839 → 0.839` | 0.0% | 100.0% |
| Colour | `lab_a_mean` | `-20.7 / -19.2 / -19.1` | 0.4731 | 0.4649 | `>= -37.5` | `0.646 → 0.643` | `0.839 → 0.810` | 2.2% | 97.9% |
| Colour | `hsv_foliage_frac` | `0.946 / 0.961 / 0.962` | *0.4579* | *0.4607* | `<= 1.000` | `0.646 → 0.646` | `0.839 → 0.839` | 0.0% | 100.0% |
| Shape | `green_fill_ratio` | `0.906 / 0.939 / 0.928` | *0.4538* | *0.4612* | `<= 1.000` | `0.646 → 0.646` | `0.839 → 0.839` | 0.0% | 100.0% |
| Shape | `blob_solidity` | `0.955 / 0.962 / 0.959` | 0.4760 | 0.4866 | `<= 1.000` | `0.646 → 0.646` | `0.839 → 0.839` | 0.0% | 100.0% |
| Shape | `blob_ellipse_iou` | `0.859 / 0.840 / 0.846` | 0.5305 | 0.5207 | `>= 0.000` | `0.646 → 0.646` | `0.839 → 0.839` | 0.0% | 100.0% |
| Shape | `blob_ellipse_eccentricity` | `0.623 / 0.642 / 0.648` | 0.4902 | 0.4798 | `<= 0.986` | `0.646 → 0.649` | `0.839 → 0.821` | 3.2% | 97.2% |

*(Shipped `YOLO11n 640 ORT FP32` shows the identical ranking: `score_cal` `AUROC 0.8616` / `0.8222` at `cal>=0.55`, `box_area_ratio` `0.7628` [bg `0.7997`], `laplacian_var` `0.6309` [bg `0.6673`], `vein_response` `0.5942` [bg `0.6247`], while `hsv_green_frac` is inverted at `0.4255` [FP median `0.931` > TP `0.881`].)*

**Per-box CPU cost (200 real full-res val crops on i7-11800H):** Colour `4.54 ms/box` (dominated by downscaling multi-MP val crops; on `640×480` live frames crops are already `<= 160 px`, costing `< 0.3 ms/box`), Texture `3.12 ms/box`, Shape `3.28 ms/box`; all 23 features combined = `10.94 ms/box` (`54.7 ms` for 5 boxes — too heavy for the `40 ms` L1 budget if all 23 run, confirming we should keep only `< 1 ms` cheap cues in `LeafnessGuard`!).

![Feature AUROC comparison on wsl_v2 val](figures/r3_feature_auroc_comparison.png)
![TP vs FP subtype feature distributions](figures/r3_tp_fp_distributions.png)
![Val FP taxonomy and train-to-val P/R trade-off](figures/r3_fp_breakdown_and_tradeoff.png)

---

## 4. Part C: Hard-Negative Evaluation Set, Green Harvest & Baseline FPPI

### 4.1 Acquired Dataset, Audit & 50/50 Locked Split Plan

- **Source & Raw Archive Storage:** `COCO 2017 val` (`val2017.zip` `815.59 MB` + `annotations_trainval2017.zip` `252.91 MB` = **`1,068.49 MB` total**, well under the `2 GB/source` & `5 GB` total budget), stored raw & unmodified with verified `SHA256SUMS` under `<datasets_v2>/negatives/coco2017_val/`.
- **Dataset Card & Manifest:** `datasets/negatives_coco2017_val.yaml` and `datasets/negatives_manifest.csv` (mirrored at `<datasets_v2>/negatives/manifest.csv`). Per Boss Decision 1 (personal demo project), no images were excluded on licence; every image's exact Flickr Creative Commons licence string is recorded in the manifest (`CC BY-NC-SA 2.0`: 769, `CC BY-NC-ND 2.0`: 760, `CC BY 2.0`: 475, `CC BY-NC 2.0`: 325, `CC BY-SA 2.0`: 221, `CC BY-ND 2.0`: 119, `No known copyright`: 3) and all images stay strictly outside git.
- **Audit (`leafbot.data.audit`, `audit_negatives_coco2017_val.json`):** **`2,672` valid JPGs**, **`0` corrupt**, **`0` exact byte duplicates**, **`0` pHash near-duplicates (`h <= 6`, `2,672/2,672` unique clusters)**, EXIF orientation `1` on all `2,672`, resolution `200×145..640×640` (**median `640×480`**, matching our L1 webcam target).
- **Stratified 50/50 Split:** Deterministic hash-ordered 50/50 split per group:
  - **`dev` half (`1,336` images — used for baseline measurement & future guard threshold selection):** `1,000` `easy`, `250` `green_hard_negative`, `86` `other_plant`.
  - **`test` half (`1,336` images — STRICTLY LOCKED, UNTOUCHED):** `1,000` `easy`, `250` `green_hard_negative`, `86` `other_plant`.
- **How the Boss Can Contribute Webcam FP Frames (Optional Later Addition):** Drop any non-leaf webcam captures into a separate folder `<datasets_v2>/negatives/boss_webcam/` (tagged `source=boss_webcam`, never mixed into the locked `coco2017_val` `test` half) to measure webcam-specific FPPI separately.

### 4.2 Green-Content Harvest (`scripts/harvest_green_negatives.py`) & Visual Contact-Sheet Audit

Scanning all `5,000` COCO 2017 val images on `256 px` downscaled copies (`<= 2` threads, `tests/unit/test_harvest_green_negatives.py` passing) yielded **`3,014` non-plant images** after excluding plant (`potted plant` 64), food (`banana`, `apple`, `orange`, `broccoli`, `carrot`, `vase`), wildlife (`bird`..`giraffe`), and park/bush-correlated classes (`bicycle`, `fire hydrant`, `bench`, `dog`, `frisbee`, `kite`, `skateboard`), plus **`10` hand-excluded outdoor bush/tree images** (`datasets/negatives_hand_excluded.txt`) spotted during visual inspection of the initial contact sheet:

- **Colour-Prior Failure Evidence (across `3,014` non-plant COCO val2017 images):**
  - **`706 / 3,014` (23.4%)** pass `hsv_green_frac >= 0.05` (OpenCV `H ∈ [35, 85]`, `S >= 45`, `V >= 35`)
  - **`485 / 3,014` (16.1%)** pass `hsv_green_frac >= 0.10`
  - **`357 / 3,014` (11.8%)** pass `hsv_green_frac >= 0.15`
  - **`1,082 / 3,014` (35.9%)** pass `exg_otsu_frac >= 0.10`
- **Chosen Harvest Thresholds:** `green_hard_negative` (`n = 500`): `hsv_green_frac >= 0.0854` AND `largest_green_blob_frac >= 0.015`; `easy` (`n = 2,000`): `hsv_green_frac < 0.04` AND `exg_otsu_frac < 0.05` (indoor & people scenes); `other_plant` (`n = 172`): `potted plant` present (kept strictly separate as coffee-only negatives, NOT `leaf` negatives).
- **Visual Audit Disclosure:** Visual inspection of the regenerated 24-thumbnail contact sheet (`r3_harvest_contact_sheet.png`) confirmed `easy` is clean indoor/people imagery and `green_hard_negative` is rich in genuine non-leaf green objects (green scoreboards, green motorcycles/trucks, green tennis courts, green glass walls, green plush toys, green blankets), **while transparently noting** that a residual minority (~20%) of outdoor COCO `green_hard_negative` images still contain distant unannotated background trees/grass because COCO 2017 does not label trees.

![Green harvest score distributions on COCO 2017 val](figures/r3_green_harvest_scores.png)
![Contact sheet of 24 random thumbnails per harvested group](figures/r3_harvest_contact_sheet.png)

### 4.3 Baseline FP/Image (FPPI) on Public Negative `dev` Half (Before Any Guard)

Measured strictly on `split == "dev"` (`1,336` images; `test` half `1,336` images locked and untouched; `scripts/analysis/eval_part_c_negatives.py`, `part_c_dev_fppi.json`). **Note:** These figures measure false positives on public COCO non-leaf scenes, NOT on the boss's webcam.

| Model | Threshold | Group (`dev` half) | Images ($N$) | Total FP Boxes | **FPPI (95% Garwood CI)** | **Empty-Image TNR (95% Wilson CI)** | Image FPR (`>=1` box) | Max Boxes / Img |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| **`YOLO11n 640 ORT FP32`** | **`cal >= 0.55`** *(op)* | **`easy`** *(indoor/people)* | 1,000 | 489 | **0.489** `[0.447, 0.534]` | **60.5%** `[57.4%, 63.5%]` | **39.5%** | 5 |
| `YOLO11n 640 ORT FP32` | **`cal >= 0.55`** *(op)* | **`hard`** *(green non-leaf)* | 250 | 126 | **0.504** `[0.420, 0.600]` | **58.8%** `[52.6%, 64.7%]` | **41.2%** | 3 |
| `YOLO11n 640 ORT FP32` | **`cal >= 0.55`** *(op)* | **Combined non-leaf** | 1,250 | 615 | **0.492** `[0.454, 0.533]` | **60.2%** `[57.4%, 62.8%]` | **39.8%** | 5 |
| `YOLO11n 640 ORT FP32` | `cal >= 0.55` *(op)* | `other_plant` *(coffee-only neg)* | 86 | 49 | 0.570 `[0.422, 0.753]` | 54.7% `[44.2%, 64.8%]` | 45.4% | 3 |
| `YOLO11n 640 ORT FP32` | `conf >= 0.25` *(raw)* | Combined non-leaf | 1,250 | 2,218 | 1.774 `[1.701, 1.850]` | 19.8% `[17.7%, 22.1%]` | 80.2% | 9 |
| **`YOLO26n 512 OV INT8`** | **`cal >= 0.55`** *(op)* | **`easy`** *(indoor/people)* | 1,000 | 256 | **0.256** `[0.226, 0.289]` | **78.7%** `[76.1%, 81.1%]` | **21.3%** | 6 |
| `YOLO26n 512 OV INT8` | **`cal >= 0.55`** *(op)* | **`hard`** *(green non-leaf)* | 250 | 80 | **0.320** `[0.254, 0.398]` | **72.0%** `[66.1%, 77.2%]` | **28.0%** | 3 |
| `YOLO26n 512 OV INT8` | **`cal >= 0.55`** *(op)* | **Combined non-leaf** | 1,250 | 336 | **0.269** `[0.241, 0.299]` | **77.4%** `[75.0%, 79.6%]` | **22.6%** | 6 |
| `YOLO26n 512 OV INT8` | `cal >= 0.55` *(op)* | `other_plant` *(coffee-only neg)* | 86 | 26 | 0.302 `[0.198, 0.443]` | 76.7% `[66.8%, 84.4%]` | 23.3% | 4 |
| `YOLO26n 512 OV INT8` | `conf >= 0.25` *(raw)* | Combined non-leaf | 1,250 | 980 | 0.784 `[0.736, 0.835]` | 48.2% `[45.5%, 51.0%]` | 51.8% | 7 |

![Baseline FPPI and Image FPR on Part C Negative DEV Half](figures/r3_part_c_negatives_fppi.png)

*Key observation:* Switching from `YOLO11n` to `YOLO26n 512 OV INT8` already reduces non-leaf FPPI by **45.3%** (`0.492 → 0.269`), and confirms why Part B's plant-only train rules (`exg_frac <= 1.0`, `hsv_foliage_frac <= 1.0`) cut **`0.0%`** of non-leaf FPs (`train_rule_preview_on_dev_cal_0.55` in `part_c_dev_fppi.json`): **guard thresholds MUST be calibrated against BOTH `wsl_v2` TRAIN positives AND Part C `dev` negatives!**

---

## 5. Proposed `LeafnessGuard` Module Design (Internal Guard Between L1 and L2)

### 5.1 Placement & Pipeline v2 Compatibility
- **Exact Position:** Runs **internally** right after L1 calibrated confidence + ByteTrack (`apply_confidence_and_reject`) and **before** `crops` / `HeavyStageWorker` submits boxes to Stage 2 (`L2` `LeafClassifier`).
- **Zero Contract Change:** Preserves `general-pipeline.md` inputs/outputs verbatim. At `level == "L1"` (default `enabled: false` for v1 `sample_onnx_cpu.yaml`), `schema: 1` JSON keys are 100% unchanged (`det.status` uses existing `"accepted" | "rejected"`, `det.reject_reason` uses `"NON_LEAF_GUARD"` or `"UNSTABLE_TRACK"`). At `level >= L2` (`schema: 2`), borderline boxes set `species = "uncertain"`, `reason = "LOW_LEAFNESS"` without invoking GPU L2–L4 (or optionally pass to L2 for semantic tie-breaking).

### 5.2 Interface, Soft Score & Threshold Calibration

```python
class LeafnessGuardConfig(StrictConfig):
    enabled: bool = False                      # off by default for v1 L1 regression safety
    min_track_hits: int = Field(default=2, ge=1)  # temporal flicker guard (live/video mode)
    min_box_area_ratio: float = 0.004          # fit on wsl_v2 TRAIN p0.5
    max_box_area_ratio: float = 0.92
    max_box_aspect_ratio: float = 6.0
    min_laplacian_var: float = 25.0            # soft penalty below blurry floor
    foliage_hsv_h_range: tuple[int, int] = (10, 95)   # wide green + yellow + rust-orange
    foliage_lab_a_max: float = -4.0            # green zone (a* < -4)
    foliage_lab_b_min: float = 12.0            # chlorotic/rust yellow-orange zone (b* > 12)
    tau_reject: float = 0.30                   # leafness_score < tau_reject -> rejected
    tau_uncertain: float = 0.55                # [tau_reject, tau_uncertain) -> uncertain

@dataclass(frozen=True)
class LeafnessVerdict:
    leafness_score: float                      # soft combined score in [0, 1]
    foliage_color_frac: float                  # dual-zone Lab/HSV union (green + yellow/rust)
    status: Literal["accepted", "uncertain", "rejected"]
    reason: str | None = None                  # "NON_LEAF_GUARD" | "LOW_LEAFNESS" | "UNSTABLE_TRACK"
```

- **Soft Scoring Formula (Total CPU budget `< 1.5 ms` for 5 boxes on `640×480` frames):**
  1. **Temporal gate (live/video mode only):** If `tracker.enabled` and `track_hits < min_track_hits`, emit `uncertain` (`UNSTABLE_TRACK`) — skips heavy L2–L4 until confirmed on frame 2–3 (`0 ms` extra cost).
  2. **Box geometry penalty (`< 0.05 ms`):** Smooth penalty $p_{\text{geom}} \in [0, 1]$ only for extreme degenerate boxes (`area_ratio < min_box_area_ratio` or `aspect > max_box_aspect_ratio`).
  3. **Dual-zone foliar chromaticity (`~0.25 ms/box` on `<= 128 px` crop):** Computes `foliage_color_frac` over the **union of green (`Lab a* < -4`) AND yellow/orange-brown (`a* ∈ [-4, 15] & b* > 12`)** so severely chlorotic/rusted coffee leaves still score high (`> 0.70`), while gray walls, blue screens, pink skin, and dark keyboards score near `0.0`. Mapped smoothly via a sigmoid $p_{\text{color}} = \sigma(k \cdot (\text{foliage\_color\_frac} - c_0))$.
  4. **Sharpness / texture cue (`~0.15 ms/box`):** Smoothly down-weights flat/untextured walls (`laplacian_var < min_laplacian_var`) without hard-rejecting mild blur.
  5. **Soft fusion in log-odds space ([Kittler et al., 1998](https://doi.org/10.1109/34.667881)):**
     $$\text{leafness\_score} = \sigma\!\left(w_{\text{det}}\operatorname{logit}(s_{\text{cal}}) + w_{\text{col}}\operatorname{logit}(p_{\text{color}}) + w_{\text{tex}}\operatorname{logit}(p_{\text{tex}}) + \log p_{\text{geom}}\right)$$
  6. **Strict Leakage-Free Threshold Selection:** Fit $(w, c_0, \tau_{\text{reject}}, \tau_{\text{uncertain}})$ strictly on **`wsl_v2` TRAIN TPs + Part C negative `dev` half FPs** targeting `>= 98%` coffee-leaf TP retention (verified on `RoCoLe` / `BRACOT` diseased leaves) while minimizing `dev` FPPI. Evaluate ONCE on `wsl_v2` val (for recall) and ONCE at freeze on the locked Part C `test` half (for final FPPI).
  7. **Next-Phase Synergy:** Once Phase I2 trains `L2` (`ConvNeXt-Atto` coffee/other + non-leaf OOD) and YOLO is retrained with `5–10%` empty-label negatives from Part C `dev`, `LeafnessGuard` stays as a cheap `< 1.5 ms` pre-L2 filter while `L2` + negative-trained L1 handle hard green non-leaf look-alikes (`hard` group).
