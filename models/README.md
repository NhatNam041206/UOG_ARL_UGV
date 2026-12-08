# Shipped model: YOLO11n (wsl_v2)

| Item | Value |
|---|---|
| Architecture | Ultralytics YOLO11n, single class `leaf`, 640 px |
| Training | 50 epochs, batch 16, seed 42, flip F1, no preprocessing (P0), local WSL2 GPU (RTX 3050 Ti) |
| Data | `wsl_v2`: PlantDoc + RoCoLe + BRACOT + black gram, group split 3,519 train / 503 val / 1,006 test (test split locked, never evaluated) |
| Validation (503 images, 1,288 boxes) | mAP@0.5 0.815763, mAP@0.5:0.95 0.597887, precision 0.875 / recall 0.648 at the 0.55 operating point (`val_metrics.json`) |
| Best training-time mAP@0.5 | 0.85304 (Ultralytics validation during training, `results.csv`); the evaluator number above is the one to quote |
| Calibration | temperature scaling on validation, ECE 0.0496 to 0.0485 (`calibrator.json`) |
| Reliability | single run, single seed, validation split only. Not a final result. No cross-domain or field test |

Files:

| File | Size | SHA-256 |
|---|---:|---|
| `best.pt` | 5,456,410 B | `f040e1fe20ec92c2c96ad4d453403551da6e3c5c1cd0837884b6dc6aec18a21d` |
| `model.onnx` (opset 17) | 10,565,201 B | `deaca9e4b6261c7506c7fd9169e78042dd65a26675f44f14d24726cd386f1666` |
| `calibrator.json`, `val_metrics.json`, `results.csv`, `run.json` | small | |

Licence: the weights are derived from Ultralytics YOLO11, which is AGPL-3.0; keep that in mind before reusing them. Training data are CC BY 4.0 public datasets (sources in `datasets/*.yaml` and `docs/DATA.md`). The images are leaf-disease and coffee datasets used here only as extra leaf-detection data, so check the fit to your target problem.

Run it: `python -m leafbot.cli run -c configs/pipeline/sample_onnx_cpu.yaml -s folder:samples -o out_samples`

---

# WIP models: YOLO26n 512 px, OpenVINO (branch `wip/i1-fast-webcam`, detector reviewed)

| Item | Value |
|---|---|
| Architecture | Ultralytics YOLO26n (NMS-free), single class `leaf`, 512 px, trained locally (same `wsl_v2` data and split as above, 50 epochs) |
| `yolo26n_512_ov_int8/` | OpenVINO IR, post-training INT8 (NNCF accuracy-aware, calibrated on 300 TRAIN images only; no training or fine-tuning was done) |
| `yolo26n_512_ov_fp32/` | The same weights in OpenVINO FP32, a fallback if INT8 misbehaves on your CPU |
| Validation (503 images, 1,288 boxes, single seed) | INT8 mAP@0.5 0.8274, mAP@0.5:0.95 0.5799, small-leaf recall 0.427. FP32 mAP@0.5 0.8235, mAP@0.5:0.95 0.6042, small-leaf recall 0.455. INT8 loses localisation quality (mAP@0.5:0.95 -0.024) even though mAP@0.5 is slightly higher; the difference in mAP@0.5 is within noise |
| Speed (detector only, 640x480 frames, 6 threads, 60 s, 11th Gen i7-11800H, WSL2) | 92.98 FPS in the verification run (`benchmark_verify_60s.json`), 90.95 FPS in the first run (`benchmark_agy_60s.json`). Full L1 pipeline (decode, preprocess none, detector, postprocess, ByteTrack, calibrated confidence, jsonl + overlay sinks, 60 s): 60.04 FPS, mean 16.65 ms, p95 21.97 ms in the verification run; 51.75 FPS in the first run |
| Reliability | Detector passed review. Validation split only, single seed, not a final result. The test split is locked |

| File | Size | SHA-256 |
|---|---:|---|
| `yolo26n_512_ov_int8/model.bin` | 2,500,784 B | `44e00fff8e0858e90233a59e3014bb8dce6ac0c4db0d2e4ede8af0becaf8d5c5` |
| `yolo26n_512_ov_int8/model.xml` | 748,594 B | `7944d6aafd382da502b8108d4f644ab34a39b3f0fb8cc9ad1af061609d7c46f7` |
| `yolo26n_512_ov_fp32/model.bin` | 9,564,888 B | `0a3aaf768e1f33bf988880bad76949cfcbba82e350fca75910aebb2a93629aa9` |
| `yolo26n_512_ov_fp32/model.xml` | 345,947 B | `2838a4769cc0e7b73ad6a3117dc56a214c3657e7397606a47726ef4c676fb81e` |

(The `.xml` files had local file paths replaced by placeholders after export; the weights in `.bin` are unchanged.)

Licence: derived from Ultralytics YOLO26, AGPL-3.0. Training data are the same CC BY 4.0 public datasets as above.
