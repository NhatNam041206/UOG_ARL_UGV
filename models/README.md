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
