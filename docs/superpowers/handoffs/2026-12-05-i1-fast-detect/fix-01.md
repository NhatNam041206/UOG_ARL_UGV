# Fix Round 1 (`2026-12-05-i1-fast-detect`) — Resolution of RV01-001..004

- **Branch / Worktree:** `phase/i1-fast-detect` at `<workspace>\leafbot-vision-i1`
- **No-Training Compliance:** **100% compliant.** Zero training, fine-tuning, QAT, or optimizer steps were run. Threshold derivation in `RV01-002` used only quality statistics (`compute_quality_stats`) on `wsl_v2` TRAIN images. No commits were made.

---

## RV01-001 (MAJOR) — Sustained 60 s Full L1 `Pipeline` Benchmark & Per-Stage Split

- **Code Change:** Extended `scripts/bench_cpu.py` with `--pipeline-config` (`run_pipeline_sustained_benchmark`), keeping the detector-only CLI backward compatible, and added unit test `test_bench_cpu_full_pipeline_breakdown` in `tests/unit/test_l1_regression.py`.
- **Benchmark Setup:** Built a `640×480`, `6,000`-frame MP4 replay from real `wsl_v2` val frames (`~/leafbot-run/artifacts/runs/bench_i1/l1_bench_640x480.mp4`). Ran on an idle WSL2 CPU (`bg_cpu_start = 0.0%`, `loadavg_1m = 0.425`) with a config identical to `configs/pipeline/v2_l1_cpu_fast.yaml` (`preprocess: preset=none`, `roi: full`, `detector: openvino` `yolo26n` 512 INT8 6T `LATENCY`, `postprocess`, `tracker: bytetrack`, `confidence: calibrator.json`, `crops`, `sinks: [jsonl, overlay(show=false)]`, `mode: sync`).
- **Results (`~/leafbot-run/artifacts/runs/bench_i1/sustained60s/l1_pipeline_yolo26n_512_ov_int8_t6_60s.json`):**
  - **Sustained 60 s Full L1 `Pipeline` (`3,105` frames in `60.005 s`, 50 warmup excluded):** **`51.75 FPS`**, `mean = 19.33 ms`, `p50 = 17.74 ms`, **`p95 = 28.46 ms`**.
  - **Literal `leafbot run` CLI (`l1_cli_run_60s.json`, `python -m leafbot.cli run -c .../l1_cli_bench_config.yaml --max-frames 3208`):** `3,208` frames written in `66.362 s` total wall clock **including Python startup & OpenVINO IR compilation** = **`48.34 FPS`** wall-clock incl. startup; steady-state JSONL `latency_ms` (pre-sink, excl. 50 warmup): `mean = 17.90 ms`, `p50 = 17.05 ms`, `p95 = 24.88 ms`.
  - **`AC-L1-01` Gate Verdict (gated on Full L1 `Pipeline`):** **PASS** (`51.75 FPS >= 25.0 FPS`, `mean 19.33 ms <= 40.0 ms`, `p95 28.46 ms <= 48.0 ms`).

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Share (%) |
| --- | ---: | ---: | ---: | ---: |
| `source` (`640×480` MP4 decode) | 0.600 | 0.561 | 0.815 | 3.11% |
| `preprocess` (`preset=none` + `compute_quality_stats`) | 4.527 | 4.140 | 6.590 | 23.48% |
| `roi` (`full`) | 0.005 | 0.004 | 0.008 | 0.03% |
| `detector` (`openvino` `yolo26n` 512 INT8 6T) | 12.118 | 10.746 | 18.670 | 62.86% |
| `postprocess` | 0.156 | 0.150 | 0.313 | 0.81% |
| `tracker` (`bytetrack`) | 0.329 | 0.310 | 0.557 | 1.71% |
| `confidence` (calibrator + reject policy) | 0.173 | 0.157 | 0.319 | 0.90% |
| `crops` | 0.112 | 0.113 | 0.202 | 0.58% |
| `sinks` (`jsonl` + `overlay(show=false)`) | 1.169 | 1.091 | 1.781 | 6.07% |
| **`total`** | **19.277** | **17.693** | **28.409** | **100.00%** |

---

## RV01-002 (MAJOR) — Train-Only `preset=auto` Threshold Derivation & One-Shot Val Eval (`AC-S0-02`)

- **Train-Only Distribution (`~/leafbot-run/artifacts/runs/bench_i1/train_quality_stats.json`, `wsl_v2/yolo/images/train`, `n = 3,519` images: `2,023` PlantDoc, `1,250` RoCoLe, `246` BRACOT; never touched val/test):**
  - Old design defaults (`65 / 195 / 0.15 / 25`) triggered `mean_brightness > 195` on `243` train images (`243/243` clean white-background PlantDoc) and `overexposed_frac > 0.15` on `302` train images (`301/302` PlantDoc, only `1/1,496` field images).
  - Quantiles on `wsl_v2` TRAIN:
    - `mean_brightness`: `p0.5 = 56.04`, `p50 = 118.11`, `p99.5 = 231.78`
    - `overexposed_frac`: `p90 = 0.0814`, `p99 = 0.7400`, `p99.5 = 0.7672`
    - `blur_laplacian`: `p1 = 16.05`, `p50 = 247.85`
- **Updated Defaults in `leafbot/preprocess/presets.py` (`PresetPreprocessConfig`):**
  - `dark_brightness = 56.0` (TRAIN `p0.5`; recoverable underexposure band above `RejectPolicy.min_brightness=10.0`)
  - `bright_brightness = 232.0` (TRAIN `p99.5`; recoverable overexposure band below `RejectPolicy.max_brightness=245.0`)
  - `overexposed_frac = 0.77` (TRAIN `p99.5`; avoids darkening clean white-background leaf cutouts)
  - `blur_laplacian = 16.0` (TRAIN `p1`; pass-through `none_blurry`)
  - Updated `tests/unit/test_preprocess_presets.py` accordingly (3/3 passed).
- **One-Shot Val Evaluation (`~/leafbot-run/artifacts/runs/bench_i1/eval_fix01/rv01_002_auto_val_summary.json`, `wsl_v2` val, 503 images):**
  - Val routing: `497` `none`, `3` `none_blurry` (**500/503 = 99.4% untouched**), `1` `clahe_lab`, `2` `auto_gamma+clahe_lab`.
  - `AC-S0-01` (`auto` @ `640×480`): `xform mean 2.612 ms` (`p95 3.341 ms`), `process() mean 2.554 ms` (`p95 3.188 ms`) → **PASS (`<= 5.0 ms`)**.
  - `AC-S0-02` (`auto` vs `none`, threshold `>= -0.0050`):
    - `yolo26n_512_ov_int8` *(selected)*: `0.8274 vs 0.8274` (**`Δ = 0.0000`**; `mAP@0.5:0.95` `0.5800 vs 0.5799`, `recall_small` `0.4273 vs 0.4273`) → **PASS**
    - `yolo26n_640_ov_int8`: `0.8223 vs 0.8223` (**`Δ = 0.0000`**) → **PASS**
    - `yolo11n_640_ov_int8`: `0.8221 vs 0.8222` (**`Δ = -0.0001`**) → **PASS**
  - Default `configs/pipeline/v2_l1_cpu_fast.yaml` retains `preset: none` per Design §9.1.

---

## RV01-003 (MINOR) — Honest Executive Summary in `implementation-report.md`

- Rewrote `implementation-report.md` §1 Executive Summary and §6 AC Summary to state both sides explicitly:
  - `mAP@0.5` is `0.8274` vs FP32 `0.8235` (`+0.0039`, **single seed, within single-seed noise** — removed "highest of 24" framing as superiority).
  - Explicitly states in the Executive Summary that **`mAP@0.5:0.95` dropped `0.6042 → 0.5799` (`-0.0243`)** and **`recall_small` dropped `0.4545 → 0.4273` (`-0.0272`)**, noting `yolo26n_512_ov_fp32` as the zero-quantization fallback when tighter box IoU / small-leaf recall is prioritized.

---

## RV01-004 (MINOR) — Staging `models/yolo26n_512_ov_int8/` & Running `leafbot run` on `samples/`

- **`.gitignore`:** Added `/models/yolo26n_512_ov_int8/` after `!/models/**` so staged export files never dirty `git status`.
- **`docs/LOCAL_WSL.md` §5:** Added copy-paste staging + smoke-run instructions for both **WSL2** (`~/leafbot-run/artifacts/runs/bench_i1/...` → `models/yolo26n_512_ov_int8/`) and **Windows-native PowerShell** (`<wsl-home>\leafbot-run\artifacts\runs\bench_i1\...` → `models\yolo26n_512_ov_int8\`).
- **Verified Staged Files:** `models/yolo26n_512_ov_int8/{model.xml (732K), model.bin (2.4M), calibrator.json (268B)}` staged and verified git-ignored (`git status -s` clean).
- **Verified `leafbot run` on `samples/` (6 frames):**
  - **WSL2:**
    ```bash
    PYTHONPATH=. ~/leafbot-run/.venv/bin/python -m leafbot.cli run \
      -c configs/pipeline/v2_l1_cpu_fast.yaml -s folder:samples -o /tmp/leafbot_i1_samples_wsl --mode sync
    # Resolved config hash: a11a513480c4f29e862f1889aef43f4b802a369da287ac6051b6bc4a64001fbc
    # Processed 6 frame(s) (mode=sync, dropped=0, detector=openvino).
    # 6 lines written to results.jsonl (schema: 1, backend: openvino-cpu, ByteTrack IDs + calibrated scores)
    ```
  - **Windows-native (`.venv-win`):**
    ```powershell
    .\.venv-win\Scripts\python.exe -m leafbot.cli run -c configs\pipeline\v2_l1_cpu_fast.yaml -s folder:samples -o <scratch>\l1_samples_win --mode sync
    # Resolved config hash: f445cb6b73171efc4e0a1e907ea62332fbfe5fec2eadd0bec75c3375f19062aa
    # Processed 6 frame(s) (mode=sync, dropped=0, detector=openvino).
    ```

---

## Verification

- **`ruff check` (10 changed/new `.py` files):** `All checks passed!`
- **`ruff format --check` (10 changed/new `.py` files):** `10 files already formatted`
- **Targeted Phase I1 + L1 Regression `pytest`:** **`90 passed, 0 failed`** in `24.14s` (`test_openvino_det.py` 5, `test_preprocess_presets.py` 3, `test_l1_regression.py` 6, `test_risk_coverage_and_reject.py` 12, `test_pipeline_and_sinks.py` 2, `test_p7_detectors_and_chain.py` 24, `test_preprocess_plugins.py` 21, `test_config.py` 17).
- **`git status -s`:** Clean; `models/yolo26n_512_ov_int8/` and `.venv-win/` are git-ignored; zero commits.
