# Training Guide (Colab, Local WSL2 GPU, Checkpoints, Queue, and Registry)

Model training runs either on **Google Colab** or locally on a **WSL2 Linux GPU** (see
[LOCAL_WSL.md](LOCAL_WSL.md) for WSL2 setup, `scripts/wsl_setup.sh`, and `leafbot train local`).
Every artifact produced by training lives under `ARTIFACT_ROOT` (`/content/drive/MyDrive/leafbot` on
Colab, `~/leafbot-run/artifacts` on WSL2 ext4, or a local synced folder on the laptop). The Git
repository never stores datasets, checkpoints, ONNX files, or run folders.

---

## 1. Google Drive / `ARTIFACT_ROOT` Layout

`leafbot/storage.py` resolves `ARTIFACT_ROOT` from `--artifact-root` or the `ARTIFACT_ROOT` environment variable, falling back to `/content/drive/MyDrive/leafbot` when running on Colab and raising `RuntimeError` locally when unset.

```text
$ARTIFACT_ROOT/
  data/
    exports/<dataset_version>/       # YOLO/COCO exports + SHA256SUMS
  runs/
    train/<run_id>/
      run.json                       # provenance: git SHA, config hash, dataset version, hardware
      status.json                    # pending | running | interrupted | done | failed + heartbeat
      results.csv                    # deduplicated per-epoch metrics
      checkpoints/
        last.pt                      # atomically synced every epoch
        best.pt                      # atomically synced every epoch
        epoch_010.pt                 # periodic snapshot every 10 epochs (keeps last 3)
      export/
        model.onnx                   # opset 17 ONNX export + numerical parity check
    eval/val_<run_id>/               # P3 COCO evaluation artifacts (metrics.json, run.json, gallery)
  queue/
    <sweep_name>.json                # expanded sweep state
  registry/
    models.yaml                      # trained model index synced to the laptop
  reports/
    leaderboard.md                   # merged comparison table
    leaderboard.csv
```

All checkpoint and metadata writes to Drive use atomic copy/write (`<parent>/.<name>.<pid>.<uuid8>.tmp` + `fsync` + `os.replace`) so a sudden Colab disconnect never leaves a half-written checkpoint.

---

## 2. Colab Setup

The recommended upload-bundle notebook is `notebooks/leafbot_colab_train_eda.ipynb` (see [COLAB.md](COLAB.md)); the legacy Drive-clone notebook is `notebooks/leafbot_train_compare.ipynb`. *(Note: neither notebook has been executed on real Google Colab hardware yet; local GPU training has been verified on WSL2 — see [LOCAL_WSL.md](LOCAL_WSL.md).)*

With `notebooks/leafbot_train_compare.ipynb` in Google Colab (Pro GPU runtime recommended: T4 / L4 / A100):

1. **Section 0 (Settings):** Set `sweep` (e.g. `s1_models_tier1`), `dataset_version`, `retry_failed`, `max_hours`, `git_ref`, `repo_url`, and `artifact_root`.
2. **Section 1 (Setup):** Mounts Google Drive, checks out `git_ref`, runs `pip install -e ".[train]"`, and prints GPU name and free VRAM.
3. **Section 1b (Smoke Test):** Runs `leafbot smoke --level colab` to verify GPU, Drive writes, training, resume, evaluation, ONNX export, and registration before spending GPU hours.
4. **Section 2 (Data):** Copies `$ARTIFACT_ROOT/data/exports/<dataset_version>` to fast local `/content/dataset`, verifies `SHA256SUMS`, and prints per-split image counts.

> **Never train or tune on `splits/test.txt`.** All sweeps and model selections use `val` only; `test` is locked until Phase P9.

---

## 3. Running a Resumable Training Queue

Check queue progress before starting or resuming a session:

```bash
leafbot train status --sweep configs/sweeps/s1_models_tier1.yaml --dataset-version combined_v1
```

Run (or resume) the queue with a session wall-clock cap (`--max-hours`) so Colab stops cleanly before idle timeout:

```bash
leafbot train queue \
  --sweep configs/sweeps/s1_models_tier1.yaml \
  --dataset-version combined_v1 \
  --data-yaml /content/dataset/yolo.yaml \
  --max-hours 6.0
```

What `leafbot train queue` does for each run in order:
1. Computes deterministic `run_id = <model>_<short_hash>` from the resolved config (excluding machine-local paths).
2. Writes `queue/<sweep_name>.json`.
3. Checks `runs/train/<run_id>/status.json`:
   - `done`: **skipped** (re-running the queue does zero duplicate work).
   - `failed`: skipped unless `--retry-failed` is passed.
   - `interrupted`, stale `running` (heartbeat older than 30 minutes), or `pending`: **resumes** from Drive `last.pt` if present, otherwise starts fresh.
4. After a run finishes: optionally runs P3 validation evaluation (`--coco-val` + `--images-dir`), exports ONNX (opset 17 with PyTorch vs ONNX Runtime parity check), and registers the model into `registry/models.yaml`.

To run a single training config directly:

```bash
leafbot train run --config configs/train/base.yaml --data-yaml /content/dataset/yolo.yaml --resume auto
```

---

## 4. What to Do After a Colab Disconnect

1. Reconnect to a new Colab runtime.
2. Re-run `notebooks/leafbot_train_compare.ipynb` from top to bottom with the **exact same settings** (`sweep`, `dataset_version`).
3. Do **not** delete any run folder under `$ARTIFACT_ROOT/runs/train/`.

How recovery works automatically:
- A background heartbeat thread updates `status.json` every 2 minutes while training. Any `running` run whose heartbeat is older than 30 minutes is automatically treated as `interrupted`.
- Ultralytics (`YOLO`), RF-DETR, and MMDetection resume from `checkpoints/last.pt` copied back from Drive to local SSD, continuing at `completed_epoch + 1`.
- `results.csv` is deduplicated by epoch so no epoch is duplicated or skipped.
- **Corrupted `last.pt` fallback:** Before resuming, `CheckpointSyncer.find_resumable_checkpoint()` validates `last.pt` with `torch.load`. If `last.pt` is corrupted or unreadable, it logs a warning and falls back to the newest valid periodic snapshot (`epoch_<NNN>.pt`).

---

## 5. GPU-Hour Tracking and Sweep Order

Follow the priority tiers from `docs/plans/leaf-detection-pipeline-plan.md`:
1. `configs/sweeps/s1_models_tier1.yaml` — Tier 1 models (`yolo26n`, `yolo26s`, `yolo11n`, `yolov8n`, `rfdetr-n`, `yolo26n-seg`).
2. `configs/sweeps/s1_models_tier2.yaml` — Tier 2 models (`yolo26m`, `yolo11s`, `yolov8s`, `rfdetr-s`, `rtmdet-tiny`, `yolo26s-seg`), run if GPU budget allows.
3. `configs/sweeps/s2_imgsz.yaml` — Input-size sweep (`416`, `512`, `640`) for the top-3 S1 models.

Use `leafbot train status --sweep <path>` to monitor `minutes_per_epoch` and estimated hours left (`ETA_H`), and pass `--max-hours` to avoid mid-epoch runtime eviction.
For continuous progress reports, offline HTML curves, and orchestrator alerts, see [TRAINING_TRACKER.md](TRAINING_TRACKER.md).

---

## 6. Syncing Trained Models to the Laptop

List all models registered on Drive (or in your local synced folder):

```bash
leafbot models list --artifact-root /path/to/drive/leafbot
```

Copy **only** `registry/models.yaml` and the chosen weights/ONNX/calibrator files (verifying SHA-256 hashes during copy) to your laptop inference directory:

```bash
leafbot models sync \
  --from /path/to/drive/leafbot \
  --to ./laptop_artifacts \
  --model yolo26n_n_640_<hash>
```

Verify the laptop registry matches:

```bash
leafbot models list --artifact-root ./laptop_artifacts
```
