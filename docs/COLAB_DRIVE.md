# Colab Training via Google Drive (Boss Setup Guide)

> **Standing Rule (2026-12-08):** Model training runs **only** on Google Colab with **Google Drive mounted and writable** AND a **Colab GPU (`torch.cuda.is_available()`)**. Training on the laptop is blocked by a hard library and CLI gate (no silent fallback to local disk or CPU).

---

## 1. One-Time Laptop Setup (Windows)

1. Install **Google Drive for Desktop** and sign in with the same Google account you use for Colab.
2. Confirm your synced Drive root appears in Windows Explorer (typically `G:\My Drive\leafbot`, or mirror `My Drive\leafbot` to a local folder).
3. Create (or verify) the folder `My Drive\leafbot` in Google Drive. Colab will create these subfolders automatically:
   ```text
   <DRIVE>\leafbot\
     data_zips\          # Upload dataset zips here once
     jobs\
       pending\          # Drop *.json job files here from the laptop
       running\          # Atomically claimed by Colab via rename
       done\             # Completed jobs with summaries
       failed\           # Failed jobs with error text
     control\
       PAUSE             # Create to pause cleanly at epoch end / between runs
       STOP              # Create to stop cleanly and exit the Colab worker
     status\
       runner.json       # Colab runner state, current job, last poll UTC, GPU & free VRAM
     queue\              # Per-sweep queue JSON files
     runs\train\<id>\    # Per-epoch checkpoints (last.pt, best.pt), status.json, results.csv
     reports\progress\   # Tracker outputs (progress.md, progress.html, progress.json)
   ```

---

## 2. Starting a Colab Session (Press *Run all* Once)

1. Open `notebooks/leafbot_colab_train_eda.ipynb` in Google Colab.
2. Select a GPU runtime: **Runtime → Change runtime type → Hardware accelerator → GPU**.
3. Upload `leafbot-colab.zip` to `/content` (or copy it from Drive).
4. In **Step 2 (Settings)**:
   - Keep `USE_DRIVE = True` and `DRIVE_PATH = "/content/drive/MyDrive/leafbot"` (turning `USE_DRIVE` off or running without GPU raises a hard error — there is no silent fallback).
   - Either choose `SWEEP` directly (default `s0_first_run`), **or** set `RUN_DRIVE_JOBS = True` so Colab processes jobs dropped in `jobs/pending/`.
5. Press **Runtime → Run all** once per session.

---

## 3. Submitting Jobs & Controlling Runs from the Laptop

### Submit a job JSON
Save a JSON file into `G:\My Drive\leafbot\jobs\pending\s0_first_run.json` (write to a `.tmp` file first and rename, or copy it in):
```json
{
  "job_id": "s0_first_run_01",
  "sweep": "configs/sweeps/s0_first_run.yaml",
  "dataset_version": "colab_v1",
  "data_yaml": "/content/data_local/colab_v1/yolo/dataset.yaml",
  "max_hours": 1.0,
  "heartbeat_interval_s": 120.0
}
```
Colab atomically claims the file by renaming it out of `jobs/pending/` into `jobs/running/` and updates `status/runner.json` with its GPU name, free VRAM, current job, and poll timestamp.

### Pause or Stop cleanly
- **Pause** (stops after the current epoch finishes, marks the run `interrupted`, re-queues the job to `jobs/pending/`, and waits):
  ```powershell
  .\.venv\Scripts\python.exe -m leafbot.cli train control --artifact-root "G:\My Drive\leafbot" --signal PAUSE
  ```
  To resume, clear `PAUSE`:
  ```powershell
  .\.venv\Scripts\python.exe -m leafbot.cli train control --artifact-root "G:\My Drive\leafbot" --signal PAUSE --clear
  ```
- **Stop** (stops after the current epoch finishes, marks the run `interrupted`, re-queues the job, and exits the Colab worker cleanly):
  ```powershell
  .\.venv\Scripts\python.exe -m leafbot.cli train control --artifact-root "G:\My Drive\leafbot" --signal STOP
  ```
  *(You can also simply create or delete an empty file named `PAUSE` or `STOP` inside `G:\My Drive\leafbot\control\` in Windows Explorer or Google Drive web.)*

---

## 4. Watching Progress from the Laptop

Run the read-only progress tracker directly against the Drive-synced folder on Windows PowerShell:

```powershell
# Single snapshot (writes progress.md, progress.html, progress.json, history.csv)
.\.venv\Scripts\python.exe scripts/track_training.py `
  --artifact-root "G:\My Drive\leafbot" `
  --sweep configs\sweeps\s0_first_run.yaml `
  --once

# Continuous 15-minute polling loop
.\.venv\Scripts\python.exe scripts/track_training.py `
  --artifact-root "G:\My Drive\leafbot" `
  --sweep configs\sweeps\s0_first_run.yaml `
  --interval-min 15
```

- Open `G:\My Drive\leafbot\reports\progress\progress.html` in any browser for live curves and auto-refresh.
- Cross-platform paths inside `queue/*.json`, `run.json`, and sweep YAMLs (Colab `/content/...`, WSL `/mnt/<drive>/...`, Windows `G:\...`) are normalized automatically.
- Partial/truncated JSON or CSV files caught mid-Drive-sync are tolerated safely without crashing the tracker; all writers use temp file + size verification + atomic rename.

---

## 5. Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `TrainingGateError: Refusing to start training off Google Colab` | Intentional guard preventing laptop training. Run training in Colab only. *(CI unit tests use `LEAFBOT_ALLOW_LOCAL_TRAIN_CI=1` with the dummy trainer only.)* |
| `Google Drive is not mounted` or `Drive path ... is not writable` | Re-run Step 2 in Colab and accept the Google Drive mount prompt. Never disable `USE_DRIVE`. |
| `torch.cuda.is_available() is False` | In Colab: *Runtime → Change runtime type → GPU*, then restart and *Run all*. |
| Run shows `interrupted` after Colab disconnect | Expected. Start a new Colab GPU session and press *Run all*; the queue skips `done` runs and resumes `interrupted` runs from `last.pt` (falling back to the latest valid `epoch_NNN.pt` snapshot if needed). |
