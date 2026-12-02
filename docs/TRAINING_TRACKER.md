# Training Progress Tracker

`scripts/track_training.py` (backed by `leafbot/train/progress.py`) monitors leafbot training runs
under `<artifact-root>/runs/train/*` without modifying any training artifacts, writes offline
reports and curves atomically each tick, and optionally sends compact status/event lines to an
orchestrator pane via `herdr`.

---

## 1. What It Reads

For every run directory under `<artifact-root>/runs/train/<run_id>`:

- `status.json` — run status (`pending`, `running`, `interrupted`, `done`, `failed`), completed
  epoch, `total_epochs`, `best_val_map50`, `minutes_per_epoch`, `heartbeat_utc`, and error text.
- `run.json` — `model`, `imgsz`, `epochs`, `dataset_version`, and `timestamp_utc`.
- `results.csv` — Ultralytics / leafbot epoch log (tolerates leading spaces in column headers,
  deduplicates epoch numbers, and skips truncated trailing lines while training is writing).

When `--sweep <path>` is passed (repeatable), the tracker expands each sweep YAML (inferring
`dataset_version` from `<artifact-root>/queue/*.json` or `runs/train/*/run.json` when
`--dataset-version` is omitted), includes upcoming `pending` runs in the queue summary, and
computes whole-queue ETA and `chain_done`.

### Seconds-per-Epoch & Stale Detection

- **Seconds per epoch (`sec_per_epoch_source`)**:
  1. `results_csv_time` — average per-epoch delta from the `time` column in `results.csv`,
     automatically handling cumulative-timer resets after checkpoint resumes.
  2. `status_json` — `minutes_per_epoch * 60` when `results.csv` lacks usable `time` values.
  3. `timestamps` — `(updated_utc - run.timestamp_utc) / epoch` fallback.
- **Stale heartbeat**: any run with `status == "running"` whose heartbeat age exceeds
  `--stale-after-min` (default `30` minutes) is marked `status = "stale"` (`stale = true`).
- **System telemetry** (optional, never fatal):
  - GPU utilization, VRAM used/total, and temperature via `nvidia-smi`.
  - WSL / host available RAM via `/proc/meminfo` (inside WSL directly, or via `wsl -d <distro>`
    when invoked from Windows; falls back to `psutil`).

---

## 2. Outputs (Atomic Writes)

Written to `--out` (default: `<artifact-root>/reports/progress`) using temp file + rename:

| File | Description |
| --- | --- |
| `progress.json` | Latest full structured snapshot (runs, queue summary, GPU, RAM, per-epoch history). |
| `progress.md` | Human-readable Markdown summary table + stale/failed alerts. |
| `history.csv` | Appended atomically with one row per run per tick. |
| `progress.html` | Self-contained offline dashboard (`meta refresh` every 60 s, table + inline SVG mAP50 and loss curves; no external CDN). |
| `curves.png` | Static PNG plot of mAP50 and box/cls loss vs epoch (written when `matplotlib` is installed). |
| `tracker_state.json` | Small persisted state file tracking sent one-shot events and change-detection fingerprint (created when `--notify-herdr` is enabled). |

---

## 3. Running the Tracker

### One-shot check (`--once`)

Inside WSL:

```bash
python scripts/track_training.py \
  --artifact-root ~/leafbot-run/artifacts \
  --sweep ~/leafbot-run/sweeps/s1_local_nano.yaml \
  --sweep ~/leafbot-run/sweeps/s2_local_small.yaml \
  --once
```

From Windows PowerShell against the WSL UNC path (read-only on `runs/train/*`):

```powershell
python scripts/track_training.py `
  --artifact-root "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts" `
  --sweep "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s1_local_nano.yaml" `
  --sweep "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s2_local_small.yaml" `
  --once
```

### Continuous detached background process (Windows PowerShell)

```powershell
$p = Start-Process -FilePath python -WindowStyle Hidden -PassThru -ArgumentList @(
  "D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-tracker\scripts\track_training.py",
  "--artifact-root", "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts",
  "--sweep", "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s1_local_nano.yaml",
  "--sweep", "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s2_local_small.yaml",
  "--interval-min", "15",
  "--notify-herdr", "w3:p4",
  "--log-file", "D:\GW_UNIVERSITY\ARL\UGV\tracker.log"
)
Write-Host "Started tracker PID=$($p.Id)"
```

To inspect or stop the detached tracker later:

```powershell
Get-Process -Id <PID>
Get-Content D:\GW_UNIVERSITY\ARL\UGV\tracker.log -Tail 30
Stop-Process -Id <PID>
```

---

## 4. Orchestrator Notifications (`--notify-herdr`)

When `--notify-herdr <target>` (for example `w3:p4`) is set, the tracker invokes
`["herdr", "agent", "prompt", target, message]` directly (argument list, no shell, 15 s timeout).
Notification errors are logged and never stop the polling loop.

- **Progress line** (`TRAIN_PROGRESS ...`): sent on the first tick, whenever run status / epoch /
  best mAP50 changes, and once every 4 unchanged ticks as a heartbeat.
- **Immediate one-shot events** (persisted in `tracker_state.json` so restarts never duplicate them):
  - `TRAIN_EVENT run_done <run_id> best_map50=<val>`
  - `TRAIN_EVENT run_failed <run_id>`
  - `TRAIN_EVENT stale <run_id>`
  - `TRAIN_EVENT chain_done` (when no run is running and every run across all `--sweep` files is `done`)
