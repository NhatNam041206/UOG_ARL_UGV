# Handoff: 2026-12-02-tracker

## Done

- Implemented unit-testable progress tracker logic in [leafbot/train/progress.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-tracker/leafbot/train/progress.py):
  - Scans `<artifact-root>/runs/train/*` read-only (`status.json`, `run.json`, `results.csv`), tolerating Ultralytics padded CSV headers, duplicate epochs, and truncated trailing lines written mid-flush.
  - Computes `sec_per_epoch` and explicitly reports `sec_per_epoch_source` (`results_csv_time` with resume timer-reset handling -> `status_json` -> `timestamps`), per-run ETA, sweep-expanded queue ETA (synthesizing upcoming `pending` runs and translating `/mnt/<drive>/...` `base_config` paths on Windows while inferring `dataset_version` from `<artifact-root>/queue/*.json`), heartbeat age, and `stale` status when a `running` run exceeds `--stale-after-min` (default 30 min).
  - Collects optional GPU utilization / VRAM / temperature via `nvidia-smi` (never fatal if missing) and WSL host RAM via `/proc/meminfo` (natively on Linux/WSL, via `wsl -d <distro> -- cat /proc/meminfo` from Windows, with `psutil` fallback).
  - Writes all per-tick outputs atomically (sibling temp file + flush + `os.replace`, tolerating `OSError` on `os.fsync` over UNC/9P mounts) to `--out` (default `<artifact-root>/reports/progress`): `progress.json`, `progress.md`, `history.csv` (appended atomically), self-contained offline `progress.html` (`meta refresh` every 60 s, table + inline SVG mAP50 and box/cls loss curves, zero external CDN), and optional `curves.png` via `matplotlib`.
  - Implements orchestrator notifications via `["herdr", "agent", "prompt", target, message]` (argument list, no shell, 15 s timeout, failures logged and never fatal): `TRAIN_PROGRESS ...` suppressed when unchanged except one heartbeat every 4 ticks, plus persisted one-shot events in `tracker_state.json` (`TRAIN_EVENT run_done <run_id> best_map50=...`, `TRAIN_EVENT run_failed <run_id>`, `TRAIN_EVENT stale <run_id>`, `TRAIN_EVENT chain_done`).
- Added CLI and error-resilient polling loop in [scripts/track_training.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-tracker/scripts/track_training.py) supporting `--artifact-root`, `--out`, repeatable `--sweep`, `--dataset-version`, `--interval-min {15,30}` (default `15`), `--once`, `--max-ticks`, `--stale-after-min`, `--notify-herdr`, `--wsl-distro`, and `--log-file`.
- Documented usage and daemon management in [docs/TRAINING_TRACKER.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-tracker/docs/TRAINING_TRACKER.md) and added one link line to [docs/TRAINING.md](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-tracker/docs/TRAINING.md#L116).
- Added fast synthetic unit tests in [tests/unit/test_progress_tracker.py](file:///D:/GW_UNIVERSITY/ARL/UGV/leafbot-vision-tracker/tests/unit/test_progress_tracker.py).

## Checks

### Ruff & Unit Tests (Windows, `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-tracker`)

```text
$ python -m ruff check leafbot/train/progress.py scripts/track_training.py tests/unit/test_progress_tracker.py
All checks passed!

$ python -m ruff format --check leafbot/train/progress.py scripts/track_training.py tests/unit/test_progress_tracker.py
3 files already formatted

$ python -m pytest -p no:cacheprovider tests/unit/test_progress_tracker.py -W ignore
.......                                                                  [100%]
7 passed in 5.76s
```

### Live `--once` Verification (Windows UNC -> WSL ext4 + WSL native)

Windows UNC run:

```text
$ python scripts/track_training.py \
  --artifact-root "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts" \
  --sweep "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s1_local_nano.yaml" \
  --sweep "\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\sweeps\s2_local_small.yaml" \
  --once

2026-12-02T23:45:37+0700 [INFO] Tracker started (pid=60224, artifact_root=\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts, out=\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts\reports\progress, interval_s=900, notify=disabled)
2026-12-02T23:45:38+0700 [INFO] Tick 1 complete: TRAIN_PROGRESS run=yolo11n_e6f040a326b7 ep=23/50 best_map50=0.8092 eta=1h06m queue_eta=10h31m gpu_temp=73C failed=yolo26n_9d8cf6426582 | files=['progress_json', 'progress_md', 'history_csv', 'progress_html', 'curves_png'] | sent=0
2026-12-02T23:45:38+0700 [INFO] Tracker exited cleanly after 1 tick(s).
```

Generated files under `\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts\reports\progress`:

```text
Name          Length LastWriteTime
----          ------ -------------
history.csv     1558 12/2/2026 11:45:38 PM
progress.json  21144 12/2/2026 11:45:38 PM
curves.png     87485 12/2/2026 11:45:38 PM
progress.html  17131 12/2/2026 11:45:38 PM
progress.md     1866 12/2/2026 11:45:38 PM
```

Real `progress.md` output from `--once`:

```markdown
# Leafbot Training Progress

- **Updated (UTC):** `2026-12-02T16:45:37.719746+00:00`
- **Artifact root:** `\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts`
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU — util `20%`, VRAM `2993/4096 MiB`, temp `73 C`
- **WSL / Host RAM:** `5.40 GiB` available / `9.71 GiB` total (`wsl:Ubuntu-22.04:/proc/meminfo`)
- **Queue (s1_local_nano, s2_local_small):** 0/7 done, 1 running, 5 pending, 0 interrupted, 0 stale, 1 failed — **Queue ETA:** `10h31m`

| Run ID | Model | ImgSz | Status | Epoch | Last mAP50 | Best mAP50 | Last mAP50-95 | Best mAP50-95 | Box Loss | Cls Loss | Sec/Ep (src) | ETA | HB Age |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `yolo11n_e6f040a326b7` | yolo11n | 640 | running | 23/50 | 0.7964 | 0.8092 | 0.5564 | 0.5691 | 1.042 | 0.861 | 148.6s (results_csv_time) | 1h06m | 1m27s |
| `yolov8n_f2f743d270c8` | yolov8n | 640 | pending | 0/50 | - | - | - | - | - | - | - | - | - |
| `yolo26n_c0f47df6566c` | yolo26n | 416 | pending | 0/50 | - | - | - | - | - | - | - | - | - |
| `yolo26n_5e10b2d5c325` | yolo26n | 512 | pending | 0/50 | - | - | - | - | - | - | - | - | - |
| `yolo11n_c2456d16fbea` | yolo11n | 416 | pending | 0/50 | - | - | - | - | - | - | - | - | - |
| `yolo11n_dcfeed47c238` | yolo11n | 512 | pending | 0/50 | - | - | - | - | - | - | - | - | - |
| `yolo26n_9d8cf6426582` | yolo26n | 640 | failed | 0/50 | - | - | - | - | - | - | - | - | 5h33m |
| `yolo26n_1b96e018f069` | yolo26n | 640 | done | 15/15 | 0.8438 | 0.8477 | 0.6178 | 0.6197 | 0.959 | 0.672 | 141.8s (results_csv_time) | 0s | 6h19m |
| `yolo26n_5b73a3739f12` | yolo26n | 640 | done | 15/15 | 0.8331 | 0.8331 | 0.6131 | 0.6131 | 0.965 | 0.678 | 116.4s (results_csv_time) | 0s | 7h50m |

## Alerts

- **FAILED** `yolo26n_9d8cf6426582` — `CUDA error: unknown error`
```

HTML validation (`progress.html`):

```text
bytes: 17131
doctype: True
meta_refresh_60: True
inline_svg_count: 2
has_external_cdn: False
missing_runs: []
HTML_VALID_OK
```

WSL native `--once` verification (writing to `/tmp/wsl_tracker_check`, removed after check):

```text
2026-12-02T23:46:04+0700 [INFO] Tracker started (pid=767, artifact_root=/home/nhatnam/leafbot-run/artifacts, out=/tmp/wsl_tracker_check, interval_s=900, notify=disabled)
2026-12-02T23:46:05+0700 [INFO] Tick 1 complete: TRAIN_PROGRESS run=yolo11n_e6f040a326b7 ep=23/50 best_map50=0.8092 eta=1h06m queue_eta=10h31m gpu_temp=68C failed=yolo26n_9d8cf6426582 | files=['progress_json', 'progress_md', 'history_csv', 'progress_html', 'curves_png'] | sent=0
```

## Results — Detached Background Tracker

Started via Windows PowerShell `Start-Process -WindowStyle Hidden` with `C:\Users\DELL\AppData\Local\Programs\Python\Python311\python.exe`, `--interval-min 15`, `--notify-herdr w3:p4`, `--sweep` for both `s1_local_nano.yaml` and `s2_local_small.yaml` via UNC paths, and `--log-file D:\GW_UNIVERSITY\ARL\UGV\tracker.log`:

- **PID:** `70568` (`python`)
- **Log file:** `D:\GW_UNIVERSITY\ARL\UGV\tracker.log`
- **Reports directory:** `\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts\reports\progress`
- **Verified Tick 1 log:**
  ```text
  2026-12-02T23:47:59+0700 [INFO] Tracker started (pid=70568, artifact_root=\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts, out=\\wsl$\Ubuntu-22.04\home\nhatnam\leafbot-run\artifacts\reports\progress, interval_s=900, notify=w3:p4)
  2026-12-02T23:48:01+0700 [INFO] Tick 1 complete: TRAIN_PROGRESS run=yolo11n_e6f040a326b7 ep=24/50 best_map50=0.8205 eta=1h04m queue_eta=10h28m gpu_temp=72C failed=yolo26n_9d8cf6426582 | files=['progress_json', 'progress_md', 'history_csv', 'progress_html', 'curves_png'] | sent=2
  ```
- **Persisted state (`tracker_state.json`):** recorded `run_failed:yolo26n_9d8cf6426582` and `tick_count: 1` so the failure event is not repeated.
- **How to check / stop:**
  ```powershell
  Get-Process -Id 70568
  Get-Content D:\GW_UNIVERSITY\ARL\UGV\tracker.log -Tail 20
  Stop-Process -Id 70568
  ```

## Deviations from plan

- None. Note on process lifetime: `Start-Process -WindowStyle Hidden` was launched inside an Antigravity daemon task (`IsDaemon=true`) because non-daemon `run_command` shells terminate child process trees on command exit. If the Antigravity CLI closes its daemon tasks upon full CLI shutdown, re-launch using the exact PowerShell `Start-Process -WindowStyle Hidden` command documented in `docs/TRAINING_TRACKER.md` section 3.

## Open issues / questions for the boss

- None.
