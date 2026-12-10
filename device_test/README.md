# Device test (L1–L4 on CPU)

Goal: after `git pull`, run the full v2 pipeline on another machine:
detect leaf (YOLO26n 512 OpenVINO INT8, bundled in `models/` on the publish branch or staged locally) → coffee / other / uncertain (I2) →
leaf mask inside the box (I3 U-Net) → disease labels (I4 ConvNeXt-Atto).

Vietnamese version: [README.vi.md](README.vi.md).

## 1. Install (once)

Python 3.11.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]" -c constraints.txt
```

Linux / WSL:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]"
```

`openvino>=2024.0` is declared in the `[web]` and `[openvino]` extras in `pyproject.toml`, so
installing `.[web]` or `.[train,web,dev]` installs OpenVINO automatically. For a lighter CPU-only
runtime without PyTorch, use `pip install -e ".[web]"` (or `pip install -e ".[openvino]"`). The
reviewed runs used `openvino 2026.5.0` and `onnxruntime 1.26–1.28`.

### Updating after each `git pull`

```powershell
git pull
.\.venv\Scripts\Activate.ps1
pip install -e ".[train,web,dev]" -c constraints.txt
```

Installed models in `../weights_ext/v2_models` stay valid; reinstall only when a new model zip is
published on Drive.

## 2. Get the trained models (not in git)

The three ONNX models (about 80 MB) are not committed. Get the archive `leafbot_v2_models.zip`
from the project Google Drive folder `leafbot/device_test/`, unzip it (in PowerShell:
`Expand-Archive .\leafbot_v2_models.zip -DestinationPath .\v2_unzipped`), then run:

```bash
# pass the folder containing i2/, i3/, i4/
python scripts/install_v2_models.py --src <unzipped>/v2_models
```

By default this copies to `../weights_ext/v2_models` (next to the repo folder) and checks every
SHA-256. The pipeline finds the models there automatically. If you install somewhere else, set
`LEAFBOT_V2_MODELS_DIR` to that folder. If `--src` is omitted on a machine without the training
runs folder, the installer exits cleanly with a one-line message pointing you to `--src`.

Expected archive SHA-256:
`4ae116076d02b05b8851941a0017e76e6bd5a6498f03430bcbd49ae5314c1099`.

## 3. Check the install

```bash
python -m pytest -q tests/unit/test_v2_onnx_models.py
```

All tests should pass, including the real-weight smoke test (it is skipped only if the models are
not found).

## 4. Run

Webcam, with a live window (Ctrl+C in the terminal to stop; use `python -m leafbot.cli` if the
venv `Scripts/` folder is not on `PATH`):

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --show --out runs/device_cam
```

A video file (for example a downloaded field clip), writing `results.jsonl` and an overlay MP4:

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --source video:<path/to/video.mp4> --mode sync --out runs/device_video
```

Add `--show` to watch while it runs. Lower levels (faster, fewer stages): `webcam_openvino_l2.yaml`
(species only), `webcam_openvino_l3.yaml` (+ mask).

### Progress bar, stage logs, and checking a run

While `leafbot run` executes, it prints a live progress bar on `stderr` (frames, %, FPS, ETA, and live `coffee`/`unc`/`other` counts for videos; frame counter for webcam) plus `INFO` stage logs showing config load, each model load time, source metadata, periodic ~10 s timing summaries, and output paths. Use `--no-progress` to disable the bar or `--log-level DEBUG` / `-q` to adjust console verbosity.

Every run also writes `<out>/run.log` (`DEBUG`) and `<out>/run_summary.json` (status, per-stage mean/p95 ms, counts, and any problems). To inspect what happened or diagnose a failure:

```bash
leafbot runs check runs/device_video
leafbot runs list runs
```

Web Lab (browser UI, upload a clip under **Clips & Storage**, profile `webcam_openvino_l4`):

```powershell
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:ARTIFACT_ROOT = "artifacts"   # local folder for Lab clips/profiles (not Drive)
leafbot web --host 127.0.0.1 --port 8765
# then open http://127.0.0.1:8765/lab ; Ctrl+C stops the server
```

See [docs/WEB_LAB.md](../docs/WEB_LAB.md) for the Lab and
[docs/TROUBLESHOOTING.md](../docs/TROUBLESHOOTING.md) for common Windows/PowerShell issues.

## 5. What to expect (measured on the dev laptop, CPU only)

| Stage | Mean ms per call (`bench_l2_l4.json`) |
| --- | ---: |
| Detector (OpenVINO INT8) | 15.35 |
| I2 species (`onnx_species`) | 3.52 |
| I3 U-Net mask (`onnx_unet_box`) | 66.69 |
| I4 disease (`onnx_disease`) | 19.41 |

With the default schedule (heavy stages on new tracks and every 15 frames) L2–L4 ran at
46–62 FPS on 13 webcam stills (`L2 61.5 FPS`, `L3 51.1 FPS`, `L4 46.4 FPS`); a frame where all
four stages fire takes about 106–112 ms. Your device will differ: please write down the numbers
you see.

## 6. Known limits (read before judging the output)

- **Severity is `n/a` live.** The BRACOL `0–4` grade needs a lesion mask; no lesion segmenter exists yet.
- **In-domain only.** I2 was measured on its own data split; it has not been measured on field
  video. I4 was trained mostly on single leaves on plain backgrounds (BRACOL). A field video is a
  qualitative demo, not an accuracy measurement.
- **Non-coffee or unsure leaves** land in `uncertain` (`p` between `0.5` and `0.818`) or `other`,
  and the mask / disease stages are skipped for them. This is intended.
