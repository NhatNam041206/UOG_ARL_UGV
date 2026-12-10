# Device test (L1–L4 on CPU)

Goal: after `git pull`, run the full v2 pipeline on another machine:
detect leaf (YOLO26n 512 OpenVINO INT8, bundled in `models/`) → coffee / other / uncertain (I2) →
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
pip install "openvino>=2024.0"
```

Linux / WSL:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]"
pip install "openvino>=2024.0"
```

`openvino` is needed by the bundled detector and is not declared in `pyproject.toml` yet.
The reviewed runs used `openvino 2026.5.0` and `onnxruntime 1.26–1.28`.

## 2. Get the trained models (not in git)

The three ONNX models (about 80 MB) are not committed. Get the archive `leafbot_v2_models.zip`
from the project Google Drive folder `leafbot/device_test/`, then:

```bash
# unzip so you get <somewhere>/v2_models/{i2,i3,i4}/model.onnx
python scripts/install_v2_models.py --src <somewhere>/v2_models
```

By default this copies to `../weights_ext/v2_models` (next to the repo folder) and checks every
SHA-256. The pipeline finds the models there automatically. If you install somewhere else, set
`LEAFBOT_V2_MODELS_DIR` to that folder.

Expected archive SHA-256:
`4ae116076d02b05b8851941a0017e76e6bd5a6498f03430bcbd49ae5314c1099`.

## 3. Check the install

```bash
python -m pytest -q tests/unit/test_v2_onnx_models.py
```

All tests should pass, including the real-weight smoke test (it is skipped only if the models are
not found).

## 4. Run

Webcam, with a live window (Ctrl+C in the terminal to stop):

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --show --out runs/device_cam
```

A video file (for example a downloaded field clip), writing `results.jsonl` and an overlay MP4:

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --source video:<path/to/video.mp4> --mode sync --out runs/device_video
```

Add `--show` to watch while it runs. This exact command was tested on a 130-frame clip
(130 frames processed, 0 dropped, `overlay.mp4` + `results.jsonl` written).

Lower levels (faster, fewer stages): `webcam_openvino_l2.yaml` (species only),
`webcam_openvino_l3.yaml` (+ mask).

Web Lab (browser UI, upload a clip under **Clips & Storage**, profile `webcam_openvino_l4`):

```powershell
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:ARTIFACT_ROOT = "artifacts"   # local folder for Lab clips/profiles (not Drive)
leafbot web --host 127.0.0.1 --port 8765
# then open http://127.0.0.1:8765/lab ; Ctrl+C stops the server
```

See [docs/WEB_LAB.md](../docs/WEB_LAB.md) for the Lab.

## 5. What to expect (measured on the dev laptop, CPU only)

| Stage | Mean ms per call |
|---|---:|
| Detector (OpenVINO INT8) | 16.1 |
| I2 species | 3.9 |
| I3 U-Net mask | 64.4 |
| I4 disease | 20.5 |

With the default schedule (heavy stages on new tracks and every 15 frames) L2–L4 ran above 45 FPS on
13 webcam stills; a frame where all four stages fire takes about 110 ms. Your device will differ:
please write down the numbers you see.

## 6. Known limits (read before judging the output)

- **Severity is `n/a` live.** The 0–4 grade needs a lesion mask; no lesion segmenter exists yet.
- **In-domain only.** I2 was measured on its own data split; it has not been measured on field
  video. I4 was trained mostly on single leaves on plain backgrounds (BRACOL). A field video is a
  qualitative demo, not an accuracy measurement.
- **Non-coffee or unsure leaves** land in `uncertain` (p between 0.5 and 0.818) or `other`, and the
  mask / disease stages are skipped for them. This is intended.
