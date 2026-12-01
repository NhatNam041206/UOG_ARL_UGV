# Adding a New Method (Detector, Preprocessor, ROI, or Trainer)

Leafbot uses named plugin registries (`leafbot/core/registry.py`) and strict Pydantic configs (`StrictConfig`) so the CLI, evaluation harness, and web app never need method-specific `if/else` branches. Follow these 4 steps to add a new method.

---

## Step 1: Implement the Plugin with a Strict Config Model

Create a new module under the appropriate stage package (`leafbot/detectors/`, `leafbot/preprocess/`, or `leafbot/roi/`), define a `StrictConfig` subclass (rejects unknown keys), and register the class with the stage decorator (`@DETECTORS.register(...)`, `@PREPROCESSORS.register(...)`, or `@ROIS.register(...)`).

Example minimal detector plugin (`leafbot/detectors/my_detector.py`):

```python
from __future__ import annotations

from typing import Any, Literal
from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame


class MyDetectorConfig(StrictConfig):
    type: Literal["my_detector"] = "my_detector"
    imgsz: int = 640
    conf: float = 0.05
    weights: str | None = None


@DETECTORS.register("my_detector", config_model=MyDetectorConfig)
class MyDetector:
    name = "my_detector"
    config_model = MyDetectorConfig

    def __init__(self, cfg: MyDetectorConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        # Load weights or initialize state lazily
        pass

    def warmup(self, n: int = 10) -> None:
        # Run n dummy passes
        pass

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        # Return full-frame clamped boxes (0 <= x1 < x2 <= W, 0 <= y1 < y2 <= H)
        return [[] for _ in frames]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": 0,
            "flops": 0.0,
            "imgsz": self.cfg.imgsz,
            "precision": "fp32",
            "weights_hash": None,
            "license": "MIT",
        }
```

If your plugin depends on an optional third-party package (like `rfdetr` or `mmdet`), import it **inside `load()`** and raise a clear `ImportError` with installation instructions when missing.

For **preprocessing** plugins, implement `process(self, frame: Frame) -> Frame` and register with `@PREPROCESSORS.register("<name>", config_model=...)`.
For **ROI** plugins, implement `extract(self, frame: Frame) -> list[RoiCrop]` and `remap(self, crop_detections, crops, orig_frame) -> list[Detection]` and register with `@ROIS.register("<name>", config_model=...)`.

---

## Step 2: Register the Built-in Module Import (and Optional Trainer)

1. Add the dotted module path to `_BUILTIN_PLUGIN_MODULES` in `leafbot/core/registry.py` so `register_builtin_plugins()` discovers it automatically.
2. If the new method also requires a custom **training backend**, register a trainer function using `@register_trainer("<family>")` from `leafbot/train/train.py`:

```python
from leafbot.train.train import register_trainer

@register_trainer("my_family")
def train_my_family(
    run_cfg,
    *,
    run_id,
    store,
    state_store,
    syncer,
    resume="auto",
    stop_after_epoch=None,
):
    # Train epoch by epoch, calling syncer.sync_epoch(...) at the end of every epoch
    ...
    return {
        "run_id": run_id,
        "completed_epoch": run_cfg.epochs,
        "interrupted_early": False,
        "best_val_map50": 0.0,
        "train_time_s": 0.1,
        "device": "cpu",
        "batch": 1,
    }
```

Every trainer must call `syncer.sync_epoch(...)` after every epoch and support `resume="auto"` using `syncer.find_resumable_checkpoint()`.

---

## Step 3: Add a Pipeline Config or Sweep YAML

Select your new plugin purely via YAML config (zero pipeline code changes):

```yaml
# Example pipeline config
detector:
  type: my_detector
  imgsz: 640
  conf: 0.05
```

Or add a sweep YAML under `configs/sweeps/` to train through the resumable queue:

```yaml
name: my_sweep
base:
  family: my_family
  epochs: 3
  imgsz: 320
  dataset_version: synth_v1
  data_yaml: /path/to/yolo.yaml
runs:
  - model: my_model
    size: tiny
```

Run it through the standard queue CLI:

```bash
leafbot train queue --sweep configs/sweeps/my_sweep.yaml --artifact-root ./artifacts
```

---

## Step 4: Verify with Contract Tests and Smoke Checks

1. Add your detector (name + config dict) to the parametrized list in `tests/contract/test_detector_contract.py`. The contract suite verifies:
   - `info()` contains `name`, `params`, `imgsz`, `precision`, `weights_hash`, and `license`.
   - `detect()` returns `list[list[Detection]]` with valid in-bounds coordinates (`0 <= x1 < x2 <= W`, `0 <= y1 < y2 <= H`) and scores in `[0, 1]`.
   - Outputs are deterministic on identical input frames.
2. Verify unknown config keys are rejected (e.g., `DETECTORS.validate_config("my_detector", {"type": "my_detector", "bad_key": 1})` raises `ValidationError`).
3. Run the verification suite:

```bash
ruff check .
ruff format --check .
python -m pytest tests/contract/test_detector_contract.py -v
leafbot smoke --level cpu
```
