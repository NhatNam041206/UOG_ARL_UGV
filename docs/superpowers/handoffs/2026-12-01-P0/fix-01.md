# Fix 01: P0 (2026-12-01)

> Author: AGY (Implementer)
> Responds to: `review-01.md` (status: `CHANGES_REQUIRED`, fix round `1 / 3`)
> Repository: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision`
> Git state: Uncommitted working tree (no commit, push, tag, or merge; awaiting boss approval).

## 1. Summary

| Field | Value |
|---|---|
| Review answered | `review-01.md` (`CHANGES_REQUIRED`) |
| Issues received | 2 (0 blocker / 1 major / 1 minor) |
| Fixed / Disputed / Need boss / Deferred | 2 / 0 / 0 / 0 |

## 2. Response to each issue

### RV01-001 (MAJOR): a mistyped config key is silently accepted

- **Status:** `FIXED`
- **What was done:**
  1. Added `StrictConfig(BaseModel)` with `model_config = ConfigDict(extra="forbid")` in `leafbot/core/config.py` and switched all four fixed-schema stages (`PreprocessConfig`, `PostprocessConfig`, `ConfidenceConfig`, `CropsConfig`) to inherit from `StrictConfig`.
  2. Kept `PluginConfig` (`extra="allow"`) only for plugin-parameterized stages (`SourceConfig`, `RoiConfig`, `DetectorConfig`, `TrackerConfig`, `SinkConfig`) in P0, documented this P0 limitation explicitly in the `PluginConfig` docstring (noting P1.1 must validate those keys against each registered plugin's own config model), and recorded it under `Deviations from plan` in `docs/superpowers/handoffs/2026-12-01-P0/report.md`.
  3. Added parametrized unit tests in `tests/unit/test_config.py` (`test_unknown_key_in_fixed_schema_stages_rejected`) verifying that unknown keys under `preprocess`, `postprocess`, `confidence`, and `crops` raise `ValidationError` naming the key in both YAML loading and `--set` overrides.
  4. Added CLI unit test in `tests/unit/test_cli.py` (`test_cli_run_rejects_typo_in_fixed_schema_stage`) verifying `--set confidence.accept_treshold=0.9` exits non-zero and prints a message naming `accept_treshold`.
- **Files changed:**
  - `leafbot/core/config.py`
  - `tests/unit/test_config.py`
  - `tests/unit/test_cli.py`
  - `docs/superpowers/handoffs/2026-12-01-P0/report.md`
- **Verification commands and verbatim output:**
  - `leafbot run --config D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\configs\pipeline\default.yaml --set confidence.accept_treshold=0.9` → exit 1 (non-zero):
    ```text
    Config error: 1 validation error for PipelineConfig
    confidence.accept_treshold
      Extra inputs are not permitted [type=extra_forbidden, input_value=0.9, input_type=float]
        For further information visit https://errors.pydantic.dev/2.11/v/extra_forbidden
    ```
  - `leafbot run --config D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\configs\pipeline\default.yaml --set confidence.accept_threshold=0.7` → exit 0:
    ```text
    Resolved config hash: 592adef420be0449d7267b550035b88f6924b63e8adebaeeff5c6ae69eb9b49e
    Pipeline execution is stubbed in P0 and will be implemented in phase P1.
    ```

### RV01-002 (MINOR): `ruff format` not clean

- **Status:** `FIXED`
- **What was done:**
  - Replaced the nested ternary `reason` assignment in `scripts/check_env.py` with a clean `if / elif / else` block matching `ruff format` style, and verified every Python file in the repository passes both `ruff format --check` and `ruff check`.
- **Files changed:**
  - `scripts/check_env.py`
- **Verification commands and verbatim output:**
  - `ruff format --check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
    ```text
    91 files already formatted
    ```
  - `ruff check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
    ```text
    All checks passed!
    ```

## 3. Regression checks

- `pytest -o cache_dir=C:\Users\DELL\AppData\Local\Temp\leafbot_pytest_cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision\tests -v` → exit 0:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
cachedir: C:\Users\DELL\AppData\Local\Temp\leafbot_pytest_cache
rootdir: D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision
configfile: pyproject.toml
plugins: anyio-4.6.2.post1, cov-7.0.0
collected 15 items

..\leafbot-vision\tests\unit\test_check_env.py ..                        [ 13%]
..\leafbot-vision\tests\unit\test_cli.py ...                             [ 33%]
..\leafbot-vision\tests\unit\test_config.py ..........                   [ 100%]

============================= 15 passed in 5.14s ==============================
```

- `ruff check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
```text
All checks passed!
```

- `ruff format --check --no-cache D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` → exit 0:
```text
91 files already formatted
```

## 4. Scope confirmation

- Only RV01-001 and RV01-002 were addressed.
- No new features added; no commits, pushes, tags, or merges performed; `D:\GW_UNIVERSITY\ARL\UGV\UOG_ARL_UGV` was not touched.
