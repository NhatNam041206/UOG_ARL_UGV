# Review 01: P0 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision` (no commits exist). AGY's report is not evidence; everything below was re-run by Claude.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 1 major, 1 minor.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check --no-cache .` | passed |
| V2 | `pytest -q tests` | 10 passed |
| V3 | import of every module under `leafbot` | 95 modules import |
| V4 | `leafbot --help`, `leafbot run --config configs/pipeline/default.yaml` with and without `--set detector.conf=0.25` | six subcommands listed; hashes differ, same config gives the same hash |
| V5 | clean venv, `pip install --dry-run -e ".[train,web,dev]"` | resolves, exit 0 |
| V6 | the three plan files and `CLAUDE.md` against the zip | identical (not edited) |
| V7 | `leafbot run ... --set detector.cnf=0.3` (typo) | exit 0, a new hash, no error (RV01-001) |
| V8 | `ruff format --check .` | `scripts/check_env.py` would be reformatted (RV01-002) |

Not verifiable here (stated by AGY and accepted as a deviation, not an issue): the Colab run of `check_env.py`, a live Drive `ARTIFACT_ROOT`, CUDA/TensorRT on the laptop. `leafbot smoke` belongs to P1.6.

## 3. Issues

### RV01-001 (MAJOR): a mistyped config key is silently accepted
- `PluginConfig` uses `extra="allow"` for every stage, so `--set detector.cnf=0.3` or `confidence.accept_treshold=0.9` is not an error: the run proceeds with the default value and records a different config hash, so a sweep or a leaderboard row would be labelled with a setting that had no effect.
- Fix: stages that have a fixed schema and no plugin-specific parameters (`preprocess`, `postprocess`, `confidence`, `crops`) must reject unknown keys (`extra="forbid"`). Stages whose parameters depend on the chosen plugin (`source`, `roi`, `detector`, `tracker`, `sinks`) keep `extra="allow"` in P0 only because the plugin registry does not exist yet; write that limit in the `PluginConfig` docstring and in the report under Deviations (P1.1 must validate those keys against the plugin's own config model).
- Add tests: unknown key under each forbidding stage fails validation; `--set confidence.accept_treshold=0.9` fails through the CLI with a non-zero exit and a message naming the key.
- Claude verifies: reruns V7 and the new tests.

### RV01-002 (MINOR): `ruff format` not clean
- Plan section 0 asks for ruff for lint and format. `ruff format --check .` reports `scripts/check_env.py`.
- Fix: format it. Claude verifies: `ruff format --check .` and `ruff check .` both clean.

## 4. What the fix round must not do
Fix only RV01-001 and RV01-002. No new features, no commit, push, tag or merge. Write `fix-01.md` in this folder (each issue answered FIXED / DISPUTED / NEED_BOSS / DEFERRED, with the pasted command output), then send the callback.

## 5. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.
