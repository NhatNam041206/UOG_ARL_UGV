# Review 02: P0 (2026-12-01)

Reviewer: Claude. Subject: `fix-01.md` and the working tree (still no commits). AGY's account is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 1 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check --no-cache .`, `ruff format --check .` | both clean (91 files) |
| V2 | `pytest -q tests` | 15 passed |
| V3 | `leafbot run ... --set` with `confidence.accept_treshold`, `crops.pad2`, `postprocess.nms`, `preprocess.clahee` | each exits 2 with `extra_forbidden` naming the key (RV01-001 fixed for fixed-schema stages) |
| V4 | `--set detector.conf=0.25` | still accepted, hash differs from the default |
| V5 | `git status`, diff of `CLAUDE.md` and `docs/plans/` against the zip | only untracked files; plan files unchanged |

## 3. Carried forward (not an issue)

`--set detector.cnf=0.3` is still accepted: plugin-parameterized stages keep `extra="allow"` until the plugin registry exists. This is documented in the `PluginConfig` docstring and the report. **P1.1 must close it** (validate each plugin's keys against its own config model, with a test that a typo under `detector`, `source`, `roi`, `tracker` and `sinks` fails). It is written into the P1 task list.

Not verifiable here and accepted as deviations: Colab run of `check_env.py`, live Drive `ARTIFACT_ROOT`, laptop CUDA/TensorRT.

## 4. Decision

P0 APPROVED. Next: P1. The boss still has to approve any commit.
