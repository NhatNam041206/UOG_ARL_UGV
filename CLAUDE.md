# CLAUDE.md

Instructions for the agents working in this repository (AGY implements, Claude reviews).

## Leafbot vision: rules for the implementer

- Follow docs/plans: leaf-detection-pipeline-plan.md (design) and agy-implementation-plan.md (build order). Work one phase at a time, in order.
- English only in code, comments, docs, commit messages.
- Python 3.11, type hints, ruff, pytest. Every task must pass its "Done when" checks.
- Never open, train on, or tune with any `splits/test.txt` before phase P9. Use `val` for every decision.
- Every reported number comes from a run folder with run.json. Never type metrics by hand.
- All new methods (detector, preprocess, ROI, tracker, sink) are plugins registered by name and selected by YAML config. Do not add if/else on method names in the pipeline.
- The CLI, the evaluation harness, and the web app all use the same Pipeline class.
- No data in the repo: datasets, weights, runs, recordings live only under ARTIFACT_ROOT (MyDrive/leafbot/). Tests use synthetic data from leafbot/testing/synth.py.
- Run `leafbot smoke --level cpu` before every handoff; run `--level colab` before long training sessions.
- Permission mode: this agent runs without permission prompts (Claude: --dangerously-skip-permissions; AGY: auto-approve). Work only inside the project folder or Colab, keep secrets in Colab Secrets / env vars, never delete anything under ARTIFACT_ROOT except smoke-test temp folders.
- Training runs on Google Colab (`leafbot train queue`, notebooks/leafbot_colab_train_eda.ipynb) or, since 2026-12-02 by the boss's decision, locally in WSL2 Ubuntu-22.04 on the RTX 3050 Ti via `leafbot train local` (docs/LOCAL_WSL.md; venv, data and runs on WSL ext4, never in the repo). Checkpoints are synced every epoch; training must always resume from the latest checkpoint after a disconnect or kill.
- The web app and laptop pipeline load models only from the synced registry (registry/models.yaml). Latency is benchmarked on the laptop only.
- Claude reviews every phase handoff; fix its numbered list before moving on (max 3 rounds).
- Do not commit, push, open PRs, or merge without explicit approval from the boss.
- End each phase with a handoff report in docs/superpowers/handoffs/<YYYY-MM-DD>-<phase>/report.md using the template in the plan. List deviations instead of silently changing the design.
- Current phase: P0 to P9b, colab, realdata, moredata and wslgpu are merged into main and approved. What is left needs the boss: the real locked test split, freeze approval, SoyCotton download, Mosquitto, field run, S1 to S5 sweeps. (Update this line at each handoff.)
