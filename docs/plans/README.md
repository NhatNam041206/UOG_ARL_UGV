# Leafbot vision plans: how to use

Extract this zip at the root of the repository (a new `leafbot-vision` repo, or an existing one). You get:

```
CLAUDE.md                                   # rules for AGY and Claude (if the repo already has a CLAUDE.md, append this content instead of replacing it)
docs/plans/leaf-detection-pipeline-plan.md  # design: pipeline, models, experiments, datasets, evaluation
docs/plans/agy-implementation-plan.md       # build order P0-P9, tests, smoke test, guides, review checklist
docs/plans/README.md                        # this file
```

## Before starting

1. Create `MyDrive/leafbot/` on Google Drive (this is `ARTIFACT_ROOT`; all data, checkpoints, and results go there, never in the repo).
2. On the laptop, install Google Drive for desktop so `MyDrive/leafbot/` is available as a local folder (used for field recordings and for syncing trained models to the web app).
3. Colab Pro: put any tokens in Colab Secrets, not in notebooks.

## Permission mode

- Claude: start with `claude --dangerously-skip-permissions`.
- AGY: enable its auto-approve mode.
- Only inside the project folder or on Colab; no important credentials on the machine. Commit / push / merge still need the boss's approval (rule in CLAUDE.md).

## Kickoff prompt for AGY

> Read CLAUDE.md, docs/plans/leaf-detection-pipeline-plan.md and docs/plans/agy-implementation-plan.md. Implement phase P0 exactly as written. Run every "Done when" check and `leafbot smoke --level cpu` once it exists. Write the handoff report in docs/superpowers/handoffs/<YYYY-MM-DD>-P0/report.md using the template in section 5 of the implementation plan, then stop.

For later phases, replace P0 with the next phase and update the "Current phase" line in CLAUDE.md.

## Review prompt for Claude

> Review the handoff in docs/superpowers/handoffs/<YYYY-MM-DD>-<phase>/ against docs/plans/agy-implementation-plan.md (the phase's tasks and section 7 review checklist). Re-run the listed checks and the smoke test yourself. Reply with either APPROVE or a numbered fix list. Do not commit or push.

Max 3 fix rounds per phase; remaining issues go to the boss.
