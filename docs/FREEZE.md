# Freeze and Final Test (P9)

This guide covers P9.1 (freeze) and P9.2 (final test). It is the only place where the locked local test split is opened. Read it before touching either step.

## 1. What the freeze pins

`leafbot freeze` writes `freeze.yaml`, which records everything the final result depends on:

| Field | Content |
|---|---|
| `dataset` | `version`; SHA-256 of the four split lists (`train`, `val`, `test`, `negatives`); SHA-256 of the test COCO file; optional manifest; the images root and negatives directory (checked to exist) |
| `weights` | Path and SHA-256 of the detector weights from the config (`sha256: none` for the classical detector) |
| `calibrator` | Path and SHA-256 of the calibrator JSON, or `null` |
| `thresholds` | `accept_threshold` from the config; `reject_threshold` and `reject_target_met` from the calibrator metadata |
| `pipeline` | The resolved pipeline config and its `config_hash` |
| `library_versions`, `hardware` | Same collectors as `run.json` |
| `git` | HEAD SHA, `dirty` flag, and `allow_dirty` flag |
| `freeze_hash`, `freeze_id` | SHA-256 over the content (without the two hash fields). `freeze_id` is its first 12 characters |
| `synthetic` | `true` only for the dry-run freeze (see section 5) |

Rules enforced when writing:

- **Clean tree required.** Untracked and modified files both count as dirty. A dirty tree is refused unless `--allow-dirty` is given; in that case `git.dirty: true` and `git.allow_dirty: true` are recorded.
- **Never overwritten.** An existing `--out` file is refused. A freeze is part of the record.
- **Missing inputs are refused** (absent split file, weights, calibrator, or directory).

```bash
leafbot freeze --config configs/pipeline/<final>.yaml --dataset-version <v> \
  --splits-dir <dataset>/splits --coco-test <dataset>/annotations/coco_test.json \
  --images-root <dataset>/images --negatives-dir <dataset>/images/negatives \
  [--manifest <dataset>/manifest.csv] --out <freeze_dir>/freeze.yaml
```

## 2. Verify

```bash
leafbot freeze verify <freeze_dir>/freeze.yaml
```

Every line is printed as `[OK]` or `[MISMATCH]`, and the command exits 1 on any mismatch. Verification re-hashes every file, recomputes `freeze_hash`, and re-validates the config and its hash. It also checks that `accept_threshold` in `thresholds` matches the config.

Verification does not compare library versions or the git SHA with the current environment. Those are recorded for the report only.

## 3. Boss approval (`freeze.approved`)

The approval is a separate file, `freeze.approved`, in the same folder as `freeze.yaml`. **Only the boss creates it. The code never creates or edits it.**

The file must contain the `freeze_id` of the freeze it approves, for example:

```
approved freeze 3c2b52918509 by <boss name>
```

An empty file, or one naming another freeze, is refused.

## 4. Final test (`leafbot eval final`)

```bash
leafbot eval final --freeze <freeze_dir>/freeze.yaml --artifact-root "$ARTIFACT_ROOT" \
  [--frames 500] [--warmup 50]
```

Gates, checked in this order before anything is evaluated:

1. `freeze.yaml` verifies (any mismatch refuses the run).
2. The freeze is not synthetic (a synthetic freeze is only accepted with `--dry-run-synthetic`).
3. `freeze.approved` exists next to the freeze and contains its `freeze_id`.
4. No `final.lock` exists next to the freeze.

Then the run:

- Writes `final.lock` **exclusively, before the test split is opened**, containing the run id and freeze id. A run that crashes midway still counts as the one use of the test split, and a second run is refused.
- Evaluates the frozen config once on the test split with negatives (`runs/eval/final_<freeze_id>_<UTC>/test/`), computing ECE and the reject rate from its `detections.json`.
- Benchmarks the same config (`bench/`, laptop protocol: 50 warm-up and 500 timed frames by default).
- Writes `final_run.json` and `run.json` for the final folder and generates `FINAL.md` **only from those folders**, under `ARTIFACT_ROOT/reports/`.

Acceptance rows and targets come from the plan. Values without a target in the plan are reported with the verdict "no target in plan":

| Row | Target | Source |
|---|---|---|
| mAP@0.5 (test) | >= 0.85 | agy plan section 1 / design plan section 1 |
| FPS (bench) | >= 10 | design plan section 1 |
| Accepted error rate (1 - precision at operating point) | <= 0.05 | design plan section 6 item 5 |
| FP per image, latency p50 and p95, ECE, reject rate | no target in plan | reported |

**Reject rate** is computed from scores: a detection is rejected when its calibrated score is below `accept_threshold`. Leaf-level rules (truncation, track age) are not included. The report states this rule.

## 5. Dry run (synthetic only)

The dry run exercises the same code on a synthetic dataset. It never touches the locked split.

```bash
leafbot freeze --dry-run-synthetic --out <dry_dir>/freeze.yaml --allow-dirty
leafbot freeze verify <dry_dir>/freeze.yaml
leafbot eval final --freeze <dry_dir>/freeze.yaml --dry-run-synthetic --artifact-root <root>
```

- The dataset is generated by `leafbot/testing/synth.py` next to the freeze. Its `test` split reuses the validation images and is labelled synthetic in `SYNTHETIC_DRY_RUN.txt`.
- No approval is needed and no `final.lock` is written, because no real split is used.
- The report is `reports/FINAL_dry_run_synthetic.md`. It carries a banner saying it is not the final test and contains **no PASS or MISS verdicts**.
- The bench allows Colab (`allow_cloud`) in dry-run mode only. Real runs keep the laptop-only rule.

## 6. Refusal messages

| Message | Meaning | Fix |
|---|---|---|
| `freeze.yaml does not verify: ...` | A hash or file changed since the freeze | Re-freeze from a clean tree; do not edit `freeze.yaml` |
| `Missing freeze.approved ...` | Boss has not approved | Boss writes the approval file |
| `freeze.approved does not contain freeze_id ...` | Approval names another freeze | Boss approves the correct freeze |
| `final.lock exists ... opened once` | The test split was already used | Do not re-run. Investigate the earlier run |
| `This freeze is synthetic ...` / `needs a synthetic freeze` | Mode mismatch | Use the matching mode |
| `Refusing to freeze a dirty git tree` | Uncommitted changes | Commit first (the boss decides), or `--allow-dirty` for a non-final freeze |

## 7. Exit codes

- `leafbot freeze`: 0 written, 2 missing inputs, 3 refused.
- `leafbot freeze verify`: 0 verifies, 1 any mismatch.
- `leafbot eval final`: 0 report written, 2 missing `--freeze`, 3 gate refused, 1 other error.
