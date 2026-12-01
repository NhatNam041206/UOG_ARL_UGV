# Confidence, tracking, rejection and crops (P6)

This page describes the stages after the detector: postprocess filters (P6.1), trackers with
per-track EMA and k-of-n stability (P6.2), calibration (P6.3), leaf and frame rejection (P6.4)
and the crop selector (P6.5). All of them run inside the unified `Pipeline`
(`leafbot/core/pipeline.py`), in this order:

```
detector -> postprocess (P6.1) -> tracker (P6.2) -> confidence: calibrate, EMA, reject (P6.3, P6.4)
         -> crops (P6.5) -> sinks
```

## Rule for every number

Calibration and reject thresholds are fitted on the `val` split only. `fit_calibrator`,
`TemperatureCalibrator.fit`, `IsotonicCalibrator.fit`, `select_reject_threshold` and
`fit_run_calibration` raise `PermissionError` for any other split. The test split is never read
here (see `tests/unit/test_calibration_oracles.py`).

Numbers reported for a training run come from its folder under `runs/eval/val_<run_id>/`:
`run.json`, `detections.json`, `metrics.json` and `calibration.json`. The queue copies the summary
into `val_metrics` of the registry entry.

## P6.1 Filters (`leafbot/postprocess/filters.py`)

Applied in this order to every detection. Rejected detections are kept in the output with
`status="rejected"` and a reason code.

| Check | Rule | Reason code |
|---|---|---|
| Score floor | `score < min_score` (only when `min_score` is passed) | `LOW_SCORE` |
| Size | `min(w, h) < min_box_px` (default 24) | `TOO_SMALL` |
| Size | `max(w, h) > max_box_px` (when set) | `TOO_LARGE` |
| ROI | box centre outside the ROI mask (`roi_mask` file, polygon or image) | `OUTSIDE_ROI` |

`truncated` is set when a box edge lies within 2 px of the frame border. It does not reject a leaf
by itself; see the truncation rule below. Class-agnostic NMS runs first (`nms_iou`, default 0.6).

## P6.2 Trackers (`leafbot/tracking/`)

Registered plugins, selected by `tracker.type`:

| Type | Association |
|---|---|
| `none` | pass-through |
| `iou` | greedy IoU matching of each detection to the active tracks, highest IoU first (`iou_threshold`, default 0.3). Unmatched tracks coast and are removed after `max_age` misses. |
| `bytetrack` | two stages. Stage 1 matches high-score detections (`score >= track_thresh`, 0.5) to all active and lost tracks at `IoU >= 1 - match_thresh` (0.2). Stage 2 matches low-score detections (`low_thresh <= score < track_thresh`, 0.1 to 0.5) only to tracks that were not matched in stage 1 this frame, at `IoU >= second_match_iou` (0.5). Tracks are removed after `track_buffer` misses (30). Detections below `low_thresh` never start a track. |

Association uses the raw detector score, because the tracker runs before calibration.

**Per-track EMA.** Each track keeps `ema_score` (raw, used for its own bookkeeping) and an EMA of
the calibrated score, `ema_cal = alpha * s + (1 - alpha) * ema_cal_prev` with `alpha = ema_alpha`
(default 0.6). The first value is taken as is. The EMA value replaces `score_cal` before the
`LOW_SCORE` test, so a single noisy frame does not flip a leaf.

**k-of-n acceptance.** Each track keeps the last `k_of_n_n` hit/miss outcomes. `is_stable` is true
when at least `k_of_n_k` of them are hits. A tracked leaf is rejected with `UNSTABLE_TRACK` when
`k_required > 1` (or `require_stable_track` is set) and it is not stable. The defaults `1 of 1`
accept every tracked leaf at once.

**Stability metrics** (`leafbot/eval/video_eval.py`, `compute_tracking_metrics`):

- ID switches. With ground truth (`gt_id` per frame): a GT object whose matched track ID changes
  between matched frames counts once. Without ground truth ("spatial" mode): a box that overlaps
  the previous frame's box at `IoU >= 0.5` changes ID while the old ID does not appear in the
  current frame. Reported as switches per 100 frames.
- Flicker rate: within each track's first-to-last span, the fraction of consecutive frame pairs
  where the track toggles between present and absent.
- Confidence jitter: mean `|c_t - c_(t-1)|` over consecutive appearances of a track.

## P6.3 Calibration (`leafbot/confidence/calibrate.py`, `run_fit.py`)

- **Temperature** (default): `p = sigmoid(logit(s) / T)`, with `T` minimised by bounded scalar
  search on the binary cross-entropy of the val detections.
- **Isotonic**: monotone piecewise-linear map from `s` to `p`, stored as knots.

Calibrators are saved as JSON next to the weights, in `runs/train/<run_id>/calibration/calibrator.json` under `ARTIFACT_ROOT` (not in the repo).
The queue fits one after each run, from the run's own val detections
(`fit_run_calibration`, called in `leafbot/train/queue.py` after the val evaluation). It matches
detections to val ground truth at IoU 0.5, following the `ignore` and `iscrowd` flags.

**ECE** (`leafbot/eval/calibration.py`): 15 equal-width bins. Bin 0 is `[0, 1/15]` and the others
are `(b/15, (b+1)/15]`. `ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|`. The reliability diagram
is `save_reliability_diagram`.

ECE before and after calibration is written to `calibration.json` and to the registry's
`val_metrics` (`ece_before`, `ece_after`).

**Limitation.** These ECE values are measured on the same val detections the calibrator is
fitted on, so they are in-sample. They show the fit, not out-of-sample calibration.

## P6.4 Reject (`leafbot/confidence/reject.py`, `leafbot/eval/risk_coverage.py`)

Frame-level gates, computed from the preprocess quality stats (`frame.meta["quality"]`). A failed
gate rejects every accepted leaf in the frame:

| Gate | Rule | Reason code |
|---|---|---|
| Camera blocked | `exg_frac <= 0.005` and `blur_laplacian < 5` | `CAMERA_BLOCKED` |
| Blurry | `blur_laplacian < 5` | `BLURRY_FRAME` |
| Overexposed | `overexposed_frac > 0.50` or mean brightness `> 245` | `OVEREXPOSED` |
| Underexposed | mean brightness `< 10` | `UNDEREXPOSED` |

Leaf-level rules, applied to leaves that passed the postprocess filters:

| Rule | Reason code |
|---|---|
| `score_cal < accept_threshold` | `LOW_SCORE` |
| Truncated and `reject_truncated: true` (default `false`) | `TRUNCATED` |
| Track not yet stable under k-of-n | `UNSTABLE_TRACK` |

**Threshold.** The accept threshold is resolved in this order:

1. `confidence.accept_threshold` in the config, when set explicitly.
2. `selected_threshold` in the calibrator metadata, when the val fit met the error target.
3. The default `0.55`.

`select_reject_threshold` (val only) returns the lowest threshold whose accepted set has error
rate `<= 5%`. That is the largest coverage that meets the target. If no threshold meets it,
`target_met` is `false` and the threshold is not written into the calibrator, so the pipeline
keeps its configured value. Results are written to `calibration.json`, with the threshold,
coverage and error rate.

**Risk-coverage and AURC** (`compute_risk_coverage`). Sort samples by calibrated score,
descending. At each prefix `k`, the risk is the error rate among the top `k`. AURC is the mean of
those risks. The optimal AURC puts every true positive before every false positive, and E-AURC is
the gap to it. Tied scores share their error rate evenly, so the result does not depend on input
order. The curve is saved by `save_risk_coverage_plot`.

## P6.5 Crops (`leafbot/crops/selector.py`)

- At most `max_per_frame` crops (default 5, the cap is strict).
- Only accepted leaves. Truncated leaves are excluded unless `allow_truncated=True`; the pipeline
  does not set it.
- Ranked by calibrated score, then box area, both descending.
- The box is padded by `pad` times its width and height on each side, then clipped to the frame.
- With `mask_background: true` and a backend mask, pixels outside the mask are set to zero.
- `batch_crops_for_t2` resizes and stacks the crops into one batch for the T2 classifier.

## Configuration

```yaml
tracker:    {type: bytetrack, enabled: true, ema_alpha: 0.6, k_of_n_k: 3, k_of_n_n: 5}
confidence: {calibrator: runs/train/<run_id>/calibration/calibrator.json, accept_threshold: 0.55}
crops:      {max_per_frame: 5, pad: 0.1, mask_background: false}
postprocess: {min_box_px: 24, nms_iou: 0.6, roi_mask: null}
```

## Known limitations

- The val ECE and AURC are in-sample (see P6.3).
- The tracker associates on raw scores, because it runs before calibration. Calibration changes
  only the score that the threshold and EMA use.
- Spatial-mode ID switches are a heuristic. Use ground-truth tracks when they exist.
- The crop selector does not skip tracks that were already classified; the pipeline does not
  pass `skip_track_ids` yet.
- Mask background removal works only when the backend returns masks.
- The frame gates depend on the quality stats from preprocess. A pipeline without those stats never
  fires them.
