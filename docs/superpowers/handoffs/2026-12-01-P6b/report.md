# Handoff: P6b (core follow-ups)

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-P6b`, branch `phase/P6b`, base `main` c9cdf0f. Nothing committed, pushed, tagged, or merged. Changes are uncommitted in the working tree (the run record's `git_sha` therefore shows `-dirty`).

Scope, as approved by the boss: `leafbot/core/pipeline.py` for items 1 and 2 only.

## Done

1. **Public `Pipeline.stop_event`, and stop before iteration is no longer lost** (`leafbot/core/pipeline.py`)
   - New read-only property `stop_event` returns the `threading.Event`.
   - `iter_results` no longer clears the event on start. Each run clears it when it ends (`try/finally`), so a `stop()` issued before or during a run ends that run, and the next run starts normally.
   - Behaviour change: a `stop()` issued between two runs now ends the next run (it used to be silently cleared). This is the requested fix.
2. **Optional source pacing in core realtime mode** (`leafbot/sources/pacing.py` new, `video.py`, `replay.py`)
   - `FramePacer` sleeps until each frame's own timestamp, divided by `pace_speed`. Time is measured from the first frame with `time.monotonic()`, so drift does not accumulate.
   - `VideoSourceConfig` and `ReplaySourceConfig` gain `pace: bool = False` and `pace_speed: float = Field(default=1.0, gt=0)`. Both stay strict (`extra="forbid"`). Default behaviour is unchanged.
3. **Web services use the public property** (`leafbot/web/services/live_manager.py`): `stop_event=pipeline.stop_event`. The private access is gone from `leafbot/` outside `core` and `train/run_state.py`, which has its own unrelated event. `tests/web/test_api_endpoints.py` (one line) switched the same way. No web behaviour changed.
4. **`leafbot eval video`** (`leafbot/cli.py`, `docs/EVALUATION.md` section 7)
   - New action `video`. `--video` is the clip (a video file, or a recording directory with `--source-type replay`). `--source-type` is new, default `video`. `--out` defaults to `runs/eval/video_latest`. The command calls `evaluate_video_stability(cfg, clip, source_type=..., out_dir=..., dataset_version=...)`.
   - Errors: missing `--video` exits with code 2; a failing run exits with code 1.
   - The doc describes each metric and includes an executed example on the synthetic clip (see Results).

## Checks

Run from the worktree root with `PYTHONPATH` set to the root.

`python -m ruff check .`
```
All checks passed!
exit=0
```

`python -m ruff format --check .`
```
165 files already formatted
exit=0
```

`python -m pytest -p no:cacheprovider tests -W ignore -v` (final run)
```
======================= 239 passed in 151.46s (0:02:31) =======================
pytest exit=0
```
New tests (`tests/unit/test_pipeline_stop_and_pacing.py`, 13 tests), all passing:
- `stop_event` is a public `threading.Event`; `stop()` before iteration yields zero frames (sync and realtime); the next run after that works; `stop_event.set()` mid-run ends the run after exactly 3 frames (sync and realtime); `stop()` sets the same object.
- Paced 10 fps, 20-frame video in realtime mode: processed 20, dropped 0, elapsed within 1.7–2.8 s (the last frame is due at 1.9 s; the band allows 0.2 s under and 0.9 s over).
- `pace_speed=2.0`: processed 20, dropped 0, elapsed within 0.75–1.6 s (due at 0.95 s).
- Paced replay (same 20-frame, 10 fps layout written as `index.csv` + JPEGs): processed 20, dropped 0, elapsed within 1.7–2.8 s.
- Unpaced default: `processed + dropped == 20` and elapsed under 1.5 s.
- `FramePacer` releases the first frame immediately and the frame at 0.3 s after about 0.3 s.
- Config: `pace_speed <= 0` rejected; unknown key (`pacing`) rejected; defaults `pace=False`, `pace_speed=1.0`.
- CLI: `eval video --video <clip> --out <dir> --detector dummy` exits 0 and writes `run.json` and `video_metrics.json`; `eval video` without `--video` exits 2.

Exact measured durations are not recorded in this report. The tests assert the tolerance bands above and they passed.

`python -m leafbot.cli smoke --level cpu` (final run)
```
[PASS] pipeline_video_realtime: processed=2, dropped=13
[PASS] p6_video_tracking: frames=20, tracks=3, id_switches_per_100=0.0, flicker_rate=0.0
[PASS] web_infer_image: model=yolo26n_n_160_5d0a307f1979, overlay_bytes=629542, schema=1
[PASS] web_video_job: job_id=ecdc7bfd0b5b, frames=50, mp4_bytes=629055
[PASS] web_live_stream: source=video:sample.mp4, mjpeg_bytes=70278
Smoke test (cpu) passed: 17/17 checks.
smoke exit=0
```
The `pipeline_video_realtime` line is the existing smoke step: it runs without `pace`, so it still shows the unpaced drop behaviour (2 processed, 13 dropped) and is unchanged.

## Results

Executed example, run on the synthetic clip (50 frames, 10 fps, 320×240, seed 42, generated at runtime; nothing committed):

```
Video eval done (classical_exg, tracker=bytetrack): frames=50, tracks=2, id_switches_per_100_frames=0.0000, flicker_rate=0.0000 -> eval_video_run
```

The run folder (`eval_video_run/`, in the scratch folder, not the repo) holds `run.json` and `video_metrics.json`. From `video_metrics.json`: `num_frames 50`, `num_tracks 2`, `id_switches 0`, `flicker_toggles 0`, `flicker_transitions 98`, `flicker_rate 0.0`. The numbers in the doc are copied from that output, not typed by hand. This clip only shows that the command runs end to end. It says nothing about detector quality.

## Deviations from plan

- **New file outside the listed set:** `leafbot/sources/pacing.py` (`FramePacer`). Both `video.py` and `replay.py` need the same logic, and a shared helper avoids duplicating it. It lives in `sources/`, not in `core/`, and touches no core file.
- **Pacing applies in every mode, not only realtime.** The option is on the source, so `sync` mode also waits. Realtime is the case the boss asked for. A consequence: the `source` entry in `timings_ms` includes the pacing wait for paced sources, so do not use paced timings for benchmarks. Benchmarks use unpaced sources (default).
- **Stop semantics chosen:** a stop request is consumed by the run it stops (cleared when the run ends). A `stop()` issued between runs therefore ends the next run. This is the reading of "must not be lost". The alternative (keep it until `stop_event.clear()` is called) was not chosen.
- **Web `PacedSourceWrapper` is kept.** Core now has `pace`, but the web wrapper also handles `loop`, `speed_multiplier`, and the fallback FPS for live sessions. Changing that would change web behaviour, which the task excluded. Removing the duplicate is a later decision.
- **CLI option reuse:** `eval video` reuses the existing `--video` option (also used by `bench`) and adds `--source-type`, instead of a new `--clip` option.
- **Test in `tests/web/`** edited by one line (private → public `stop_event`). It sits outside this phase's listed tests, but it is the same change as item 3.

## Open issues / questions for the boss

- None blocking. Timing tests use wall-clock bands. On a heavily loaded machine they could be flaky; the bands are deliberately wide and documented in the test file.

## Requests to Claude

- Whenever the web app is next touched, `PacedSourceWrapper` could be replaced by `source.pace` plus `pace_speed`, which would remove the duplicate pacing code. Not done here, as the task excluded web behaviour changes.
