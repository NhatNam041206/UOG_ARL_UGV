# Review 01: P2 (2026-12-01)

Reviewer: Claude. Subject: `report.md` and the working tree of the P2 worktree (branch `phase/P2`, base `5e78bbc`). AGY's account is not evidence.

## 1. Conclusion

**Status: CHANGES_REQUIRED** (fix round 1 of 3). Open issues: 0 blocker, 1 major, 1 minor.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `.gitignore` check | AGY's request was right: the unanchored `data/` pattern hid `leafbot/data/**` from git and from ruff. Claude fixed it on `main` (`af6008d`) and applied the same change in this worktree (anchored `/data/`, `/weights/`, `/runs/`, `/recordings/`, `/reports/`). It also means the P0 and P1 reviews did not lint those files; they were linted here |
| V2 | `ruff check --no-cache .`, `ruff format --check .` after the fix | clean, 122 files (now including `leafbot/data/`) |
| V3 | `python -m pytest -q tests` | 62 passed |
| V4 | `python -m leafbot.cli smoke --level cpu` | 6 of 6 passed (P3 extends smoke on its own branch) |
| V5 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core`, `leafbot/testing` | empty; `leafbot/cli.py` changed only in the `data` block |
| V6 | randomized stress test of `make_splits`: 40 manifests (6 to 30 plants, up to 5 sessions, random dedup groups across plants) | zero plant or dedup-group leakage in every split |
| V7 | HEAD request on every URL in `datasets/*.yaml` | 4 file URLs answer 404, 1 homepage answers 404, the rest could not be reached from this machine (no answer) |

## 3. Issues

### RV01-001 (MAJOR): dataset cards contain direct download URLs that were never verified
- The 10 `files[].url` values in `datasets/*.yaml` were written without checking them. Four of them return 404 today: `acer_nigrum` (zenodo record 3742230 file name), `growliflower` (`GrowliFlowerL.zip`, and its homepage also 404), `komatsuna` (`komatsuna_rgbd.zip`), `releaf` (zenodo record 10907549 file name). The Mendeley `public-files/.../files/<name>.zip` pattern, the `phenobench.org/data/...zip` and the GitHub archive URLs could not be reached from here, so they are unverified too. A card is meant to be a source record (design plan 5.4, P2.1); a guessed URL in it is an invented fact, and `leafbot data download` would fail or fetch the wrong thing on Colab.
- Fix:
  1. Remove every file URL that has not been verified. Cards for those datasets become `manual_download: true` with the homepage and clear manual instructions (where to click, which archive, where to place it under `$ARTIFACT_ROOT/data/raw/<name>/`), and `files:` lists the expected archive name only if it is known from the dataset page. Homepages that returned 404 are removed or replaced by a source you can verify; if none can be verified, write `homepage: null` and say in `notes` that the source must be confirmed.
  2. Add a field `url_status` per file (`verified` / `unverified`) to the card schema and test that `download_dataset` refuses an `unverified` URL unless `--allow-unverified` is passed.
  3. State in `docs/DATA.md` which cards are manual and why; add a test that no card has a non-null `url` whose status is not `verified`.
  4. Do not fill `expected_images` / `expected_annotations` / `count_status` with more certainty than the plan has (keep the plan's `verified` / `report` / `recount` as is).
- Claude verifies: reads every card; runs HEAD on any URL left; runs the new tests.

### RV01-002 (MINOR): report check list
- Remove the `--no-respect-gitignore` workaround from the report's checks and the "Requests to Claude" item 1 (fixed by Claude); paste the plain `ruff check .` and `ruff format --check .` output.

## 4. What the fix round must not do
Fix only RV01-001 and RV01-002. No new features, no commit, push, tag or merge. Write `fix-01.md` in this folder with pasted output, then send the callback with `phase=2026-12-01-P2 type=DONE round=fix-01`.

## 5. Decision
CHANGES_REQUIRED. Re-review after `fix-01.md`.
