# Review 02: P2 (2026-12-01)

Reviewer: Claude. Subject: `fix-01.md` and the P2 worktree (base `5e78bbc`). AGY's account is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 1 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest -q tests` | clean (122 files); 64 passed |
| V2 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core`, `leafbot/testing` | empty |
| V3 | every `homepage` and `url` left in `datasets/*.yaml`, requested with Python `urllib` | all 12 homepages and the PlantDoc archive answer 200 (curl in Git Bash cannot reach several of these hosts, so it was not used as evidence) |
| V4 | web search for the BRACOT record `pmkbyjpf6k` | it is BRACOT (300 images, VIA labels): the card points at the right dataset |
| V5 | read of the cards | only PlantDoc keeps a file URL (`url_status: verified`); the other 11 are manual downloads with instructions; no guessed URL remains |
| V6 | new tests: refusal of an unverified URL (API and CLI), no card with an unverified non-null URL | present and passing |

## 3. Notes (not issues)

- The `acer_nigrum` homepage is the generic Iowa Forestry Media Library portal, and the card says the exact record must be confirmed before pinning a direct URL. The Zenodo record the first draft pointed to turned out to be unrelated code, so removing it was correct.
- The Mendeley pages for RoCoLe and BRACOL answer 200 but their titles could not be read from here (JS pages); the BRACOL and RoCoLe ids were not independently matched to the dataset names.
- `sha256` fields are still empty in every card; they are filled on the first real download.
- Nothing was downloaded from the real datasets; everything is built and tested on synthetic data.

## 4. Decision

P2 APPROVED. Commit on branch `phase/P2`; merging to `main` waits for the boss.
