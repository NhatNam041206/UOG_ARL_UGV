# Review 02: colab bundle (2026-12-01)

Reviewer: Claude. Subject: `fix-01.md` and the worktree (base `b2c3d7e`). The implementer was Claude CLI with Haiku. The report is not evidence.

## 1. Conclusion

**Status: APPROVED.** Fix rounds used 1 of 3. Open issues 0.

## 2. What Claude re-ran

| # | Command | Result |
|---|---|---|
| V1 | `ruff check`, `ruff format --check`, `python -m pytest tests`, `python -m leafbot.cli smoke --level cpu` | clean (194 files); 351 passed; smoke 27 of 27 |
| V2 | read of `install_package` | pinned install, one retry without constraints with a loud banner, torch and CUDA probed before and after, refuses if Colab's CUDA torch was replaced; 7 tests with an injected pip runner and probe |
| V3 | `leafbot train status --sweep configs/sweeps/s0_first_run.yaml` | one run, yolo26n, 0 of 15 epochs |
| V4 | the formerly flaky test, 8 runs while 20 busy processes loaded the CPU | 8 of 8 passed (the test is now event-driven: 40 captured, 2 processed, 38 dropped) |
| V5 | diff of `CLAUDE.md`, `pyproject.toml`, `leafbot/core` | empty |

## 3. Notes

- The retry path was exercised only with injected fakes, not against a real pip failure on Colab.
- Unverified until the first Colab run: the real Colab Python and preinstalled packages, CUDA torch coexistence, Drive, the GPU smoke test, the real dataset archives.

## 4. Decision

APPROVED. Commit on `phase/colab`, merge into `main`, build the bundle from the commit.

## 5. Addendum (fix-02, line endings)

Claude found that the first built `SHA256SUMS` had CRLF line endings, so `sha256sum -c` failed on Linux (the hashes were correct). `fix-02.md` writes `SHA256SUMS` and `README_COLAB.txt` with LF and the `<hash> *<name>` format. Claude re-ran ruff, the 32 bundle, glue and notebook tests (pass), and verifies the rebuilt bundle with the real `sha256sum -c` (section below in the log of the final build). APPROVED.
