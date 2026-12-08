# Review 01: R2 datasets

Status: CHANGES_REQUIRED (fix round 1 of 3). The audit, the dedup findings and the split plan are accepted.

Verified by Claude:
- SHA256SUMS of bracol, jmuben, jmuben2, coleaf, deepweeds, citrus_lemon all pass (`tr -d '\r' < SHA256SUMS | sha256sum -c`).
- JMuBEN2 Healthy: 18,984 zip entries, 63 unique CRCs (matches 18,983 valid + 1 corrupt, 63 unique blobs).
- BRACOL dataset-full.csv: 1,747 rows, 372 multi-label, miner 489, phoma 355, healthy 274, severity 0..4 = 274/966/345/106/56 (all match).
- New tests 3/3 pass, ruff check and format clean, all dataset YAML files parse.
- Not counted against AGY: tests/web test_all_javascript_files_have_valid_syntax also fails on main; test_freeze_final and the colab smoke test fail only because the WSL git cannot resolve a Windows-path worktree.

Issues:
- RV01-001 MAJOR: tests/unit/test_colab_notebook.py now fails: "no upload cell for citrus_lemon" and "notebook is stale". The new cards in datasets/ are picked up by the Colab notebook generator. Fix without weakening the test: either regenerate the notebook (python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb) if the new cards should be uploadable in Colab, or mark the evaluation-only / manual cards so the generator excludes them by an explicit card field, with a test for that field. Pick the smaller change and explain it. Paste the passing test output.
- RV01-002 MINOR: datasets_v2.md section 3.2 and 4.1 say BRACOL rust 686 and cercospora 324. dataset-full.csv gives rust 684 and cercospora 322 (sum of the binary columns over 1,747 rows). Correct the figures and every number derived from them (e.g. the arabica totals in 4.2: rust 1,204 -> 1,202, cercospora 402 -> 400), or show the command that gives 686/324.

Write fix-01.md here and send the callback with round=fix-01.
