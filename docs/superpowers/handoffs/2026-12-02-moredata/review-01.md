# Review 01: moredata

Status: APPROVED

Verified by Claude myself (not from the report):
- pytest: 401 passed, 2 deselected, no skips; ruff check and format clean; smoke cpu 27/27.
- real_data tests with LEAFBOT_REAL_DATA_ZIPS: pass.
- Real black gram through locate -> convert: 587 images, 4,770 boxes. My own XML count gives 4,771 objects; the one-box difference is the zero-height object in BG0559 (documented). The 7 XML files with a stale <filename> (BG0581..BG0587) are confirmed independently; BG0581 has 7 boxes on its own image, equal to its XML.
- Truncated bracot.zip (50 MB) returns size_mismatch with advice and extracts nothing.
- leafbot/core, CLAUDE.md, pyproject.toml untouched; colab_datasets SHA256 OK.

Not verified: SoyCotton on the real zip (zip not on disk); real Colab/Drive copy cell.
