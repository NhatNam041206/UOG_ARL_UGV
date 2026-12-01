# Fix 02: SHA256SUMS and README_COLAB.txt written with LF line endings

Worktree: `D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-colab`, branch `phase/colab` (base commit 58a47a2).
Scope: only the bundle script's two text writes, and the test for them. Nothing committed, pushed, tagged, or merged.

## Change

- `scripts/make_colab_bundle.py`:
  - `SHA256SUMS` is written with `newline="\n"`. The line format is now `<hash> *<name>` (binary-mode marker, as
    requested). The previous format was `<hash>  <name>` (two spaces). Both are read by `sha256sum -c`.
  - `README_COLAB.txt` is written with `newline="\n"`.
- `tests/unit/test_colab_bundle.py`:
  - The existing checksum assertion reads names with the `*` marker removed.
  - New test: `test_sha256sums_has_no_carriage_return_and_verifies_like_sha256sum`. It checks there is no `\r` in
    `SHA256SUMS` or `README_COLAB.txt`, and verifies each line with an independent re-implementation of
    `sha256sum -c` (regex `<64 hex> [ *]<name>`, re-hash, compare). It does not use any `leafbot` code.
  - New test: `test_independent_checker_detects_a_changed_file` (a changed file must fail the independent check).
  - New test: `test_python_checker_accepts_the_written_sums_unchanged` runs the existing `verify_bundle_sha` from
    `leafbot/data/colab.py` on the new file. That checker is not changed.

## Proof: the real script, real `sha256sum`

`python scripts/make_colab_bundle.py --allow-dirty --out <scratch>` (builds from committed HEAD 58a47a2; the tree is
dirty, which is recorded). Then `sha256sum -c` from Git Bash coreutils, and the Python checker, on the output:

```
--- SHA256SUMS:
a1419f9839116f8b9f6207c3d370e04e7466b39307b98bcaae6d5ea1b33092e5 *leafbot-colab.zip$
3ccc76c2bcc11498c6e12943d50f2b915e9ce52dc3a3acd46344f35d7246f540 *leafbot_colab_train_eda.ipynb$
--- CR bytes in SHA256SUMS/README_COLAB.txt:
SHA256SUMS:0
README_COLAB.txt:0
--- sha256sum -c:
leafbot-colab.zip: OK
leafbot_colab_train_eda.ipynb: OK
sha256sum exit=0
--- python checker:
SHA-256 of leafbot-colab.zip verified against SHA256SUMS.
verified against SHA256SUMS
```

The `$` at the end of each line in `cat -A` output is the LF line ending; no `^M` appears.

## Checks (worktree, PYTHONPATH set to the worktree root)

`python -m ruff check .`
```
All checks passed!
ruff check exit=0
```

`python -m ruff format --check .`
```
194 files already formatted
ruff format exit=0
```

`python -m pytest -p no:cacheprovider tests/unit/test_colab_bundle.py -W ignore -o addopts="" -v`
```
tests/unit/test_colab_bundle.py::test_bundle_from_head_has_prefix_no_git_no_data_and_matching_sums PASSED [ 12%]
tests/unit/test_colab_bundle.py::test_dirty_tree_is_refused_then_built_from_head_when_allowed PASSED [ 25%]
tests/unit/test_colab_bundle.py::test_forbidden_committed_file_is_refused PASSED [ 37%]
tests/unit/test_colab_bundle.py::test_notebook_must_be_committed PASSED  [ 50%]
tests/unit/test_colab_bundle.py::test_cli_main_prints_paths_and_returns_zero PASSED [ 62%]
tests/unit/test_colab_bundle.py::test_sha256sums_has_no_carriage_return_and_verifies_like_sha256sum PASSED [ 75%]
tests/unit/test_colab_bundle.py::test_independent_checker_detects_a_changed_file PASSED [ 87%]
tests/unit/test_colab_bundle.py::test_python_checker_accepts_the_written_sums_unchanged PASSED [100%]
8 passed in 4.87s
pytest exit=0
```

## Notes

- The checksum line separator changed from two spaces to ` *`, as requested. Any reader that splits on whitespace still
  gets the same hash and name (the `*` is stripped by the Python checker, and `sha256sum -c` accepts it).
- The README is LF-only now too. Its text is unchanged.
- The full test suite was not rerun for this change, since only the bundle script and its test changed; the bundle
  tests and the lint above cover it.
