# Fix Round 1 Report — `2026-12-05-r2-datasets`

- **Worktree:** `<workspace>\leafbot-vision-r2` (branch `phase/r2-datasets`, base `bc83564`)
- **Changed files in fix-01:** `notebooks/leafbot_colab_train_eda.ipynb`, `docs/research/datasets_v2.md`
- **Addressed findings:** `RV01-001`, `RV01-002` from `review-01.md` (no downloads, no commits)

---

## Fixes Applied

### RV01-001 (MAJOR) — Regenerated `notebooks/leafbot_colab_train_eda.ipynb`
- **Why regenerating is the smallest, cleanest fix:** By design in `leafbot/data/colab_notebook.py` (lines 4–10) and `tests/unit/test_colab_notebook.py`, every dataset card in `datasets/*.yaml` (including existing Group C/D and manual cards such as `bracol`, `acer_nigrum`, and `openimages_negatives`) gets an upload cell (Step 3) and EDA section (Step 4) in the generated Colab notebook. Regenerating via `python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb` touches only the generated notebook file, requires zero `DatasetCard` schema changes, preserves full Colab EDA/upload support for all new v2 cards (`citrus_lemon`, `cocoa_swolset`, `coleaf`, `deepweeds`, `jmuben`, `jmuben2`, `paper_clr_cv`), and keeps `tests/unit/test_colab_notebook.py` completely unchanged.
- **Command run:**
  ```powershell
  cd <workspace>\leafbot-vision-r2
  $env:PYTHONPATH='<workspace>\leafbot-vision-r2'
  python -m leafbot.data.colab_notebook --out notebooks/leafbot_colab_train_eda.ipynb
  ```

### RV01-002 (MINOR) — Corrected BRACOL `rust` and `cercospora` binary sums and derived totals
- Verified directly from `lara2018-master/classification/dataset/dataset-full.csv` inside `<datasets_v2>\bracol\esgario_lara2018_master.zip`:
  ```text
  rows= 1747
  miner 489
  rust 684
  phoma 355
  cercospora 322
  healthy(all0)= 274
  multi(>1)= 372
  ```
- Updated every occurrence and derived figure in `docs/research/datasets_v2.md`:
  - **Section 3.2:** `rust` `686` → `684`; `cercospora` `324` → `322`.
  - **Section 4.1:** BRACOL row `rust (686)` → `rust (684)`; `cercospora (324)` → `cercospora (322)`.
  - **Section 4.2:** Arabica `rust` total `1,204` (`686 + 423 + 95`) → **`1,202`** (`684 + 423 + 95`); Arabica `cercospora` total `402` (`324 + 78`) → **`400`** (`322 + 78`); lab/field shares refined to exact 1-decimal percentages (`60.9%/39.1%`, `66.7%/33.3%`, `80.5%/19.5%`).
- Confirmed zero stale occurrences remain: `OLD_BRACOL_MATCHES=0` (`Select-String -Path 'docs/research/datasets_v2.md' -Pattern '686|324|1,204|402'`).

---

## Verification Output

```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.0.2, pluggy-1.6.0
rootdir: <workspace>\leafbot-vision-r2
configfile: pyproject.toml
plugins: anyio-4.6.2, cov-7.0.0
collected 18 items

tests\unit\test_colab_notebook.py .........                              [ 50%]
tests\unit\test_data_download.py ......                                  [ 83%]
tests\unit\test_audit_dataset.py ...                                     [100%]

============================= 18 passed in 16.34s =============================
All checks passed!
3 files already formatted
OLD_BRACOL_MATCHES=0
```

### Worktree Status (`git status -s`)
```text
 M datasets/bracol.yaml
 M notebooks/leafbot_colab_train_eda.ipynb
?? datasets/citrus_lemon.yaml
?? datasets/cocoa_swolset.yaml
?? datasets/coleaf.yaml
?? datasets/deepweeds.yaml
?? datasets/jmuben.yaml
?? datasets/jmuben2.yaml
?? datasets/paper_clr_cv.yaml
?? docs/research/datasets_v2.md
?? docs/superpowers/handoffs/2026-12-05-r2-datasets/
?? leafbot/data/audit.py
?? scripts/audit_dataset.py
?? tests/unit/test_audit_dataset.py
```
No downloads, no commits/pushes/tags/merges.
