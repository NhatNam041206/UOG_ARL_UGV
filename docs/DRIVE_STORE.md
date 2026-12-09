# Drive store: offload data, checkpoints and artifacts to Google Drive

`scripts/drive_store.py` moves heavy files off the local disk into a folder on Google Drive,
and fetches them back on demand. It uses only the Python standard library, so it runs the
same way on Windows and in WSL (and in a Colab cell). Every file is checked with sha256
when it is copied to the store, when it is read back from the store, and when it is
extracted.

Google Drive is slow with many small files, so the tool packs each item into a few large
parts (tar, optionally gzip) instead of copying the folder file by file.

## Setup

1. Install Google Drive for Desktop and check that the Drive is mounted (on this PC it is
   `H:`, so the Drive folder is `H:\My Drive\leafbot\`).
2. Pick the store root, a folder inside the Drive, for example `H:\My Drive\leafbot\store`.
   The parent folder (`My Drive\leafbot`) must exist; the tool creates the `store` folder
   itself. If the parent is missing the tool stops with "store root not found", which usually
   means the Drive is offline.
3. Set the store once, so you do not pass `--store` each time:

   ```powershell
   setx LEAFBOT_DRIVE_STORE "H:\My Drive\leafbot\store"
   ```

   Or pass `--store <path>` on every command. The script has no store path built in.

Python 3.11 or later is needed. No install step: run `python scripts/drive_store.py ...`.

## Commands

All commands accept `--store <path>` (default: the `LEAFBOT_DRIVE_STORE` variable).

| Command | What it does |
|---|---|
| `push <path> --name <name> [--kind dataset\|checkpoint\|artifact]` | Packs a file or folder, copies the parts to the store, re-reads and verifies them, writes the manifest, then updates the index. |
| `pull <name> [--version latest] --dest <dir>` | Fetches the parts (verifying each one), extracts them safely, and checks every file against the manifest. `--dest` must not exist or must be empty. |
| `list` | Lists the stored items, their latest version and total size. |
| `verify <name> [--version latest]` | Re-hashes every part in the store against the manifest. |
| `du` | Size per item and the store total. |
| `prune-local <path> --name <name>` | Deletes a local copy, but only after a fresh `verify` and a file-by-file comparison of the local copy with the stored manifest. See below. |

Options:

- `--part-size` (default `2GB`, binary units; `512MB`, `64K` also accepted).
- `--gzip`: gzip the tar stream. Leave it off for images, zips and checkpoints, which are
  already compressed.
- `--version <id>`: the version id. The default is a UTC timestamp. Reusing the same
  `--version` after an interruption resumes the push: parts already in the store and verified
  are skipped.
- `--work-dir <dir>`: local temp folder for parts (default: the system temp folder). Push
  needs free local space for the parts of one item. Pull keeps its fetched parts in
  `<work-dir>/drive-store-pull-<name>-<version>` if it fails, so a rerun resumes.
- `--dry-run`: on every writing command, prints the plan and writes nothing.
- `--log-level`: `DEBUG`, `INFO` (default) or `WARNING`. Progress and transfer rates are logged.

Example:

```powershell
python scripts/drive_store.py push data/raw/leaf_v2 --name leaf_v2 --kind dataset --part-size 2GB
python scripts/drive_store.py list
python scripts/drive_store.py verify leaf_v2
python scripts/drive_store.py pull leaf_v2 --dest data/raw/leaf_v2_restored
```

Exit code: `0` on success, `1` on any error (including a failed verification), `2` for a bad
command line.

## Store layout

```
<store>/index.json                              all items, their versions and the latest one
<store>/items/<name>/<version>/part-0000.tar    parts of one tar stream
<store>/items/<name>/<version>/manifest.json    file list (size, sha256), part list (size, sha256)
```

A version is complete only when its `manifest.json` exists. The manifest is written after every
part is verified, and the index is updated last. Both files are replaced atomically (written to
`.tmp` and renamed), so an interrupted push never shows up as a stored copy.

## What to offload

Offload what is large and not needed every day:

- raw datasets under `data/raw/` (read-only after the push; verify before pruning);
- trained checkpoints and exported weights (`models/`, `weights/`);
- finished run folders under `results/` and archived versions under `archive/`.

Keep on local disk: the code, the configs, the working set of the current phase, and anything
that the web app or the laptop pipeline loads on every start.

## Deleting local copies (`prune-local`)

`prune-local` is the only command that deletes anything, and it deletes only local files:

1. It runs a fresh `verify` of the stored version. A corrupted or incomplete copy stops it.
2. It hashes the local folder file by file and compares it with the manifest. A file that is
   missing, changed, or not in the manifest (extra) stops it.
3. Without `--yes-delete-local` (or with `--dry-run`) it only prints what would be removed.

Run the command without the flag first, read the list, then repeat it with
`--yes-delete-local`. Nothing in the store is ever deleted by this tool; there is no command
that deletes from the store.

## Fetching on a new PC or in Colab

New PC: install Google Drive for Desktop, sign in, wait until the `leafbot\store` folder has
synced (or open the files), then:

```powershell
python scripts/drive_store.py list --store "H:\My Drive\leafbot\store"
python scripts/drive_store.py pull leaf_v2 --dest data/raw/leaf_v2 --store "H:\My Drive\leafbot\store"
```

Colab: mount Drive, then use the Colab path for the store (`/content/drive/MyDrive/leafbot/store`).
Colab is not part of the test run of this phase; the commands are the same, but they have not
been run on Colab yet.

```python
!python /content/<repo>/scripts/drive_store.py pull leaf_v2 --dest /content/data/leaf_v2 \
    --store /content/drive/MyDrive/leafbot/store
```

Note that `pull` needs free space on the Colab disk for the parts and for the extracted files.

## Limits and what is not done

- Symlinks in a pushed folder are refused (push stops). Resolve or remove them first.
- Links and device files inside an archive are refused on pull; path traversal (`..`,
  absolute paths, drive letters) is refused.
- Content is not encrypted by the tool. Google Drive stores it as your Drive files.
- A file that changes while it is packed is detected only if its size changes; push the item
  again after changing it.
- Transfer speed depends on Drive for Desktop (local cache or cloud). The rates in the logs are
  what the script measured on that run; they are not a general figure.
- The tests run on fake stores in temporary folders (`tests/unit/test_drive_store.py`). The
  real Drive was used only for the smoke push/pull of a 10 MB folder recorded in the
  implementation report.
