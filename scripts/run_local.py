"""Thin local training entrypoint forwarding to `leafbot train local`.

Example (inside WSL after `source ~/leafbot-run/env.sh`):
    python scripts/run_local.py \\
      --sweep configs/sweeps/s0_first_run.yaml \\
      --artifact-root ~/leafbot-run/artifacts \\
      --local-data-root ~/leafbot-run/data_local \\
      --dataset-version wsl_v1 \\
      --batch 8 --workers 2 --skip-data-prep
"""

from __future__ import annotations

import sys

from leafbot.cli import app


def main(argv: list[str] | None = None) -> int:
    """Invoke `leafbot train local <argv>`."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        app(args=["train", "local", *args], standalone_mode=False)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
