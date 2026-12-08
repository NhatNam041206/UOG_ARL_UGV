"""CLI for streaming dataset audits (dimensions, EXIF, corrupt files, pHash near-dups)."""

from __future__ import annotations

import argparse
from pathlib import Path

from leafbot.data.audit import audit_dataset, get_free_ram_gb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream-audit image datasets or zip archives.")
    parser.add_argument("--name", required=True, help="Logical dataset name for the report.")
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        help="Input directory or .zip archive (repeatable).",
    )
    parser.add_argument(
        "--class-mode",
        choices=("parent", "zip_stem", "none"),
        default="parent",
        help="How to infer class label per image.",
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=6,
        help="Max 64-bit pHash Hamming distance for near-duplicate clustering.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    free_ram = get_free_ram_gb()
    if free_ram is not None and free_ram < 0.5:
        print(f"WARNING: very low free RAM ({free_ram:.2f} GiB) before audit.")

    report = audit_dataset(
        args.inputs,
        dataset_name=args.name,
        max_hamming=args.max_hamming,
        class_mode=args.class_mode,
    )
    payload = report.to_json()
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
        print(f"Wrote audit report to {args.out_json}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
