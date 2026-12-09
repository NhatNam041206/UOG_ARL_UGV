"""Export a COCO-pretrained yolo11n to ONNX for `PersonSuppressor` (no training involved).

Source weights: Ultralytics `yolo11n.pt` (COCO, AGPL-3.0; licence ignored for this personal demo).
The ONNX file and its SHA-256 are recorded next to the weights outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    args = ap.parse_args()
    from ultralytics import YOLO

    args.out.parent.mkdir(parents=True, exist_ok=True)
    exported = Path(YOLO(str(args.pt)).export(format="onnx", imgsz=args.imgsz, simplify=False))
    shutil.copyfile(exported, args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    pt_digest = hashlib.sha256(args.pt.read_bytes()).hexdigest()
    (args.out.parent / "person_detector.sha256").write_text(
        f"{pt_digest}  {args.pt.name}\n{digest}  {args.out.name}\n", encoding="utf-8"
    )
    print({"pt_sha256": pt_digest, "onnx_sha256": digest, "onnx": str(args.out)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
