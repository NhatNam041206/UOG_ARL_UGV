"""Export YOLO detectors to OpenVINO FP32/INT8 (NNCF) and ONNX Runtime Static INT8 (QOperator).

Calibration images MUST come from the training split only (<= 300 images), never val or test.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.detectors.onnx_det import letterbox
from leafbot.storage import sha256_file

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def assert_train_only_calib_dir(calib_dir: Path) -> None:
    """Refuse calibration directories that look like val or test splits (anti-leakage guard)."""
    parts_lower = {p.lower() for p in calib_dir.parts}
    forbidden = parts_lower & {"val", "valid", "validation", "test", "testing", "holdout"}
    if forbidden:
        raise ValueError(
            f"Refusing to calibrate INT8 on non-train split directory {calib_dir} "
            f"(matched forbidden path segment(s): {sorted(forbidden)}). Use TRAIN split only."
        )


def collect_calibration_images(calib_dir: Path, *, max_images: int = 300) -> list[Path]:
    """Return a deterministic stride-sampled list of <= `max_images` training image paths."""
    assert_train_only_calib_dir(calib_dir)
    if not calib_dir.is_dir():
        raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")
    all_imgs = sorted(
        p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not all_imgs:
        raise ValueError(f"No images found in calibration directory: {calib_dir}")
    if len(all_imgs) <= max_images:
        return all_imgs
    indices = np.linspace(0, len(all_imgs) - 1, num=max_images, dtype=int)
    return [all_imgs[int(i)] for i in indices]


def _load_letterbox_tensor(path: Path, imgsz: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read calibration image: {path}")
    tensor, _, _, _ = letterbox(img, imgsz)
    return tensor


def export_openvino_fp32(
    onnx_path: Path,
    out_dir: Path,
    *,
    imgsz: int,
) -> Path:
    """Convert an ONNX model to OpenVINO FP32 IR (`model.xml` + `model.bin`)."""
    import openvino as ov

    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "model.xml"
    ov_model = ov.convert_model(str(onnx_path), input=[1, 3, imgsz, imgsz])
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)
    return xml_path


def export_openvino_int8(
    fp32_xml: Path,
    out_dir: Path,
    *,
    calib_images: list[Path],
    imgsz: int,
    accuracy_aware: bool = True,
    max_drop: float = 0.015,
) -> dict[str, Any]:
    """Quantize an OpenVINO FP32 IR to INT8 via NNCF on train-split calibration images."""
    import nncf
    import openvino as ov

    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "model.xml"
    core = ov.Core()
    ov_model = core.read_model(str(fp32_xml))
    input_name = ov_model.inputs[0].any_name

    # Stream letterboxed calibration tensors on demand to keep RAM low.
    def _transform_fn(path: Path) -> dict[str, np.ndarray]:
        return {input_name: _load_letterbox_tensor(path, imgsz)}

    t0 = time.perf_counter()
    quant_method = "nncf_ptq_mixed"
    aa_note = ""

    if accuracy_aware and len(calib_images) >= 40:
        # Hold out 20% of the TRAIN calibration subset strictly inside train for accuracy control
        split_idx = max(20, int(len(calib_images) * 0.8))
        cal_part = calib_images[:split_idx]
        val_part = calib_images[split_idx:]
        cal_ds = nncf.Dataset(cal_part, _transform_fn)
        val_ds = nncf.Dataset(val_part, _transform_fn)

        # Compute FP32 reference raw outputs on the train-validation subset for cosine preservation
        fp32_compiled = core.compile_model(ov_model, "CPU")
        fp32_out_key = fp32_compiled.output(0)
        ref_outputs: list[np.ndarray] = []
        for vp in val_part:
            raw_ref = fp32_compiled([_load_letterbox_tensor(vp, imgsz)])[fp32_out_key]
            ref_outputs.append(np.array(raw_ref, copy=True))

        def _val_fn(compiled_model: Any, validation_loader: Any) -> float:
            out_key = compiled_model.output(0)
            sims: list[float] = []
            for idx, item in enumerate(validation_loader):
                tensor = (
                    item[input_name]
                    if isinstance(item, dict)
                    else _load_letterbox_tensor(Path(item), imgsz)
                )
                raw_pred = compiled_model([tensor])[out_key]
                pred = np.asarray(raw_pred, dtype=np.float32).ravel()
                ref = ref_outputs[idx].ravel().astype(np.float32)
                denom = float(np.linalg.norm(pred) * np.linalg.norm(ref))
                sims.append(float(np.dot(pred, ref) / denom) if denom > 1e-12 else 1.0)
            return float(np.mean(sims)) if sims else 0.0

        try:
            quantized = nncf.quantize_with_accuracy_control(
                ov_model,
                calibration_dataset=cal_ds,
                validation_dataset=val_ds,
                validation_fn=_val_fn,
                max_drop=max_drop,
                preset=nncf.QuantizationPreset.MIXED,
                subset_size=len(cal_part),
                fast_bias_correction=True,
            )
            quant_method = "nncf_accuracy_aware_mixed"
            aa_note = (
                f"train_calib={len(cal_part)}, train_aa_val={len(val_part)}, max_drop={max_drop}"
            )
        except Exception as exc:
            aa_note = f"accuracy_aware fallback ({type(exc).__name__}: {exc})"
            quantized = nncf.quantize(
                ov_model,
                calibration_dataset=nncf.Dataset(calib_images, _transform_fn),
                preset=nncf.QuantizationPreset.MIXED,
                subset_size=len(calib_images),
                fast_bias_correction=True,
            )
            quant_method = "nncf_ptq_mixed_fallback"
    else:
        quantized = nncf.quantize(
            ov_model,
            calibration_dataset=nncf.Dataset(calib_images, _transform_fn),
            preset=nncf.QuantizationPreset.MIXED,
            subset_size=len(calib_images),
            fast_bias_correction=True,
        )

    ov.save_model(quantized, str(xml_path), compress_to_fp16=False)
    elapsed_s = round(time.perf_counter() - t0, 2)
    bin_path = xml_path.with_suffix(".bin")
    return {
        "xml_path": str(xml_path),
        "bin_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
        "bin_sha256": sha256_file(bin_path) if bin_path.is_file() else None,
        "quant_method": quant_method,
        "notes": aa_note,
        "calib_images": len(calib_images),
        "elapsed_s": elapsed_s,
    }


def export_ort_static_int8(
    onnx_path: Path,
    out_dir: Path,
    *,
    calib_images: list[Path],
    imgsz: int,
    per_channel: bool = True,
) -> dict[str, Any]:
    """Quantize an ONNX model to Static INT8 (QOperator) on train-split calibration images."""
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out_dir.mkdir(parents=True, exist_ok=True)
    prep_path = out_dir / "model_prep.onnx"
    int8_path = out_dir / "model_int8.onnx"

    t0 = time.perf_counter()
    try:
        quant_pre_process(str(onnx_path), str(prep_path), skip_symbolic_shape=False)
        src_for_quant = prep_path
    except Exception:
        shutil.copy2(onnx_path, prep_path)
        src_for_quant = prep_path

    sess = ort.InferenceSession(str(src_for_quant), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    del sess

    class _LetterboxReader(CalibrationDataReader):
        def __init__(self, paths: list[Path]) -> None:
            self._iter = iter(paths)

        def get_next(self) -> dict[str, np.ndarray] | None:
            nxt = next(self._iter, None)
            if nxt is None:
                return None
            return {input_name: _load_letterbox_tensor(nxt, imgsz)}

    quantize_static(
        model_input=str(src_for_quant),
        model_output=str(int8_path),
        calibration_data_reader=_LetterboxReader(calib_images),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    if prep_path.is_file():
        prep_path.unlink()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "onnx_path": str(int8_path),
        "bytes": int8_path.stat().st_size,
        "sha256": sha256_file(int8_path),
        "quant_format": "QOperator",
        "calibrate_method": "MinMax",
        "per_channel": per_channel,
        "calib_images": len(calib_images),
        "elapsed_s": elapsed_s,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export ONNX detector to OpenVINO FP32/INT8 (NNCF) and ORT Static INT8."
    )
    parser.add_argument("--onnx", type=Path, required=True, help="Source FP32 .onnx path.")
    parser.add_argument("--imgsz", type=int, required=True, help="Model input resolution (square).")
    parser.add_argument(
        "--calib-dir",
        type=Path,
        required=True,
        help="TRAIN-only image directory for INT8 calibration (max 300 images).",
    )
    parser.add_argument("--max-calib", type=int, default=300, help="Max calibration images.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--targets",
        default="ov_fp32,ov_int8,ort_int8",
        help="Comma-separated export targets from {ov_fp32, ov_int8, ort_int8}.",
    )
    parser.add_argument(
        "--no-accuracy-aware",
        action="store_true",
        help="Disable NNCF accuracy-aware control and use default MIXED PTQ.",
    )
    parser.add_argument("--max-drop", type=float, default=0.015, help="NNCF max_drop target.")
    args = parser.parse_args(argv)

    if not args.onnx.is_file():
        raise FileNotFoundError(f"ONNX file not found: {args.onnx}")
    targets = {t.strip() for t in args.targets.split(",") if t.strip()}
    calib_imgs = collect_calibration_images(args.calib_dir, max_images=min(300, args.max_calib))

    meta: dict[str, Any] = {
        "source_onnx": str(args.onnx),
        "source_onnx_sha256": sha256_file(args.onnx),
        "imgsz": args.imgsz,
        "calib_dir": str(args.calib_dir),
        "calib_count": len(calib_imgs),
        "artifacts": {},
    }

    fp32_xml = args.out_dir / "ov_fp32" / "model.xml"
    if "ov_fp32" in targets or "ov_int8" in targets:
        fp32_xml = export_openvino_fp32(args.onnx, args.out_dir / "ov_fp32", imgsz=args.imgsz)
        bin_p = fp32_xml.with_suffix(".bin")
        meta["artifacts"]["ov_fp32"] = {
            "xml_path": str(fp32_xml),
            "bin_bytes": bin_p.stat().st_size if bin_p.is_file() else 0,
            "bin_sha256": sha256_file(bin_p) if bin_p.is_file() else None,
        }

    if "ov_int8" in targets:
        meta["artifacts"]["ov_int8"] = export_openvino_int8(
            fp32_xml,
            args.out_dir / "ov_int8",
            calib_images=calib_imgs,
            imgsz=args.imgsz,
            accuracy_aware=not args.no_accuracy_aware,
            max_drop=args.max_drop,
        )

    if "ort_int8" in targets:
        meta["artifacts"]["ort_int8"] = export_ort_static_int8(
            args.onnx,
            args.out_dir / "ort_int8",
            calib_images=calib_imgs,
            imgsz=args.imgsz,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
