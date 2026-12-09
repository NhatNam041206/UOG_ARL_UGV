"""SYNTHETIC sequence benchmark for the PersistenceGate (guard v2 section 1).

Real consecutive webcam frames do not exist yet (boss clips: not measured), so every sequence
here is built from still images by jittering, scaling and noising copies:

  leaf sequences   `wsl_v2` val images with ground truth (the val split is only used to measure)
  noise sequences  negatives DEV images (COCO easy+hard) and drawings DEV images
  scene-cut stress a different negative image at every frame (unrealistic upper bound)

The real detectors run on every frame once (cached); the stage chain after the detector
(tracker -> confidence -> guard -> persistence) is replayed per configuration exactly as
`Pipeline.process_frame` orders it. Frames are regenerated from a per-sequence seed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.confidence.calibrate import load_calibrator
from leafbot.confidence.leafness_guard import LeafnessGuard
from leafbot.confidence.persistence_gate import PersistenceGate
from leafbot.confidence.reject import RejectPolicy, apply_confidence_and_reject
from leafbot.core.config import ConfidenceConfig, PersistenceGateConfig
from leafbot.core.types import Frame
from leafbot.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from scripts.fit_leafness_guard import DEFAULT_OV_CAL, DEFAULT_Y11_CAL
from scripts.guard2_common import (
    ACCEPT,
    COCO_MANIFEST,
    DEFAULT_DATA_ROOT,
    DEFAULT_NEG_ROOT,
    DEFAULT_OUT,
    DRAW_MANIFEST,
    MODELS,
    build_detectors,
    detect_rows,
    dets_from_rows,
    load_coco_split,
    load_manifest_rows,
    load_pickle,
    save_pickle,
)
from scripts.guard2_fit import guard_cfg_from, v1_params

N_FRAMES = 24
SEED = 777


def perturb(
    img: np.ndarray, seed: int, t: int, strong: bool
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Frame `t` of a jittered sequence; returns `(image, (dx, dy, scale))` of the affine."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 2.0, size=(N_FRAMES, 2))
    drift = np.cumsum(steps, axis=0)
    drift = np.clip(drift, -12, 12)
    scales = 1.0 + np.clip(np.cumsum(rng.normal(0, 0.006, size=N_FRAMES)), -0.04, 0.04)
    noise_sigma = rng.uniform(2.0, 9.0 if strong else 5.0)
    bright = rng.uniform(0.9, 1.1, size=N_FRAMES)
    h, w = img.shape[:2]
    dx, dy = float(drift[t, 0]), float(drift[t, 1])
    sc = float(scales[t])
    m = np.array([[sc, 0, dx + (1 - sc) * w / 2], [0, sc, dy + (1 - sc) * h / 2]], dtype=np.float32)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    nrng = np.random.default_rng(seed * 1000 + t)
    f = out.astype(np.float32) * float(bright[t]) + nrng.normal(0, noise_sigma, size=out.shape)
    return np.clip(f, 0, 255).astype(np.uint8), (dx, dy, sc)


def affine_box(
    box: np.ndarray, dxyz: tuple[float, float, float], hw: tuple[int, int]
) -> list[float]:
    dx, dy, sc = dxyz
    h, w = hw
    x1, y1, x2, y2 = (float(v) for v in box)
    return [
        sc * x1 + dx + (1 - sc) * w / 2,
        sc * y1 + dy + (1 - sc) * h / 2,
        sc * x2 + dx + (1 - sc) * w / 2,
        sc * y2 + dy + (1 - sc) * h / 2,
    ]


def _iou(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def build_sequences(n_leaf: int, n_noise: int, n_draw: int) -> list[dict[str, Any]]:
    seqs: list[dict[str, Any]] = []
    coco, gt = load_coco_split(DEFAULT_DATA_ROOT / "coco_val.json")
    val = [im for im in coco["images"] if int(im["id"]) in gt]
    step = max(1, len(val) // n_leaf)
    for i, im in enumerate(val[::step][:n_leaf]):
        seqs.append(
            {
                "kind": "leaf",
                "path": str(DEFAULT_DATA_ROOT / "images" / im["file_name"]),
                "gt": gt[int(im["id"])],
                "seed": SEED + i,
                "strong": False,
            }
        )
    neg = load_manifest_rows(COCO_MANIFEST, "dev", ("easy", "hard"))
    neg = neg[:: max(1, len(neg) // n_noise)][:n_noise]
    for i, r in enumerate(neg):
        seqs.append(
            {
                "kind": "noise_coco",
                "path": str(DEFAULT_NEG_ROOT / r["rel_path"]),
                "seed": SEED + 1000 + i,
                "strong": True,
            }
        )
    dr = load_manifest_rows(DRAW_MANIFEST, "dev")
    dr = dr[:: max(1, len(dr) // n_draw)][:n_draw]
    for i, r in enumerate(dr):
        seqs.append(
            {
                "kind": "noise_drawings",
                "path": str(DEFAULT_NEG_ROOT / r["rel_path"]),
                "seed": SEED + 2000 + i,
                "strong": True,
            }
        )
    return seqs


def detect_all(seqs: list[dict[str, Any]], out: Path) -> None:
    detectors = build_detectors()
    t0 = time.perf_counter()
    for si, s in enumerate(seqs):
        base = cv2.imread(s["path"], cv2.IMREAD_COLOR)
        s["hw"] = base.shape[:2]
        s["frames"] = []
        for t in range(N_FRAMES):
            img, aff = perturb(base, s["seed"], t, s["strong"])
            s["frames"].append({"aff": aff, "dets": detect_rows(detectors, img, t)})
        if (si + 1) % 10 == 0:
            print(f"[seq] {si + 1}/{len(seqs)} {time.perf_counter() - t0:.0f}s", flush=True)
    save_pickle(seqs, out / "seq_cache.pkl")


def replay(
    seqs: list[dict[str, Any]],
    model: str,
    gate_cfg: PersistenceGateConfig | None,
    guard: LeafnessGuard | None,
    cal_path: Path,
) -> dict[str, Any]:
    """Replay the stage chain for every sequence; returns per-sequence accepted boxes."""
    cal = load_calibrator(cal_path)
    policy = RejectPolicy(accept_threshold=ACCEPT)
    out: list[dict[str, Any]] = []
    for si, s in enumerate(seqs):
        tracker = ByteTrackTracker(ByteTrackConfig())
        gate = PersistenceGate(gate_cfg) if gate_cfg is not None else None
        base = cv2.imread(s["path"], cv2.IMREAD_COLOR) if guard is not None else None
        if guard is not None:
            guard.reset()
        acc_per_frame: list[list[list[float]]] = []
        for t, fr in enumerate(s["frames"]):
            img = np.zeros((1, 1, 3), np.uint8)
            if base is not None:
                img, _ = perturb(base, s["seed"], t, s["strong"])
            frame = Frame(
                image=img, frame_id=t, timestamp=float(t), session_id=f"s{si}", camera_id="c"
            )
            dets = dets_from_rows(fr["dets"][model], accept=-1.0)  # statuses set by confidence
            for d in dets:
                d.status = "accepted"
                d.reject_reason = None
            dets = tracker.update(dets, frame)
            dets, _, _ = apply_confidence_and_reject(
                dets,
                frame,
                ConfidenceConfig(),
                calibrator=None,
                reject_policy=policy,
                tracker=tracker,
            )
            if guard is not None:
                dets = guard.evaluate(dets, frame)
            if gate is not None:
                dets = gate.evaluate(dets, frame)
            acc_per_frame.append([list(d.box_xyxy) for d in dets if d.status == "accepted"])
        out.append({"acc": acc_per_frame})
    _ = cal
    return {"seqs": out}


def metrics(seqs: list[dict[str, Any]], base: dict, gated: dict, n_window: int) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for kind in ("noise_coco", "noise_drawings"):
        idx = [i for i, s in enumerate(seqs) if s["kind"] == kind]
        b = sum(len(f) for i in idx for f in base["seqs"][i]["acc"])
        g = sum(len(f) for i in idx for f in gated["seqs"][i]["acc"])
        n_frames = len(idx) * N_FRAMES
        res[kind] = {
            "n_sequences": len(idx),
            "false_boxes_gate_off": b,
            "false_boxes_gate_on": g,
            "per_frame_off": round(b / max(1, n_frames), 4),
            "per_frame_on": round(g / max(1, n_frames), 4),
            "relative_reduction_pct": round((1 - g / b) * 100, 2) if b else None,
        }
    idx = [i for i, s in enumerate(seqs) if s["kind"].startswith("noise")]
    b = sum(len(f) for i in idx for f in base["seqs"][i]["acc"])
    g = sum(len(f) for i in idx for f in gated["seqs"][i]["acc"])
    res["noise_all"] = {
        "false_boxes_gate_off": b,
        "false_boxes_gate_on": g,
        "relative_reduction_pct": round((1 - g / b) * 100, 2) if b else None,
    }
    # leaf tracks
    tracks = lost = 0
    delays: list[int] = []
    frames_base = frames_gate = 0
    for i, s in enumerate(seqs):
        if s["kind"] != "leaf":
            continue
        for g_box in s["gt"]:
            gts = [affine_box(g_box, fr["aff"], s["hw"]) for fr in s["frames"]]
            mb = [
                any(_iou(b_, gts[t]) >= 0.5 for b_ in base["seqs"][i]["acc"][t])
                for t in range(N_FRAMES)
            ]
            mg = [
                any(_iou(b_, gts[t]) >= 0.5 for b_ in gated["seqs"][i]["acc"][t])
                for t in range(N_FRAMES)
            ]
            if sum(mb) < N_FRAMES // 2:
                continue
            tracks += 1
            first_b = mb.index(True)
            late = [t for t in range(N_FRAMES) if mg[t] and t >= n_window]
            if not late:
                lost += 1
            if True in mg:
                delays.append(mg.index(True) - first_b)
            frames_base += sum(mb[n_window:])
            frames_gate += sum(mg[n_window:])
    res["leaf"] = {
        "n_tracks_baseline_matched": tracks,
        "tracks_lost": lost,
        "track_loss_pct": round(lost / max(1, tracks) * 100, 2),
        "frame_retention_after_window_pct": round(frames_gate / max(1, frames_base) * 100, 2),
        "startup_delay_frames_median": float(np.median(delays)) if delays else None,
        "startup_delay_frames_max": int(max(delays)) if delays else None,
        "n_delay_samples": len(delays),
    }
    return res


def scene_cut_stress(cache: dict, model: str, gate_cfg: PersistenceGateConfig, n: int = 60) -> dict:
    """Different negative image at every frame (unrealistic stress): gate on/off false boxes."""
    rng = np.random.default_rng(5)
    items = cache["neg_dev"] + cache["draw_dev"]
    gate = PersistenceGate(gate_cfg)
    off = on = 0
    for s in range(n):
        gate.reset()
        for t in range(N_FRAMES):
            it = items[int(rng.integers(len(items)))]
            dets = dets_from_rows(it["dets"][model])
            fr = Frame(
                image=np.zeros((1, 1, 3), np.uint8),
                frame_id=t,
                timestamp=0.0,
                session_id=f"x{s}",
                camera_id="c",
            )
            off += sum(1 for d in dets if d.status == "accepted")
            dets = gate.evaluate(dets, fr)
            on += sum(1 for d in dets if d.status == "accepted")
    return {
        "false_boxes_gate_off": off,
        "false_boxes_gate_on": on,
        "relative_reduction_pct": round((1 - on / off) * 100, 2) if off else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-leaf", type=int, default=60)
    ap.add_argument("--n-noise", type=int, default=60)
    ap.add_argument("--n-draw", type=int, default=40)
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument(
        "--subsample", type=int, default=1, help="keep every Nth sequence of each kind (memory)"
    )
    args = ap.parse_args()
    if args.detect:
        seqs = build_sequences(args.n_leaf, args.n_noise, args.n_draw)
        detect_all(seqs, args.out)
        return 0
    seqs = load_pickle(args.out / "seq_cache.pkl")
    if args.subsample > 1:
        kept: list[dict[str, Any]] = []
        for kind in sorted({s["kind"] for s in seqs}):
            kept += [s for s in seqs if s["kind"] == kind][:: args.subsample]
        seqs = kept
    cache = load_pickle(args.out / "det_cache.pkl")
    cal_paths = {MODELS[0]: DEFAULT_Y11_CAL, MODELS[1]: DEFAULT_OV_CAL}
    guard_v1 = LeafnessGuard(guard_cfg_from(v1_params()))
    gate_variants = {
        "default_k4n6g2": PersistenceGateConfig(enabled=True),
        "k3n5g2": PersistenceGateConfig(enabled=True, k=3, n=5),
        "k2n3g1": PersistenceGateConfig(enabled=True, k=2, n=3, grace=1),
        "k4n6g2_no_rescue": PersistenceGateConfig(enabled=True, rescue_low_score=False),
        "k4n6g2_hold": PersistenceGateConfig(enabled=True, hold_missing=True),
    }
    report: dict[str, Any] = {
        "subsample": args.subsample,
        "n_sequences": len(seqs),
        "n_frames_per_sequence": N_FRAMES,
        "synthetic": True,
        "models": {},
    }
    for model in MODELS:
        print(model, "start", flush=True)
        report["models"][model] = {}
        for base_name, guard in (("L1_only", None), ("L1_plus_guard_v1", guard_v1)):
            base = replay(seqs, model, None, guard, cal_paths[model])
            for vname, vcfg in gate_variants.items():
                gated = replay(seqs, model, vcfg, guard, cal_paths[model])
                report["models"][model][f"{base_name}/{vname}"] = metrics(seqs, base, gated, vcfg.n)
        report["models"][model]["scene_cut_stress"] = scene_cut_stress(
            cache, model, gate_variants["default_k4n6g2"]
        )
        print(model, "done", flush=True)
    (args.out / "sequence_bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
