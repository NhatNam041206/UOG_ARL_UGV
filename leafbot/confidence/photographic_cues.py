"""Cheap flatness / photographic cues for drawings, prints and flat shapes (guard v2).

Five candidate cues are computed on the guard's small BGR work tile. Each returns a raw value;
`normalise_cue` maps it to [0, 1] (1 = photographic, 0 = flat or drawn) with fixed constants
that were chosen from `wsl_v2` TRAIN positives and the negatives/drawings DEV halves only (see
the guard2 implementation report). Only cues that passed the AUROC check are given a non-zero
weight in `LeafnessGuardConfig`; the others stay available for analysis.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

CUE_NAMES: tuple[str, ...] = ("colorvar", "edgesoft", "ncolors", "shading", "satent")

# (midpoint, scale) of the logistic map raw -> [0, 1]. Set from TRAIN/DEV quantiles; see report.
CUE_NORM: dict[str, tuple[float, float]] = {
    # Adopted cues: midpoint between the TRAIN true-positive median and the drawings DEV median,
    # scale about a fifth of that gap (guard2 report, section "Flatness cues").
    "colorvar": (4.3, 1.3),
    "ncolors": (0.39, 0.07),
    "satent": (0.73, 0.07),
    # Not adopted (AUROC below 0.5 on drawings: soft anti-aliased edges and smooth fills make the
    # drawings score "more photographic" than photos); kept only so the analysis can be rerun.
    "edgesoft": (0.5, 0.15),
    "shading": (20.0, 8.0),
}
ADOPTED_CUES: tuple[str, ...] = ("colorvar", "ncolors", "satent")


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def raw_cues(tile_bgr: np.ndarray) -> dict[str, float]:
    """Return the five raw cue values for one BGR tile (about 0.3 ms at 64x64)."""
    lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = lab[:, :, 0]

    # 1. local colour variance: mean 3x3 local std over L, a, b
    mean = cv2.blur(lab, (3, 3))
    mean_sq = cv2.blur(lab * lab, (3, 3))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    colorvar = float(local_std.mean())

    # 2. edge sharpness histogram: share of soft gradients among all non-flat gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    g = (np.abs(gx) + np.abs(gy)) * 0.5
    soft = float(np.mean((g >= 3.0) & (g < 24.0)))
    strong = float(np.mean(g >= 60.0))
    edgesoft = soft / (soft + strong + 1e-6)

    # 3. number of distinct colours: normalised entropy of a 3-bit-per-channel histogram
    q = (tile_bgr >> 5).astype(np.int32)
    idx = (q[:, :, 0] << 6) | (q[:, :, 1] << 3) | q[:, :, 2]
    hist = np.bincount(idx.ravel(), minlength=512).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    ncolors = float(-(p * np.log(p)).sum() / math.log(512.0))

    # 4. shading gradient: std of the low-pass luminance
    low = cv2.GaussianBlur(gray, (0, 0), 4.0)
    shading = float(low.std())

    # 5. saturation entropy over non-dark pixels
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
    s_vals = hsv[:, :, 1][hsv[:, :, 2] >= 25]
    if s_vals.size < 8:
        satent = 0.0
    else:
        h2 = np.bincount((s_vals >> 3).astype(np.int64), minlength=32).astype(np.float64)
        p2 = h2[h2 > 0] / h2.sum()
        satent = float(-(p2 * np.log(p2)).sum() / math.log(32.0))

    return {
        "colorvar": colorvar,
        "edgesoft": edgesoft,
        "ncolors": ncolors,
        "shading": shading,
        "satent": satent,
    }


def normalise_cue(name: str, value: float) -> float:
    """Map a raw cue value to [0, 1] with the fixed logistic constants in `CUE_NORM`."""
    mid, scale = CUE_NORM[name]
    return float(_sigmoid((float(value) - mid) / scale))
