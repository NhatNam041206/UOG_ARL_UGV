"""Soft foliage maps shared by `BoxRefiner` and `PersonSuppressor` (training-free).

`core` is strong green (Lab a* below `lab_a_green_max`, HSV hue inside the foliage band, enough
saturation and value). `broad` is the dual-zone union of the guard (green plus yellow, rust and
brown) so diseased tissue is kept; it is only used together with a green core, never alone.
"""

from __future__ import annotations

import cv2
import numpy as np

LAB_A_GREEN_MAX = -4.0
LAB_A_WARM_MAX = 18.0
LAB_B_WARM_MIN = 10.0
HSV_H_MIN = 10
HSV_H_MAX = 95
HSV_S_MIN = 25
HSV_V_MIN = 25
CORE_H_MIN = 28


def foliage_masks(tile_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(core, broad)` boolean masks for a BGR tile."""
    lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB)
    a_chan = lab[:, :, 1].astype(np.float32) - 128.0
    b_chan = lab[:, :, 2].astype(np.float32) - 128.0
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sv_ok = (s_ch >= HSV_S_MIN) & (v_ch >= HSV_V_MIN)

    green_zone = (a_chan < LAB_A_GREEN_MAX) & (b_chan > -4.0)
    warm_zone = (a_chan >= LAB_A_GREEN_MAX) & (a_chan <= LAB_A_WARM_MAX) & (b_chan > LAB_B_WARM_MIN)
    hsv_band = sv_ok & (h_ch >= HSV_H_MIN) & (h_ch <= HSV_H_MAX)
    core = green_zone & sv_ok & (h_ch >= CORE_H_MIN) & (h_ch <= HSV_H_MAX)
    broad = green_zone | warm_zone | hsv_band
    return core, broad


def skin_fraction(tile_bgr: np.ndarray) -> float:
    """Share of skin-coloured pixels (YCrCb box rule); only used as a cheap trigger."""
    ycrcb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    return float(np.mean(mask))
