"""Expected Calibration Error (15-bin ECE) and reliability diagram plotting (P6.3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def compute_ece(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error (ECE) on `[0, 1]`.

    Bin 0 spans `[0.0, 1/M]`; bins `b = 1..M-1` span `(b/M, (b+1)/M]`.
    `ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|`.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if s.size != y.size:
        raise ValueError("scores and labels must have the same length.")

    n_total = int(s.size)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict[str, Any]] = []
    ece = 0.0

    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (s >= lo) & (s <= hi) if idx == 0 else (s > lo) & (s <= hi)
        count = int(np.count_nonzero(mask))
        if count > 0 and n_total > 0:
            avg_conf = float(np.mean(s[mask]))
            avg_acc = float(np.mean(y[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
        else:
            avg_conf = None
            avg_acc = None
            gap = 0.0
        bins_out.append(
            {
                "bin_index": idx,
                "lower": round(lo, 6),
                "upper": round(hi, 6),
                "count": count,
                "avg_conf": round(avg_conf, 6) if avg_conf is not None else None,
                "avg_acc": round(avg_acc, 6) if avg_acc is not None else None,
                "gap": round(gap, 6),
            }
        )

    return {
        "ece": round(float(ece), 6),
        "n_bins": int(n_bins),
        "num_samples": n_total,
        "bins": bins_out,
    }


def save_reliability_diagram(
    ece_before: dict[str, Any],
    out_path: str | Path,
    *,
    ece_after: dict[str, Any] | None = None,
    title: str = "Reliability Diagram",
) -> Path:
    """Save a reliability diagram PNG comparing raw (and optional calibrated) bin accuracy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=100)
    ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="gray", label="Perfect calibration")

    def _plot_series(ece_res: dict[str, Any], label_prefix: str, marker: str) -> None:
        xs: list[float] = []
        ys: list[float] = []
        for b in ece_res.get("bins", []):
            if b["count"] > 0 and b["avg_conf"] is not None and b["avg_acc"] is not None:
                xs.append(float(b["avg_conf"]))
                ys.append(float(b["avg_acc"]))
        if xs:
            ax.plot(
                xs,
                ys,
                marker=marker,
                linewidth=1.8,
                label=f"{label_prefix} (ECE={ece_res['ece']:.4f})",
            )

    _plot_series(ece_before, "Before", "o")
    if ece_after is not None:
        _plot_series(ece_after, "After", "s")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy (TP fraction)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target
