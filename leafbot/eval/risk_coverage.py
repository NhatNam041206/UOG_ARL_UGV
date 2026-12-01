"""Risk-coverage curve and Area Under Risk-Coverage (AURC) evaluation (P6.4)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def compute_risk_coverage(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Compute the risk-coverage curve and AURC (Geifman & El-Yaniv finite-sample definition).

    Sorts all `N` samples by `scores` descending. For tied scores, the error rate within each
    tie group is distributed uniformly across its positions so AURC is permutation-invariant.
    At prefix `k = 1..N`:
    - `coverage_k = k / N`
    - `risk_k = (expected errors among top-k) / k`
    - `AURC = (1 / N) * sum_{k=1..N} risk_k`
    - `E-AURC = AURC - optimal_AURC` (excess risk over an oracle ranking all TPs before FPs).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if s.size != y.size:
        raise ValueError("scores and labels must have the same length.")

    n = int(s.size)
    if n == 0:
        return {
            "num_samples": 0,
            "overall_error_rate": 0.0,
            "aurc": 0.0,
            "optimal_aurc": 0.0,
            "e_aurc": 0.0,
            "coverages": [],
            "risks": [],
            "thresholds": [],
        }

    errors = 1.0 - (y > 0.5).astype(np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    e_sorted = errors[order].copy()

    # Average error indicator across tied scores for permutation-invariant tie handling
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and s_sorted[end] == s_sorted[idx]:
            end += 1
        if end - idx > 1:
            e_sorted[idx:end] = float(np.mean(e_sorted[idx:end]))
        idx = end

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / float(n)
    cum_errors = np.cumsum(e_sorted)
    risks = cum_errors / ks
    aurc = float(np.mean(risks))

    # Optimal oracle places all TPs (error=0) before all FPs (error=1)
    n_correct = int(np.count_nonzero(y > 0.5))
    oracle_errors = np.concatenate(
        [np.zeros(n_correct, dtype=np.float64), np.ones(n - n_correct, dtype=np.float64)]
    )
    oracle_risks = np.cumsum(oracle_errors) / ks
    optimal_aurc = float(np.mean(oracle_risks))
    e_aurc = max(0.0, aurc - optimal_aurc)

    return {
        "num_samples": n,
        "overall_error_rate": round(float(np.mean(errors)), 6),
        "aurc": round(aurc, 6),
        "optimal_aurc": round(optimal_aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "coverages": [round(float(c), 6) for c in coverages],
        "risks": [round(float(r), 6) for r in risks],
        "thresholds": [round(float(t), 6) for t in s_sorted],
    }


def save_risk_coverage_plot(
    rc_result: dict[str, Any],
    out_path: str | Path,
    *,
    selected_point: dict[str, Any] | None = None,
    title: str = "Risk-Coverage Curve",
) -> Path:
    """Save a risk-coverage curve PNG with AURC annotation and optional operating threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=100)
    cov = rc_result.get("coverages", [])
    risk = rc_result.get("risks", [])
    if cov and risk:
        ax.plot(
            cov,
            risk,
            linewidth=2.0,
            label=f"Model (AURC={rc_result['aurc']:.4f}, E-AURC={rc_result['e_aurc']:.4f})",
        )
    ax.axhline(0.05, linestyle="--", color="tab:red", linewidth=1.2, label="5% error target")
    if selected_point is not None and selected_point.get("coverage", 0.0) > 0.0:
        ax.scatter(
            [selected_point["coverage"]],
            [selected_point["error_rate"]],
            color="tab:green",
            zorder=5,
            label=(
                f"Selected thr={selected_point['threshold']:.3f} "
                f"(cov={selected_point['coverage']:.2f}, err={selected_point['error_rate']:.3f})"
            ),
        )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Coverage (fraction of detections accepted)")
    ax.set_ylabel("Selective risk (error rate among accepted)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target
