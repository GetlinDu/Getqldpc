"""Paired failure-rate comparisons for fixed circuit and decoder settings."""

from __future__ import annotations

from math import sqrt

import numpy as np
from scipy.stats import binomtest, chi2

from .benchmark import wilson_ci95


def paired_effect(treatment: np.ndarray, control: np.ndarray) -> dict:
    """Compare failure flags on the same shots, with positive delta meaning more failures.

    The pointwise 95% interval uses Newcombe (1998), paired method 10. The
    two-sided exact McNemar test conditions on the number of discordant pairs.
    """
    treatment, control = np.asarray(treatment), np.asarray(control)
    if treatment.ndim != 1 or treatment.size == 0 or treatment.shape != control.shape:
        raise ValueError("Expected nonempty 1-D failure arrays of the same shape")
    if treatment.dtype != np.bool_ or control.dtype != np.bool_:
        raise ValueError("Expected boolean failure flags")

    n = treatment.size
    both = int(np.count_nonzero(treatment & control))
    nt = int(np.count_nonzero(treatment))
    nc = int(np.count_nonzero(control))
    t, c = nt - both, nc - both
    delta = (t - c) / n
    p_value = float(binomtest(t, t + c).pvalue) if t + c else 1.0

    # Correct only positive correlation. A constant marginal has undefined
    # correlation and takes phi = 0, retaining uncertainty at zero failures.
    cross = n * both - nt * nc
    denom = sqrt(nt * (n - nt) * nc * (n - nc))
    if cross > 0:
        cross = max(0.0, cross - n / 2)
    phi = cross / denom if denom else 0.0
    lt, ut = wilson_ci95(nt, n)
    lc, uc = wilson_ci95(nc, n)

    def width(a: float, b: float) -> float:
        return sqrt(a * a + b * b - 2 * phi * a * b)

    return {
        "shots": n,
        "both_failed": both,
        "treatment_only": t,
        "control_only": c,
        "delta": delta,
        "ci95_low": max(-1.0, delta - width(nt / n - lt, uc - nc / n)),
        "ci95_high": min(1.0, delta + width(ut - nt / n, nc / n - lc)),
        "p_value": p_value,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Control family-wise error by Holm's step-down procedure, preserving order."""
    n = len(p_values)
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, i in enumerate(sorted(range(n), key=p_values.__getitem__)):
        p = float(p_values[i])
        if not 0 <= p <= 1:
            raise ValueError("p-values must be in [0, 1]")
        running_max = max(running_max, (n - rank) * p)
        adjusted[i] = min(1.0, running_max)
    return adjusted


def heterogeneity(effects: list[dict]) -> dict | None:
    """Approximate Cochran Q test of equal risk differences across independent circuits.

    Use one paired effect per fixed schedule at a common noise level. Skip the
    whole test when either direction has fewer than ten discordances in any
    group, a conservative guard against sparse normal approximations.
    """
    if len(effects) < 2:
        return None
    weights, deltas = [], []
    for effect in effects:
        t, c = effect["treatment_only"], effect["control_only"]
        if min(t, c) < 10:
            return None
        n, delta = effect["shots"], effect["delta"]
        # Each shot contributes -1, 0, or 1. Its square indicates discordance.
        variance = (t + c - n * delta**2) / (n * (n - 1))
        weights.append(1 / variance)
        deltas.append(delta)
    mean = np.average(deltas, weights=weights)
    q = float(np.dot(weights, (np.asarray(deltas) - mean) ** 2))
    df = len(effects) - 1
    return {"q": q, "df": df, "p_value": float(chi2.sf(q, df))}
