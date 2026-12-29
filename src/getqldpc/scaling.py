"""Finite-size comparisons for the fixed three-round SI1000 BB sweep."""

from itertools import combinations
from math import exp, log

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from .benchmark import wilson_ci95


def _fit(counts, max_p):
    """Fit LER = A p**slope by binomial likelihood, including zero-error rows."""
    points = sorted(p for p in counts if p <= max_p)
    failures = sum(counts[p][0] for p in points)
    result = dict(points=len(points), failures=failures, slope=None, d_eff=None,
                  ci95_low=None, ci95_high=None, status="sparse")
    if len(points) < 3 or failures < 10:
        return result
    y, n = np.array([counts[p] for p in points], dtype=float).T
    if np.count_nonzero(y) < 2:
        return result
    if np.any(y >= .5 * n):
        result["status"] = "saturated"
        return result

    x = np.log(points)
    if np.any(np.diff(x) <= 0.):
        raise ValueError("Indistinguishable log p grid points")
    x -= x[-1]
    # The profile score at zero has this sign. Checking it analytically
    # prevents solver tolerance from turning a flat curve into a distance.
    if x @ (y * n.sum() - n * failures) <= 0.:
        result["status"] = "nonincreasing"
        return result

    def profile(slope):
        # Parametrize the intercept by the largest fitted log probability.
        # The intercept score is strictly decreasing for this fixed slope.
        offset = slope * x
        offset -= offset.max()

        def residual(peak):
            q = np.exp(peak + offset)
            return (y - n * q) / (1. - q)

        peak = brentq(lambda u: residual(u).sum(), -log(n.sum()) - 1., -1e-12)
        log_q = peak + offset
        value = y @ log_q + (n - y) @ np.log1p(-np.exp(log_q))
        return value, x @ residual(peak)

    # Two distinct failure-bearing rates ensure a finite slope optimum.
    bound = 1.
    while profile(bound)[1] > 0.:
        bound *= 2.
    slope = brentq(lambda s: profile(s)[1], 0., bound)
    result["slope"] = slope
    cutoff = profile(slope)[0] - .5 * chi2.ppf(.95, 1)

    def endpoint(step):
        while profile(slope + step)[0] > cutoff:
            step *= 2.
        return brentq(lambda s: profile(s)[0] - cutoff, *sorted((slope, slope + step)))

    # All three nominal distances are even. The profile interval is for the
    # fitted exponent times two, and need not equal the code distance.
    result.update(d_eff=2. * slope, ci95_low=2. * endpoint(-1.),
                  ci95_high=2. * endpoint(1.), status="ok")
    return result


def _crossing(codes, a, b):
    """Locate one reversal of the block-LER ordering on the common p grid."""
    result = dict(codes=list(codes), p=None, bracket=None, status="unbracketed")
    grid = sorted(a.keys() & b.keys())
    delta = [a[p][0] / a[p][1] - b[p][0] / b[p][1] for p in grid]
    nonzero = [i for i, d in enumerate(delta) if d]
    flips = [(i, j) for i, j in zip(nonzero, nonzero[1:]) if delta[i] * delta[j] < 0.]
    if not flips:
        return result
    if len(flips) > 1 or flips[0][1] - flips[0][0] > 2:
        result["status"] = "multiple"
        return result

    def separated(p):
        lo, hi = wilson_ci95(*a[p])
        other_lo, other_hi = wilson_ci95(*b[p])
        return hi < other_lo or other_hi < lo

    i, j = flips[0]
    left, right = grid[i], grid[j]
    # An interior tie between opposite signs lies on the measured grid.
    weight = delta[i] / (delta[i] - delta[j])
    p = grid[i + 1] if j > i + 1 else exp(log(left) + weight * log(right / left))
    status = "resolved" if separated(left) and separated(right) else "uncertain"
    result.update(p=p, bracket=[left, right], status=status)
    return result


def analyze(report):
    """Compute descriptive finite-size crossings and low-p distance proxies.

    A resolved crossing has disjoint pointwise Wilson intervals at both ends
    of the bracket. The comparison describes only the measured grid.
    """
    max_p = float(report["fit_max_p"])
    if not 0. < max_p < 1.:
        raise ValueError("Expected fit_max_p in (0, 1)")
    output = {}
    for method in report["methods"]:
        curves = {code: {} for code in ("bb_36", "bb_90", "bb_144")}
        for cell in report["cells"]:
            if cell["code"] not in curves or cell["noise"] != "si1000":
                continue
            curve = curves[cell["code"]]
            p = float(cell["p"])
            y, n = cell["decoders"][method]["failures"], cell["shots"]
            if not all(isinstance(k, (int, np.integer)) for k in (y, n)):
                raise ValueError("Expected integer counts")
            if not 0. < p < 1. or not 0 <= y <= n or n <= 0 or p in curve:
                raise ValueError("Invalid rates, counts or duplicate SI1000 grid point")
            curve[p] = (int(y), int(n))
        curves = {code: data for code, data in curves.items() if data}
        output[method] = dict(
            fits={code: _fit(data, max_p) for code, data in curves.items()},
            crossings=[_crossing((a, b), curves[a], curves[b]) for a, b in combinations(curves, 2)],
        )
    return output


def crossing_resamples(report, draws=5000, seed=907000):
    """Paired shot bootstrap conditional on a common two-point crossing bracket.

    Use the four joint success/failure counts at each rate to preserve the
    correlations between decoders. Report retention because a resampled
    difference can have the same sign at both ends of the observed bracket.
    """
    old, new = report["methods"]
    rng = np.random.default_rng(seed)
    curves = {}
    for cell in report["cells"]:
        if cell["noise"] != "si1000":
            continue
        n = cell["shots"]
        e = cell["effects"][old]
        joint = [e["both_failed"], e["control_only"], e["treatment_only"]]
        counts = rng.multinomial(n, np.array(joint + [n - sum(joint)]) / n, size=draws)
        curves[cell["code"], cell["p"]] = (counts[:, :1] + counts[:, 1:3]) / n

    results = []
    for a, b in zip(report["scaling"][old]["crossings"], report["scaling"][new]["crossings"], strict=True):
        if not a["bracket"] or a["bracket"] != b["bracket"] or a["codes"] != b["codes"]:
            continue
        i, j = a["codes"]
        left, right = a["bracket"]
        lo = curves[i, left] - curves[j, left]
        hi = curves[i, right] - curves[j, right]
        keep = (lo * hi < 0.).all(axis=1)
        row = dict(codes=a["codes"], bracket=a["bracket"], retained=int(keep.sum()),
                   delta_quantiles=None)
        if keep.any():
            weights = lo[keep] / (lo[keep] - hi[keep])
            crossings = left * (right / left)**weights
            row["delta_quantiles"] = np.quantile(crossings[:, 1] - crossings[:, 0], [.025, .975]).tolist()
        results.append(row)
    return dict(draws=draws, seed=seed, pairs=results)
