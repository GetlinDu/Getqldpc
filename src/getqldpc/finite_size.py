"""Binomial scaling checks on a common fixed-round BB memory experiment."""

from itertools import combinations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, xlogy
from scipy.stats import chi2

from .scaling import _crossing, _fit


def _collapse(curves, distances, rates):
    """Fit logit(LER) = a + b (d / d_ref)**(1/nu) log(p / pc).

    Only a positive slope and an interior critical point are interpretable.
    The search is restricted to 0 <= 1/nu <= 4 and the observed rate range.
    A profile reaching a bound leaves the corresponding parameter unresolved.
    """
    size = len(curves) * len(rates)
    reference = float(np.median(list(distances.values())))
    result = dict(status="sparse", points=size, range=[rates[0], rates[-1]] if rates else [],
                  reference_distance=reference, deviance=None, dof=size - 4, gof_p=None,
                  pc=None, pc_ci95=None, nu=None, nu_ci95=None, intercept=None, slope=None)
    if len(curves) < 3 or len(rates) < 3:
        return result
    y, n = np.array([curve[p] for curve in curves.values() for p in rates], dtype=float).T
    if min(y.sum(), (n - y).sum()) < 10:
        return result

    # Scale log p to [-1, 1] so that the four gradient components have
    # comparable magnitudes. Use the actual trial count at each grid point.
    low, high = np.log([rates[0], rates[-1]])
    mid, width = (low + high) / 2, (high - low) / 2
    x = np.tile((np.log(rates) - mid) / width, len(curves))
    length = np.repeat(np.log([distances[code] / reference for code in curves]), len(rates))
    bounds = [(None, None), (0., None), (0., 4.), (-1., 1.)]
    total = n.sum()

    def loss(theta):
        a, b, power, center = theta
        scale = np.exp(length * power)
        z = scale * (x - center)
        eta = a + b * z
        residual = n * expit(eta) - y
        gradient = np.array([residual.sum(), residual @ z, b * (residual @ (z * length)),
                             -b * (residual @ scale)])
        return (n @ np.logaddexp(0., eta) - y @ eta) / total, gradient / total

    def solve(initial, limits):
        return minimize(loss, initial, jac=True, bounds=limits, method="L-BFGS-B",
                        options={"ftol": 1e-14, "gtol": 1e-8})

    start = logit(y.sum() / total)
    opt = min((solve([start, 1., k, 0.], bounds) for k in (.5, 2.)), key=lambda r: r.fun)
    a, b, power, center = opt.x
    if not opt.success or b < 1e-6:
        return dict(result, status="unidentified")
    if abs(center) >= 1. - 1e-6:
        return dict(result, status="unbracketed")
    if min(power, 4. - power) < 1e-6:
        return dict(result, status="boundary")

    eta = a + b * np.exp(length * power) * (x - center)
    saturated = xlogy(y, y / n) + xlogy(n - y, (n - y) / n)
    deviance = max(0., 2. * (total * opt.fun + saturated.sum()))
    result["deviance"] = float(deviance)
    # Suppress the asymptotic chi-square test when fitted counts are sparse.
    if np.any(n * expit(-np.abs(eta)) < 5.):
        return result
    result["gof_p"] = float(chi2.sf(deviance, result["dof"]))
    if result["gof_p"] < .05:
        return dict(result, status="rejected")

    # Profile each parameter separately, optimizing the other three again.
    cutoff = chi2.ppf(.95, 1)

    def interval(index):
        def gap(value):
            if value == opt.x[index]:
                return -cutoff
            limits = bounds.copy()
            limits[index] = (value, value)
            fit = solve(opt.x, limits)
            if not fit.success:
                raise ValueError("Profile fit failed")
            return 2. * total * (fit.fun - opt.fun) - cutoff

        left, right = bounds[index]
        if min(gap(left), gap(right)) <= 0.:
            raise ValueError("Profile reaches the search boundary")
        return brentq(gap, left, opt.x[index]), brentq(gap, opt.x[index], right)

    try:
        k_lo, k_hi = interval(2)
        t_lo, t_hi = interval(3)
    except ValueError:
        return dict(result, status="unidentified")

    def rate(t):
        return float(np.exp(mid + width * t))

    return dict(result, status="ok", pc=rate(center), pc_ci95=[rate(t_lo), rate(t_hi)],
                nu=float(1. / power), nu_ci95=[1. / k_hi, 1. / k_lo],
                intercept=float(a), slope=float(b / width))


def analyze_finite_size(cells, *, fit_max_p=.004, crossing_range=(.005, .007)):
    """Check a single decoder on independent fixed-round SI1000 grid cells.

    Use only common physical rates in the critical band for the collapse and
    pairwise crossings. Refit without each edge of that band to probe curvature.
    For the low-p distance proxy, repeat each fit without its highest rate.
    These are sensitivity checks on the same data, not replications.
    """
    low, high = crossing_range
    if not 0. < low < high < 1. or not 0. < fit_max_p < 1.:
        raise ValueError("Invalid physical error range")
    curves, distances = {}, {}
    rounds = set()
    for cell in cells:
        code, p = cell["code"], float(cell["p"])
        d, y, n = cell["distance"], cell["failures"], cell["shots"]
        if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in (d, y, n)):
            raise ValueError("Expected integer distances and counts")
        if not 0. < p < 1. or not 0 <= y <= n or n <= 0 or d <= 0:
            raise ValueError("Invalid rate, distance or counts")
        rounds.add(cell.get("rounds", 3))
        if cell.get("noise", "si1000") != "si1000" or len(rounds) != 1:
            raise ValueError("Use SI1000 at a single round count")
        curve = curves.setdefault(code, {})
        if p in curve or distances.setdefault(code, int(d)) != d:
            raise ValueError("Duplicate rate or inconsistent distance")
        curve[p] = (int(y), int(n))
    if not curves or len(set(distances.values())) != len(curves):
        raise ValueError("Expected a nonempty grid with distinct code distances")

    curves = dict(sorted(curves.items(), key=lambda item: distances[item[0]]))
    common = set.intersection(*(set(curve) for curve in curves.values()))
    rates = sorted(p for p in common if low <= p <= high)
    critical = {code: {p: curve[p] for p in rates} for code, curve in curves.items()}
    fits, sensitivity = {}, {}
    for code, curve in curves.items():
        below = {p: counts for p, counts in curve.items() if p <= fit_max_p}
        fits[code] = _fit(below, fit_max_p)
        if below:
            del below[max(below)]
        sensitivity[code] = _fit(below, fit_max_p)
    return dict(
        fits=fits, fit_sensitivity=sensitivity,
        crossings=[_crossing((a, b), critical[a], critical[b]) for a, b in combinations(curves, 2)],
        joint=_collapse(curves, distances, rates),
        sensitivity=dict(drop_low=_collapse(curves, distances, rates[1:]),
                         drop_high=_collapse(curves, distances, rates[:-1])),
    )
