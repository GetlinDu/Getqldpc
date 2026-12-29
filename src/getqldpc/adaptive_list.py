"""Confidence calibration and bounded expansion of the OSD candidate list."""

from math import exp, log

import numpy as np
from numba import njit

from .posterior_osd import posterior_list
from .shortlist import _cost, _pack_ranked


@njit(cache=True)
def _logit(p):
    p = min(1. - 1e-6, max(1e-6, p))
    return log(p / (1. - p))


@njit(cache=True)
def _ranked(ptr, checks, syndrome, prior, score, obs, size, order, triples):
    k = min(size, len(score))
    chosen, packed = _pack_ranked(ptr, checks, syndrome, score, k)
    local, ok, mass = posterior_list(
        packed, len(syndrome), k, syndrome, score[chosen], prior[chosen], order,
        np.ascontiguousarray(obs[:, chosen]), triples,
    )
    hard = np.zeros(len(score), np.uint8)
    if ok:
        hard[chosen] = local
    return hard, ok, mass, _cost(local, prior[chosen]) if ok else np.inf


@njit(cache=True, nogil=True)
def probe(ptr, checks, syndrome, prior, posterior, obs, size, order):
    """The initial list uses the same ranking and windows as v0.7."""
    return _ranked(ptr, checks, syndrome, prior, posterior + prior, obs, size, order, 20)


# Intercept, log-odds slope and standardized cost slope, fitted only once on
# the archived BB-36/72 SI1000 data by benchmarks/calibrate_risk.py.
POST_COEFFICIENTS = (-1.387942, .249340, 1.103424)


@njit(cache=True)
def calibrated_risk(raw, excess):
    intercept, slope, weight = POST_COEFFICIENTS
    x = intercept + slope * _logit(raw) + weight * excess
    return 1. / (1. + exp(-min(40., max(-40., x))))


@njit(cache=True)
def _label(hard, obs):
    label = np.uint64(0)
    for j in range(len(hard)):
        if hard[j]:
            for i in range(obs.shape[0]):
                label ^= np.uint64(obs[i, j]) << np.uint64(i)
    return label


@njit(cache=True, nogil=True)
def solve_adaptive(ptr, checks, syndrome, prior, posterior, obs, size, order,
                   expected, scale, threshold):
    """Retry an infeasible or risky list once with a larger search window.

    Report risk and label *before* expansion. A negative risk means there was
    no initial class to score. Overlapping lists are never counted twice.
    """
    hard, ok, mass, cost = probe(ptr, checks, syndrome, prior, posterior, obs, size, order)
    width = min(size, len(prior))
    label = np.uint64(0)
    raw = risk = -1.
    if ok and mass >= 0.:
        label = _label(hard, obs)
        raw = 1. - mass
        risk = calibrated_risk(raw, (cost - expected) / scale)

    costly = ok and cost > 1.5 * expected
    expand = threshold > 0. and (not ok or risk >= threshold or costly)
    if expand:
        # Leave room for free columns even when there are more rows than
        # the original shortlist. Grow the pair and triple windows as well.
        width = min(len(prior), max(size + 128, len(syndrome) + 96))
        other, reachable, _, price = _ranked(
            ptr, checks, syndrome, prior, posterior + prior, obs, width, order + 16, 32,
        )
        if reachable and price < cost:
            hard, ok, cost = other, True, price
    if costly:
        # Keep the v0.7 prior-heavy rescue for an expensive representative.
        other, reachable, _, price = _ranked(
            ptr, checks, syndrome, prior, posterior + 3. * prior, obs, width, min(order, 48), 20,
        )
        if reachable and price < cost:
            hard, ok = other, True
    return hard, ok, width, expand, raw, risk, label
