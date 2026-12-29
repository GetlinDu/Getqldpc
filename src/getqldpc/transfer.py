"""Cross-size risk and a fixed assignment budget for alternative OSD rankings."""

from math import exp, log, sqrt

import numpy as np
from numba import njit

from .adaptive_list import _label, _logit, probe
from .gf2 import rref_packed_ordered
from .posterior_osd import posterior_list
from .shortlist import _cost, _pack_ranked

# Fitted on the BB-36/72/90 SI1000 training sweep. See calibrate_transfer.py.
COEFFICIENTS = (8.537802, .161488, 1.739917, 1.534589, 9.447063, -.225536)


def pivot_basis(packed, prior):
    """Choose a full-rank subset once per graph, preferring cheap faults."""
    order = np.argsort(prior, kind="stable").astype(np.int64)
    empty = np.empty((len(packed), 0), dtype=np.uint64)
    return rref_packed_ordered(packed, len(prior), order, empty)[2]


@njit(cache=True)
def transfer_risk(raw, excess, expected, rows, active):
    """Estimate error risk before expansion. No logical truth enters this map."""
    b, w, z, size, load, density = COEFFICIENTS
    m = max(1, rows)
    value = (b + w * _logit(raw) + z * excess + size * log(m / 108.)
             + load * log(max(1e-12, expected / m)) + density * active / sqrt(m))
    return 1. / (1. + exp(-min(40., max(-40., value))))


@njit(cache=True)
def assignment_count(free, order, triples):
    """Count zero, single, pair and triple assignments before weight pruning."""
    singles = min(free, max(3 * order, 24))
    pairs = min(free, order)
    t = min(triples, pairs)
    return 1 + singles + pairs * (pairs - 1) // 2 + t * (t - 1) * (t - 2) // 6


@njit(cache=True, nogil=True)
def solve_transfer(ptr, checks, syndrome, prior, posterior, obs, size, order,
                   expected, scale, threshold, basis, prior_weight):
    hard, ok, mass, cost = probe(ptr, checks, syndrome, prior, posterior, obs, size, order)
    width = min(size, len(prior))
    label = np.uint64(0)
    raw = risk = -1.
    if ok and mass >= 0.:
        label = _label(hard, obs)
        raw = 1. - mass
        risk = transfer_risk(raw, (cost - expected) / scale, expected, len(syndrome), syndrome.sum())

    if not threshold or (ok and risk < threshold and cost <= 1.5 * expected):
        return hard, ok, width, False, raw, risk, label, 0

    # Keep the same candidate columns and rank for every strategy. The
    # syndrome-independent basis guarantees reachability on valid inputs.
    m = len(syndrome)
    width = min(len(prior), max(size + 128, m + 96) + (2 * m if not ok else 0))
    selection = posterior + prior
    selection[basis] = -np.inf
    chosen, packed = _pack_ranked(ptr, checks, syndrome, selection, width)
    # A solved probe already has a prior-adjusted winner. Try a BP-only
    # ordering for diversity. If it failed, favor cheap pivots instead.
    if prior_weight < 0.:
        prior_weight = 0. if ok else 3.
    prices = prior[chosen]
    local, reachable, _ = posterior_list(
        packed, m, width, syndrome, posterior[chosen] + prior_weight * prices, prices,
        order + 16, np.ascontiguousarray(obs[:, chosen]), 32,
    )
    slots = 0
    if reachable:
        slots = assignment_count(width - len(basis), order + 16, 32)
        if _cost(local, prices) < cost:
            hard[:] = 0
            hard[chosen] = local
            ok = True
    return hard, ok, width, True, raw, risk, label, slots
