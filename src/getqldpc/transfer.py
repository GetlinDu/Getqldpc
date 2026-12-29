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


# Frozen before evaluation. See benchmarks/calibrate_memory.py and calibration.json.
MEMORY_COEFFICIENTS = {
    6: (-3.090184, .833421, .02157, -1.466895, -.912172),
    10: (2.689991, 1.35042, -.026658, 1.982018, .727486),
    12: (11.162151, 1.337835, .133793, 4.686964, -.410156),
}


def memory_map(distance, priors, rows):
    """Precompute graph features using expected fault count per detector."""
    # BB-288 is held out. Transfer the largest trained model without refitting.
    b, transfer, raw, load, size = MEMORY_COEFFICIENTS[12 if distance == 18 else distance]
    m = max(1, rows)
    offset = b + load * log(max(1e-12, priors.sum() / m)) + size * log(m / 108.)
    return offset, transfer, raw


@njit(cache=True)
def memory_risk(raw, transfer, factors):
    b, w, z = factors
    value = b + w * _logit(transfer) + z * _logit(raw)
    return 1. / (1. + exp(-min(40., max(-40., value))))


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
    return _solve_transfer(ptr, checks, syndrome, prior, posterior, obs, size, order,
                           expected, scale, threshold, basis, prior_weight, None)[:8]


@njit(cache=True, nogil=True)
def _solve_transfer(ptr, checks, syndrome, prior, posterior, obs, size, order,
                    expected, scale, threshold, basis, prior_weight, memory):
    hard, ok, mass, cost = probe(ptr, checks, syndrome, prior, posterior, obs, size, order)
    width = min(size, len(prior))
    label = np.uint64(0)
    raw = risk = -1.
    if ok and mass >= 0.:
        label = _label(hard, obs)
        raw = 1. - mass
        risk = transfer_risk(raw, (cost - expected) / scale, expected, len(syndrome), syndrome.sum())
        if memory is not None:
            risk = memory_risk(raw, risk, memory)

    if not threshold or (ok and risk < threshold and cost <= 1.5 * expected):
        return hard, ok, width, False, raw, risk, label, 0, 0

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
    # Reuse one packed system. Never add class masses across overlapping lists.
    prices = prior[chosen]
    soft = posterior[chosen]
    local_obs = np.ascontiguousarray(obs[:, chosen])
    initial_ok = ok
    retries = 0
    if memory is not None:
        if not initial_ok:
            retries = 2
        elif risk >= .15 or raw >= .05:
            retries = 1 + int(risk >= .35)

    slots = 0
    for attempt in range(1 + retries):
        if attempt == 1:
            prior_weight = .45 if initial_ok else 0.
        elif attempt == 2:
            prior_weight = 3. if initial_ok else 6.
        local, reachable, _ = posterior_list(
            packed, m, width, syndrome, soft + prior_weight * prices, prices,
            order + 16, local_obs, 32,
        )
        if not reachable:
            break
        slots += assignment_count(width - len(basis), order + 16, 32)
        new_cost = _cost(local, prices)
        if new_cost < cost:
            hard[:] = 0
            hard[chosen] = local
            cost = new_cost
            ok = True
        # Skip the last ranking once an infeasible probe has a cheap recovery.
        if attempt == 1 and not initial_ok and cost <= expected:
            break
    return hard, ok, width, True, raw, risk, label, slots, attempt
