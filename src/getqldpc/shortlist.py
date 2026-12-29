"""Bounded OSD-CS on a shortlist of likely DEM faults."""

import numpy as np
from numba import njit

from ._kernels import _osd_cs_solve_packed
from .posterior_osd import posterior_osd


@njit(cache=True, nogil=True)
def solve_shortlist(
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    syndrome: np.ndarray,
    prior_llrs: np.ndarray,
    posterior: np.ndarray,
    limit: int,
    order: int,
    observables=None,
    retry_cost=np.inf,
) -> tuple[np.ndarray, bool]:
    """Solve the full syndrome on at most `limit` columns, returning a full-width estimate.

    The combined score ranks columns for both selection and pivoting. The OSD
    objective still uses the original prior LLRs. A false status means the
    selected columns cannot span the target and the caller must fall back.
    In posterior mode only, retry a costly solution with more weight on the
    prior during selection. Never sum overlapping lists as independent evidence.
    """
    if limit < 0:
        raise ValueError("Shortlist limit must be nonnegative")
    score = posterior + prior_llrs
    hard, ok = _solve_ranked(var_ptr, var_chks, syndrome, prior_llrs, score, limit, order, observables)
    if ok and observables is not None and observables.shape[0] <= 64:
        cost = _cost(hard, prior_llrs)
        if cost > retry_cost:
            other, reachable = _solve_ranked(
                var_ptr, var_chks, syndrome, prior_llrs, posterior + 3. * prior_llrs,
                limit, min(order, 48), observables,
            )
            if reachable and _cost(other, prior_llrs) < cost:
                return other, True
    return hard, ok


@njit(cache=True)
def _cost(hard, prior):
    total = 0.
    for j in range(len(hard)):
        if hard[j]:
            total += prior[j]
    return total


@njit(cache=True)
def _solve_ranked(var_ptr, var_chks, syndrome, prior_llrs, score, limit, order, observables):
    n = score.size
    hard = np.zeros(n, dtype=np.uint8)
    k = min(limit, n)
    if k == 0:
        return hard, not syndrome.any()

    chosen, packed = _pack_ranked(var_ptr, var_chks, syndrome, score, k)
    if observables is None:
        local, ok = _osd_cs_solve_packed(
            packed, syndrome.size, k, syndrome, score[chosen], prior_llrs[chosen], order
        )
    else:
        local, ok = posterior_osd(
            packed, syndrome.size, k, syndrome, score[chosen], prior_llrs[chosen], order,
            np.ascontiguousarray(observables[:, chosen]),
        )
    if ok:
        for col, v in enumerate(chosen):
            hard[v] = local[col]
    return hard, ok


@njit(cache=True)
def _pack_ranked(var_ptr, var_chks, syndrome, score, k):
    n = score.size
    chosen = np.argpartition(score, k)[:k] if k < n else np.arange(n)
    # Preserve every detector row, including those untouched by the shortlist.
    packed = np.zeros((syndrome.size, (k + 63) >> 6), dtype=np.uint64)
    for col, v in enumerate(chosen):
        bit = np.uint64(1) << np.uint64(col & 63)
        for j in range(var_ptr[v], var_ptr[v + 1]):
            packed[var_chks[j], col >> 6] |= bit
    return chosen, packed
