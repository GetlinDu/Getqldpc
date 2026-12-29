"""Bounded OSD-CS on a shortlist of likely DEM faults."""

import numpy as np
from numba import njit

from .decoder import _osd_cs_solve_packed


@njit(cache=True, nogil=True)
def solve_shortlist(
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    syndrome: np.ndarray,
    prior_llrs: np.ndarray,
    posterior: np.ndarray,
    limit: int,
    order: int,
) -> tuple[np.ndarray, bool]:
    """Solve the full syndrome on at most `limit` columns, returning a full-width estimate.

    The combined score ranks columns for both selection and pivoting. The OSD
    objective still uses the original prior LLRs. A false status means the
    selected columns cannot span the target and the caller must fall back.
    """
    if limit < 0:
        raise ValueError("Shortlist limit must be nonnegative")
    n = posterior.size
    hard = np.zeros(n, dtype=np.uint8)
    k = min(limit, n)
    if k == 0:
        return hard, not syndrome.any()

    score = posterior + prior_llrs
    chosen = np.argpartition(score, k)[:k] if k < n else np.arange(n)
    # Preserve every detector row, including those untouched by the shortlist.
    packed = np.zeros((syndrome.size, (k + 63) >> 6), dtype=np.uint64)
    for col, v in enumerate(chosen):
        bit = np.uint64(1) << np.uint64(col & 63)
        for j in range(var_ptr[v], var_ptr[v + 1]):
            packed[var_chks[j], col >> 6] |= bit

    local, ok = _osd_cs_solve_packed(
        packed, syndrome.size, k, syndrome, score[chosen], prior_llrs[chosen], order
    )
    if ok:
        for col, v in enumerate(chosen):
            hard[v] = local[col]
    return hard, ok
