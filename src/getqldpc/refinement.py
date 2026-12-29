"""Independent variable ranking after an expensive recovery from a failed probe."""

import numpy as np
from numba import njit

from ._kernels import _bp_serial_nms_leg
from .posterior_osd import posterior_list
from .shortlist import _cost, _pack_ranked
from .transfer import assignment_count


@njit(cache=True, nogil=True)
def refine_recovery(candidate, syndrome, prior, obs, ptr, checks, check_ptr, edges,
                    reverse_order, gain, clip, max_degree, cutoff, basis, width, order):
    """Keep the incumbent unless a new feasible list has a cheaper representative.

    Called only on a feasible expansion after an infeasible original probe.
    The short reverse sweep supplies rankings, never an unchecked correction.
    """
    cost = _cost(candidate, prior)
    if cost <= cutoff:
        return 0, 0

    m = len(syndrome)
    soft = prior.copy()
    # The feedback interval exceeds this leg, so all six sweeps use fixed gain.
    _, sweeps = _bp_serial_nms_leg(
        m, len(prior), check_ptr, edges, reverse_order, gain, syndrome, 6, .1, clip,
        np.zeros(len(edges)), np.empty(max_degree), soft, np.empty(len(prior), np.uint8),
        (gain, 7, np.zeros(2, np.int64), False), (ptr, checks),
    )
    selection = soft + prior
    selection[basis] = -np.inf
    chosen, packed = _pack_ranked(ptr, checks, syndrome, selection, width)
    prices = prior[chosen]
    scores = soft[chosen]
    local_obs = np.ascontiguousarray(obs[:, chosen])
    slots = 0
    for weight in (0., 1.):
        local, reachable, _ = posterior_list(
            packed, m, width, syndrome, scores + weight * prices, prices, order + 16, local_obs, 32,
        )
        if not reachable:
            break
        slots += assignment_count(width - len(basis), order + 16, 32)
        new_cost = _cost(local, prices)
        if new_cost < cost:
            candidate[:] = 0
            candidate[chosen] = local
            cost = new_cost
    return sweeps, slots
