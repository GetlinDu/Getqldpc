"""Marginalize over logical classes in a bounded OSD-CS candidate list."""

import numpy as np
from numba import njit

from .decoder import _osd_cs_solve_packed
from .gf2 import popcount_uint64, rref_packed_ordered


@njit(cache=True, nogil=True)
def posterior_osd(packed, m, k, syndrome, soft, prior, order, obs):
    """Retain the exact v0.7 candidate set, accumulation order and return type."""
    hard, ok, _ = _posterior_list(packed, m, k, syndrome, soft, prior, order, obs, 20, False)
    return hard, ok


@njit(cache=True, nogil=True)
def posterior_list(packed, m, k, syndrome, soft, prior, order, obs, triple_limit=20):
    """Return (representative, solved, winner probability) on this candidate list.

    A negative probability marks an infeasible list or a minimum-cost fallback.
    Omitted individual patterns weigh less than exp(-40) relative to the best.
    For N candidates the absolute error in any class probability is bounded by
    N * exp(-40) in exact arithmetic. Only the v0.8 interface prunes patterns.
    """
    if triple_limit < 0:
        raise ValueError("triple_limit must be nonnegative")
    return _posterior_list(packed, m, k, syndrome, soft, prior, order, obs, triple_limit, True)


@njit(cache=True, nogil=True)
def _posterior_list(packed, m, k, syndrome, soft, prior, order, obs, triple_limit, prune):
    if order <= 0 or k == 0 or obs.shape[0] > 64:
        hard, ok = _osd_cs_solve_packed(packed, m, k, syndrome, soft, prior, order)
        return hard, ok, -1.

    hard = np.zeros(k, dtype=np.uint8)
    columns = np.argsort(soft)
    rhs = np.empty((m, 1), dtype=np.uint64)
    for r in range(m):
        rhs[r, 0] = syndrome[r] & 1
    reduced, target, pivots, rank = rref_packed_ordered(packed, k, columns, rhs)
    for r in range(rank, m):
        if target[r, 0]:
            return hard, False, -1.

    singles = min(k - rank, max(3 * order, 24))
    pairs = min(k - rank, order)
    # Index zero denotes no free column. All other indices are in BP order.
    is_pivot = np.zeros(k, dtype=np.bool_)
    for col in pivots:
        is_pivot[col] = True
    free = np.zeros(singles + 1, dtype=np.int64)
    j = 0
    for col in columns:
        if j == singles:
            break
        if not is_pivot[col]:
            j += 1
            free[j] = col

    labels = np.zeros(k, dtype=np.uint64)
    for i in range(obs.shape[0]):
        for col in range(k):
            labels[col] |= np.uint64(obs[i, col]) << np.uint64(i)

    # With equal positive priors the total cost depends only on weight.
    # Repeated addition preserves the rounding of the general enumeration.
    uniform = prune and prior[0] > 0. and np.all(prior == prior[0])
    costs_by_weight = np.zeros(k + 1 if uniform else 0)
    if uniform:
        for i in range(k):
            costs_by_weight[i + 1] = costs_by_weight[i] + prior[0]
    free_labels = labels[free]
    free_labels[0] = 0
    base_label = np.uint64(0)

    # Transpose just the selected RREF columns, packing 64 pivot bits per word.
    words = (rank + 63) >> 6
    base = np.zeros(words, dtype=np.uint64)
    window = np.zeros((singles + 1, words), dtype=np.uint64)
    prices = np.zeros(singles + 1)
    for r in range(rank):
        base[r >> 6] |= target[r, 0] << np.uint64(r & 63)
        if uniform and target[r, 0]:
            base_label ^= labels[pivots[r]]
    for a in range(1, singles + 1):
        col = free[a]
        prices[a] = prior[col]
        for r in range(rank):
            bit = (reduced[r, col >> 6] >> np.uint64(col & 63)) & np.uint64(1)
            window[a, r >> 6] |= bit << np.uint64(r & 63)
            if uniform and bit:
                # Include the logical effect of this free column's pivot flips.
                free_labels[a] ^= labels[pivots[r]]

    # Use the cheapest pivot cost as a lower bound before scanning set bits.
    lower = np.inf
    if prune and rank:
        for col in pivots:
            lower = min(lower, prior[col])
    triples = min(triple_limit, pairs)
    n = 1 + singles + pairs * (pairs - 1) // 2 + triples * (triples - 1) * (triples - 2) // 6
    costs = np.empty(n)
    classes = np.empty(n, dtype=np.uint64)
    choices = np.empty((n, 3), dtype=np.int64)
    t = 0
    minimum = np.inf
    for a in range(triples + 1):
        limit = triples if a else pairs
        for b in range(a + 1 if a else 0, limit + 1):
            for c in range(b + 1 if b else 0, (limit if b else singles) + 1):
                cost = prices[a] + prices[b] + prices[c]
                weight = 0
                if prune and rank and lower > 0.:
                    for w in range(words):
                        bits = base[w] ^ window[a, w] ^ window[b, w] ^ window[c, w]
                        weight += np.int64(popcount_uint64(bits))
                    if cost + lower * weight > minimum + 40.:
                        continue
                label = free_labels[a] ^ free_labels[b] ^ free_labels[c]
                if uniform:
                    cost = costs_by_weight[weight + (a != 0) + (b != 0) + (c != 0)]
                    label ^= base_label
                for w in range(0 if uniform else words):
                    bits = base[w] ^ window[a, w] ^ window[b, w] ^ window[c, w]
                    while bits:
                        # Count the bits below the lowest set bit, then remove it.
                        below = (bits & -bits) - np.uint64(1)
                        r = (w << 6) + np.int64(popcount_uint64(below))
                        col = pivots[r]
                        cost += prior[col]
                        label ^= labels[col]
                        bits &= bits - np.uint64(1)
                if prune and cost > minimum + 40.:
                    continue
                minimum = min(minimum, cost)
                costs[t] = cost
                classes[t] = label
                choices[t, 0], choices[t, 1], choices[t, 2] = a, b, c
                t += 1

    # Scale every class by the same factor to prevent underflow at high cost.
    size = 1
    while size < 2 * t:
        size *= 2
    slots = np.full(size, -1, dtype=np.int64)
    masses = np.zeros(t)
    best = np.empty(t, dtype=np.int64)
    groups = 0
    for i in range(t):
        if prune and costs[i] > minimum + 40.:
            continue
        label = classes[i]
        pos = np.int64(label ^ (label >> np.uint64(32))) & (size - 1)
        while slots[pos] >= 0 and classes[best[slots[pos]]] != label:
            pos = (pos + 1) & (size - 1)
        slot = slots[pos]
        if slot < 0:
            slot = groups
            slots[pos] = slot
            groups += 1
            best[slot] = i
        elif costs[i] < costs[best[slot]]:
            best[slot] = i
        masses[slot] += np.exp(minimum - costs[i])
    winner = 0
    for slot in range(1, groups):
        if masses[slot] > masses[winner] or (
            masses[slot] == masses[winner] and costs[best[slot]] < costs[best[winner]]
        ):
            winner = slot

    a, b, c = choices[best[winner]]
    for j in (a, b, c):
        if j:
            hard[free[j]] = 1
    for r in range(rank):
        w = r >> 6
        bits = base[w] ^ window[a, w] ^ window[b, w] ^ window[c, w]
        hard[pivots[r]] = np.uint8((bits >> np.uint64(r & 63)) & np.uint64(1))
    return hard, True, masses[winner] / masses[:groups].sum()
