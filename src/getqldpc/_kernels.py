"""Shared Numba functions used by the full decoder and candidate review."""

from math import copysign

import numpy as np
from numba import njit

from .gf2 import rref_packed_ordered


@njit(cache=True, nogil=True)
def _check_syndrome_satisfied(
    num_det: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    hard_est: np.ndarray,
    syndrome: np.ndarray,
) -> bool:
    for d in range(num_det):
        parity = np.uint8(0)
        for idx in range(chk_ptr[d], chk_ptr[d + 1]):
            parity ^= hard_est[chk_edges[idx]]
        if parity != syndrome[d]:
            return False
    return True


@njit(cache=True, nogil=True)
def _count_unsatisfied_checks(
    num_det: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    hard_est: np.ndarray,
    syndrome: np.ndarray,
) -> int:
    unsat = 0
    for d in range(num_det):
        parity = np.uint8(0)
        for idx in range(chk_ptr[d], chk_ptr[d + 1]):
            parity ^= hard_est[chk_edges[idx]]
        if parity != syndrome[d]:
            unsat += 1
    return unsat


@njit(cache=True, nogil=True)
def _bp_serial_nms_leg(
    num_det: int,
    num_faults: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    chk_order: np.ndarray,
    var_alphas: np.ndarray,
    syndrome: np.ndarray,
    max_iter: int,
    damping: float,
    llr_clip: float,
    c2v_msgs: np.ndarray,
    v2c_scratch: np.ndarray,
    posterior: np.ndarray,
    hard_est: np.ndarray,
    feedback=None,
    incidence=None,
) -> tuple[bool, int]:
    """Run one leg of O(|E|) Horizontal Check-Layered Serial Normalized Min-Sum BP.

    Processes check layers sequentially in `chk_order`, updating `posterior[j]` in-place
    immediately after each check layer finishes while strictly preserving the exact
    extrinsic accumulator invariant `posterior[j] == anchor[j] + sum_{d in N(j)} c2v[d->j]`.
    """
    # Each leg starts undamped. A stalled window schedules one cycle-weighted
    # sweep. If the next window still fails to improve, yield to Relay or LSD.
    best_residual = num_det + 1
    magnitude_limit = llr_clip if llr_clip > 0.0 else 1e30
    stalled = False
    pulse = False
    # Check once per leg. Custom feedback can supply nonuniform plain gains.
    uniform = False
    if feedback is not None and num_faults and llr_clip > 0.0:
        plain, _, _, _ = feedback
        uniform = plain[0] > 0.0
        for j in range(1, num_faults):
            if plain[j] != plain[0]:
                uniform = False
                break
    for it in range(1, max_iter + 1):
        gains = var_alphas
        fixed_gain = uniform and not pulse
        if feedback is not None:
            plain, window, counts, rebound_only = feedback
            if pulse:
                counts[0] += 1
                pulse = False
            else:
                gains = plain
        for ord_d in range(num_det):
            d = chk_order[ord_d]
            start = chk_ptr[d]
            end = chk_ptr[d + 1]
            if start == end:
                continue

            negative = syndrome[d] != 0
            min1 = 1e30
            min2 = 1e30
            min1_pos = -1

            # Merge a sorted pair into the two running minima. This halves
            # the dependency chain on high-degree checks, retaining first ties.
            tail = start
            if llr_clip > 0.:
                for idx in range(start, end - 1, 2):
                    left = posterior[chk_edges[idx]] - c2v_msgs[idx]
                    right = posterior[chk_edges[idx + 1]] - c2v_msgs[idx + 1]
                    v2c_scratch[idx - start] = left
                    v2c_scratch[idx - start + 1] = right
                    negative ^= (left < 0.) ^ (right < 0.)
                    a, b = abs(left), abs(right)
                    small, large = min(a, b), max(a, b)
                    pos = idx + (b < a)
                    min1_pos = pos if small < min1 else min1_pos
                    min2 = min(min2, large, max(small, min1))
                    min1 = min(min1, small)
                    tail = idx + 2
            # Handle an odd tail and preserve scalar nonpositive clipping.
            for idx in range(tail, end):
                j = chk_edges[idx]
                val = posterior[j] - c2v_msgs[idx]
                # Positive clipping preserves the sign used in the second pass.
                if llr_clip <= 0.0:
                    val = llr_clip if val > llr_clip else max(val, -llr_clip)
                v2c_scratch[idx - start] = val

                negative ^= val < 0.0
                aval = abs(val)
                # The larger of the old minimum and this input competes
                # for second place. Retain the first index on equal minima.
                min1_pos = idx if aval < min1 else min1_pos
                min2 = min(min2, max(aval, min1))
                min1 = min(min1, aval)

            # Clipping commutes with the two order statistics. Any tie
            # created by clipping makes the outgoing magnitudes identical.
            min1 = min(min1, magnitude_limit)
            if end - start > 1:
                min2 = min(min2, magnitude_limit)
            elif magnitude_limit < 1e30:
                # Exclude a singleton even if its input exceeded the sentinel.
                min1_pos = start
            sign_prod = -1 if negative else 1

            # Pass 2: emit new c2v messages and immediately update posterior[j] in-place
            if fixed_gain:
                # Only two magnitudes can leave this row. Clip before damping,
                # as in the per-edge update used on cycle-weighted sweeps.
                scale = float(sign_prod) * (1.0 - damping)
                common = min(gains[0] * min1, llr_clip) * scale
                other = min(gains[0] * min2, llr_clip) * scale
                for idx in range(start, end):
                    j = chk_edges[idx]
                    old_c2v = c2v_msgs[idx]
                    msg = other if idx == min1_pos else common
                    # Adding zero makes both signs of zero nonnegative.
                    msg *= copysign(1., v2c_scratch[idx - start] + 0.)
                    new_c2v = msg + damping * old_c2v
                    c2v_msgs[idx] = new_c2v
                    posterior[j] += new_c2v - old_c2v
                continue
            for idx in range(start, end):
                j = chk_edges[idx]
                old_c2v = c2v_msgs[idx]
                val = v2c_scratch[idx - start]
                s_edge = sign_prod if val >= 0.0 else -sign_prod
                mag = min2 if idx == min1_pos else min1

                raw_c2v = gains[j] * mag * float(s_edge)
                if raw_c2v > llr_clip:
                    raw_c2v = llr_clip
                elif raw_c2v < -llr_clip:
                    raw_c2v = -llr_clip
                new_c2v = (1.0 - damping) * raw_c2v + damping * old_c2v
                c2v_msgs[idx] = new_c2v
                posterior[j] += new_c2v - old_c2v

        # Do NOT clamp `posterior` in-place here: `posterior` is a running incremental sum
        # over `c2v_msgs`; mutating it in-place breaks `posterior[j] - c2v_msgs[idx]` in it+1.
        # The batch decoder already has column incidence. In sparse shots,
        # accumulate the residual while visiting only active fault columns.
        if incidence is not None:
            ptr, checks = incidence
            residual_bits = syndrome.copy()
            for j in range(num_faults):
                hard_est[j] = posterior[j] < 0.0
                if hard_est[j]:
                    for edge in range(ptr[j], ptr[j + 1]):
                        residual_bits[checks[edge]] ^= 1
            residual = int(residual_bits.sum())
        else:
            for j in range(num_faults):
                hard_est[j] = np.uint8(1) if posterior[j] < 0.0 else np.uint8(0)

        if feedback is not None and it < max_iter and it % window == 0:
            if incidence is None:
                residual = _count_unsatisfied_checks(num_det, chk_ptr, chk_edges, hard_est, syndrome)
            if residual == 0:
                return True, it
            if residual < best_residual:
                best_residual = residual
                stalled = False
            elif stalled:
                counts[1] += 1
                return False, it
            else:
                stalled = True
                # A flat residual can represent a nearly solved cluster. In
                # rebound mode only a strict increase triggers a gain change.
                pulse = not rebound_only or residual > best_residual
        elif incidence is not None:
            if not residual:
                return True, it
        elif _check_syndrome_satisfied(num_det, chk_ptr, chk_edges, hard_est, syndrome):
            return True, it

    return False, max_iter


@njit(cache=True, nogil=True)
def _osd_cs_solve_packed(
    packed_h: np.ndarray,
    m_loc: int,
    n_loc: int,
    target_syn: np.ndarray,
    soft_posterior: np.ndarray,
    prior_costs: np.ndarray,
    osd_order: int,
) -> tuple[np.ndarray, bool]:
    """Solve H_sub @ e = target_syn (mod 2) on pre-packed uint64 matrix via OSD-CS."""
    if n_loc == 0:
        for r in range(m_loc):
            if target_syn[r] != 0:
                return np.zeros(0, dtype=np.uint8), False
        return np.zeros(0, dtype=np.uint8), True

    # Sort columns ascending by BP soft LLR (most likely to have erred become pivots first)
    col_order = np.argsort(soft_posterior).astype(np.int64)
    packed_s = np.empty((m_loc, 1), dtype=np.uint64)
    for r in range(m_loc):
        packed_s[r, 0] = np.uint64(target_syn[r] & 1)

    rref_p, rhs_p, pivots, rank = rref_packed_ordered(
        packed_h, n_loc, col_order, packed_s
    )

    for r in range(rank, m_loc):
        if (rhs_p[r, 0] & np.uint64(1)) != np.uint64(0):
            return np.zeros(n_loc, dtype=np.uint8), False

    # Identify non-pivot (free) columns in reliability-sorted order
    is_piv = np.zeros(n_loc, dtype=np.bool_)
    piv_costs = np.empty(rank, dtype=np.float64)
    nonneg_costs = True
    for r in range(rank):
        p_col = pivots[r]
        is_piv[p_col] = True
        pc = prior_costs[p_col]
        piv_costs[r] = pc
        if pc < 0.0:
            nonneg_costs = False

    n_free = n_loc - rank
    free_cols = np.empty(n_free, dtype=np.int64)
    f_idx = 0
    for idx in range(n_loc):
        c = col_order[idx]
        if not is_piv[c]:
            free_cols[f_idx] = c
            f_idx += 1

    # OSD-0 baseline solution (e_free = 0, e_piv[r] = s_red[r])
    e0_piv = np.empty(rank, dtype=np.uint8)
    best_e = np.zeros(n_loc, dtype=np.uint8)
    best_cost = 0.0
    for r in range(rank):
        bit0 = np.uint8(rhs_p[r, 0] & np.uint64(1))
        e0_piv[r] = bit0
        if bit0:
            best_e[pivots[r]] = 1
            best_cost += piv_costs[r]

    if osd_order <= 0 or n_free == 0:
        return best_e, True

    # Unpack only the columns inside the OSD sweep window
    lam1 = min(n_free, max(osd_order * 3, 24))
    lam2 = min(n_free, osd_order)
    window = np.empty((lam1, rank), dtype=np.uint8)
    for a in range(lam1):
        col = free_cols[a]
        word = col >> 6
        shift = np.uint64(col & 63)
        for r in range(rank):
            window[a, r] = np.uint8((rref_p[r, word] >> shift) & np.uint64(1))

    # Weight-1 sweep over top lam1 least-reliable non-pivot columns
    for a in range(lam1):
        fa = free_cols[a]
        cost = prior_costs[fa]
        if nonneg_costs and cost >= best_cost:
            continue
        for r in range(rank):
            if e0_piv[r] ^ window[a, r]:
                cost += piv_costs[r]
                if nonneg_costs and cost >= best_cost:
                    break
        if cost < best_cost:
            best_cost = cost
            best_e[:] = 0
            best_e[fa] = 1
            for r in range(rank):
                if e0_piv[r] ^ window[a, r]:
                    best_e[pivots[r]] = 1

    # Weight-2 Combination Sweep over top lam2 least-reliable non-pivot columns
    for a in range(lam2):
        fa = free_cols[a]
        ca = prior_costs[fa]
        if nonneg_costs and ca >= best_cost:
            continue
        for b in range(a + 1, lam2):
            fb = free_cols[b]
            cost = ca + prior_costs[fb]
            if nonneg_costs and cost >= best_cost:
                continue
            for r in range(rank):
                if e0_piv[r] ^ window[a, r] ^ window[b, r]:
                    cost += piv_costs[r]
                    if nonneg_costs and cost >= best_cost:
                        break
            if cost < best_cost:
                best_cost = cost
                best_e[:] = 0
                best_e[fa] = 1
                best_e[fb] = 1
                for r in range(rank):
                    if e0_piv[r] ^ window[a, r] ^ window[b, r]:
                        best_e[pivots[r]] = 1

    return best_e, True
