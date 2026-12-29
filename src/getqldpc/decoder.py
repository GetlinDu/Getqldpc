"""Low-Complexity Degeneracy-Breaking Decoders for Circuit-Level QLDPC DEMs.

Implements:
  1. Cycle-Aware Serial / Parallel Normalized Min-Sum Belief Propagation (Numba JIT).
  2. Disordered Memory Relay-BP (`RelayMemoryBP`) with sign-oscillation inversion
     (pure O(|E|) message passing without matrix inversion).
  3. Localized Cluster OSD-CS Post-Processor (`LocalizedClusterDecoder` / `RelayLSDDecoder`),
     decomposing residual BP ambiguities into disjoint local clusters solved via bit-packed
     uint64 OSD-CS, tracking tail cluster complexity (mean, p95, p99, max cluster size).
  4. Full Global `BP + OSD-CS` Baseline (`GlobalBPOSDDecoder`) for exact accuracy/speedup
     benchmarking.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat
from math import copysign
from typing import Literal
import weakref
import numpy as np
from numba import njit

from .bp_review import BPReview, needs_review
from .posterior import PosteriorReview
from .dem_analysis import DEMHypergraph
from .gf2 import pack_bits_uint64, rref_packed_ordered, unpack_bits_uint64


@dataclass
class DecoderConfig:
    """Hyperparameters for BP, Cycle-Aware Relay-BP, and Localized/Global OSD."""

    bp_max_iter: int = 30
    bp_schedule: Literal["serial", "parallel"] = "serial"
    nms_alpha: float = 0.80
    bp_damping: float = 0.20
    # Co-designed cycle-aware per-edge scaling: alpha_j = nms_alpha / (1 + cycle4_damping * log1p(c4_j))
    cycle4_damping: float = 0.08
    llr_clip: float = 35.0
    # Relay-BP disordered memory parameters
    relay_legs: int = 4
    relay_iter_per_leg: int = 12
    relay_gamma_min: float = -0.18
    relay_gamma_max: float = 0.65
    # Post-processing mode: "none" (pure BP/Relay-BP), "localized_cluster" (LSD/AC), "global_osd"
    post_mode: Literal["none", "localized_cluster", "global_osd"] = "localized_cluster"
    osd_order: int = 10  # CS sweep window lambda (weight-1 on all free + weight-2 on top osd_order)
    cluster_growth_step: int = 4  # frontier variables absorbed per expansion step
    max_cluster_vars: int = 256  # safety fallback threshold
    # Zero disables feedback. A positive window measures progress in serial BP sweeps.
    cycle4_window: int = 0
    bp_risk_threshold: int = 0  # zero disables screening of converged BP outputs
    adaptive_lsd: bool = False
    cycle4_rebound_only: bool = False  # a plateau counts as a stall but does not trigger damping
    review_candidates: bool = False  # compare same-syndrome logical classes before returning
    shortlist_size: int = 0  # zero retains the original LSD path
    fast_review_ratio: float = 1.0  # require a stronger winner only for initial BP before sweep 10
    fast_posterior_threshold: float = 0.0  # zero disables the fast BP list posterior
    posterior_osd: bool = False  # marginalize over the bounded OSD shortlist
    calibrate_posterior: bool = False
    expansion_threshold: float = 0.0  # zero disables candidate expansion
    transfer_strategy: Literal["off", "bp", "balanced", "prior"] = "off"
    memory_distance: int = 0  # nominal BB distance, zero disables the memory preset
    refine_recovery: bool = False


@dataclass
class DecodingTelemetry:
    """Fine-grained runtime and tail-complexity telemetry across a batch of shots."""

    num_shots: int = 0
    bp_leg0_converged: int = 0
    relay_converged: int = 0
    post_invocations: int = 0
    total_bp_iterations: int = 0
    cluster_sizes: list[int] = field(default_factory=list)
    num_clusters_total: int = 0
    # One value per shot, including zero for shots that needed no elimination.
    shot_max_cluster_sizes: list[int] = field(default_factory=list)
    # Empty unless decode_batch(trace=True) requested per-shot diagnostics.
    shot_stages: list[int] = field(default_factory=list)
    shot_iterations: list[int] = field(default_factory=list)
    shot_damped_sweeps: list[int] = field(default_factory=list)
    shot_bp_risk: list[bool] = field(default_factory=list)
    damped_sweeps: int = 0
    shortened_legs: int = 0
    bp_risk_count: int = 0
    local_eliminations: int = 0
    local_elimination_columns: int = 0
    local_solves_skipped: int = 0
    global_fallbacks: int = 0
    review_ambiguous: int = 0
    review_changed: int = 0
    shortlist_solved: int = 0
    candidate_expansions: int = 0
    budget_slots: int = 0  # nominal OSD assignments on the common expanded list
    shot_budget_slots: list[int] = field(default_factory=list)
    memory_retries: int = 0
    shot_memory_retries: list[int] = field(default_factory=list)
    refinement_sweeps: int = 0
    shot_refinement_sweeps: list[int] = field(default_factory=list)
    shot_expanded: list[bool] = field(default_factory=list)
    shot_probe_raw_risk: list[float] = field(default_factory=list)
    shot_probe_risk: list[float] = field(default_factory=list)
    shot_probe_label: list[int] = field(default_factory=list)
    shot_review_ambiguous: list[bool] = field(default_factory=list)
    shot_review_changed: list[bool] = field(default_factory=list)
    review_withheld: int = 0
    shot_fast_review_ratio: list[float] = field(default_factory=list)
    shot_fast_alternative: list[float] = field(default_factory=list)
    shot_fast_error_probability: list[float] = field(default_factory=list)

    @property
    def pure_bp_convergence_rate(self) -> float:
        if self.num_shots == 0:
            return 0.0
        return float(self.bp_leg0_converged + self.relay_converged) / float(self.num_shots)

    @property
    def mean_iterations(self) -> float:
        if self.num_shots == 0:
            return 0.0
        return float(self.total_bp_iterations) / float(self.num_shots)

    def cluster_percentiles(self) -> dict[str, float]:
        if not self.cluster_sizes:
            return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        arr = np.asarray(self.cluster_sizes, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }

    def shot_cluster_percentiles(self) -> dict[str, float]:
        if not self.shot_max_cluster_sizes:
            return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        arr = np.asarray(self.shot_max_cluster_sizes, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }


# ---------------------------------------------------------------------------
# Numba-Accelerated Message-Passing Kernels (Parallel & Serial Layered NMS-BP)
# ---------------------------------------------------------------------------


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
def _bp_parallel_nms_leg(
    num_det: int,
    num_faults: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    chk_msg_idx: np.ndarray,
    var_ptr: np.ndarray,
    var_msg_idx: np.ndarray,
    anchor_llrs: np.ndarray,
    var_alphas: np.ndarray,
    syndrome: np.ndarray,
    max_iter: int,
    damping: float,
    llr_clip: float,
    c2v_msgs: np.ndarray,
    v2c_msgs: np.ndarray,
    posterior: np.ndarray,
    hard_est: np.ndarray,
) -> tuple[bool, int]:
    """Run one leg of Parallel Flooding Cycle-Aware Normalized Min-Sum BP."""
    for it in range(1, max_iter + 1):
        # 1. Check-to-Variable Min-Sum update
        for d in range(num_det):
            start = chk_ptr[d]
            end = chk_ptr[d + 1]
            if start == end:
                continue

            sign_prod = 1 if syndrome[d] == 0 else -1
            min1 = 1e30
            min2 = 1e30
            min1_pos = -1

            for idx in range(start, end):
                m_id = chk_msg_idx[idx]
                val = v2c_msgs[m_id]
                if val < 0.0:
                    sign_prod = -sign_prod
                    aval = -val
                else:
                    aval = val
                if aval < min1:
                    min2 = min1
                    min1 = aval
                    min1_pos = idx
                elif aval < min2:
                    min2 = aval

            for idx in range(start, end):
                m_id = chk_msg_idx[idx]
                j = chk_edges[idx]
                val = v2c_msgs[m_id]
                s_edge = sign_prod if val >= 0.0 else -sign_prod
                mag = min2 if idx == min1_pos else min1
                raw_c2v = var_alphas[j] * mag * float(s_edge)
                if raw_c2v > llr_clip:
                    raw_c2v = llr_clip
                elif raw_c2v < -llr_clip:
                    raw_c2v = -llr_clip
                c2v_msgs[m_id] = (1.0 - damping) * raw_c2v + damping * c2v_msgs[m_id]

        # 2. Variable-to-Check & Posterior update
        for j in range(num_faults):
            start = var_ptr[j]
            end = var_ptr[j + 1]
            tot = anchor_llrs[j]
            for idx in range(start, end):
                tot += c2v_msgs[var_msg_idx[idx]]
            if tot > llr_clip * 2.0:
                tot = llr_clip * 2.0
            elif tot < -llr_clip * 2.0:
                tot = -llr_clip * 2.0
            posterior[j] = tot
            hard_est[j] = np.uint8(1) if tot < 0.0 else np.uint8(0)

            for idx in range(start, end):
                m_id = var_msg_idx[idx]
                out_m = tot - c2v_msgs[m_id]
                if out_m > llr_clip:
                    out_m = llr_clip
                elif out_m < -llr_clip:
                    out_m = -llr_clip
                v2c_msgs[m_id] = out_m

        if _check_syndrome_satisfied(num_det, chk_ptr, chk_edges, hard_est, syndrome):
            return True, it

    return False, max_iter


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
def _run_relay_bp_shot_inplace(
    num_det: int,
    num_faults: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    chk_msg_idx: np.ndarray,
    var_ptr: np.ndarray,
    var_msg_idx: np.ndarray,
    chk_order: np.ndarray,
    prior_llrs: np.ndarray,
    var_alphas: np.ndarray,
    syndrome: np.ndarray,
    use_serial: bool,
    bp_max_iter: int,
    damping: float,
    llr_clip: float,
    relay_legs: int,
    relay_iter_per_leg: int,
    relay_gammas: np.ndarray,
    c2v_msgs: np.ndarray,
    v2c_msgs: np.ndarray,
    posterior: np.ndarray,
    hard_est: np.ndarray,
    anchor: np.ndarray,
    prev_hard: np.ndarray,
    best_posterior: np.ndarray,
    feedback=None,
    incidence=None,
) -> tuple[bool, int, int]:
    """Execute Leg-0 Cycle-Aware BP + Disordered Memory Relay-BP reusing preallocated buffers."""
    any_syn = False
    for d in range(num_det):
        if syndrome[d] != 0:
            any_syn = True
            break
    if not any_syn:
        posterior[:] = prior_llrs
        hard_est[:] = 0
        return True, 0, 0

    nnz = chk_edges.shape[0]
    posterior[:] = prior_llrs
    hard_est[:] = 0
    c2v_msgs[:] = 0.0

    if use_serial:
        conv, iters = _bp_serial_nms_leg(
            num_det,
            num_faults,
            chk_ptr,
            chk_edges,
            chk_order,
            var_alphas,
            syndrome,
            bp_max_iter,
            damping,
            llr_clip,
            c2v_msgs,
            v2c_msgs,
            posterior,
            hard_est,
            feedback,
            incidence,
        )
    else:
        for j in range(num_faults):
            p_llr = prior_llrs[j]
            for idx in range(var_ptr[j], var_ptr[j + 1]):
                v2c_msgs[var_msg_idx[idx]] = p_llr
        conv, iters = _bp_parallel_nms_leg(
            num_det,
            num_faults,
            chk_ptr,
            chk_edges,
            chk_msg_idx,
            var_ptr,
            var_msg_idx,
            prior_llrs,
            var_alphas,
            syndrome,
            bp_max_iter,
            damping,
            llr_clip,
            c2v_msgs,
            v2c_msgs,
            posterior,
            hard_est,
        )

    total_iters = iters
    if conv:
        return True, 0, total_iters

    if relay_legs <= 0:
        return False, 2, total_iters

    # Seed best-effort tracker with Leg-0 solution so relay perturbations cannot degrade it
    best_unsat = _count_unsatisfied_checks(num_det, chk_ptr, chk_edges, hard_est, syndrome)
    best_posterior[:] = posterior
    prev_hard[:] = hard_est
    post_bound = llr_clip * 2.5

    for leg in range(relay_legs):
        for j in range(num_faults):
            g = relay_gammas[leg, j]
            p_ref = posterior[j]
            if p_ref > post_bound:
                p_ref = post_bound
            elif p_ref < -post_bound:
                p_ref = -post_bound
            a_val = (1.0 - g) * prior_llrs[j] + g * p_ref
            if a_val > llr_clip:
                a_val = llr_clip
            elif a_val < -llr_clip:
                a_val = -llr_clip
            anchor[j] = a_val

        # Reset c2v slightly damped so relay leg explores fresh basin around new anchor
        for m_i in range(nnz):
            c2v_msgs[m_i] *= 0.25
        if use_serial:
            posterior[:] = anchor
            for idx in range(nnz):
                posterior[chk_edges[idx]] += c2v_msgs[idx]
        else:
            for j in range(num_faults):
                a_llr = anchor[j]
                for idx in range(var_ptr[j], var_ptr[j + 1]):
                    v2c_msgs[var_msg_idx[idx]] = a_llr

        if use_serial:
            conv_r, it_r = _bp_serial_nms_leg(
                num_det,
                num_faults,
                chk_ptr,
                chk_edges,
                chk_order,
                var_alphas,
                syndrome,
                relay_iter_per_leg,
                damping,
                llr_clip,
                c2v_msgs,
                v2c_msgs,
                posterior,
                hard_est,
                feedback,
                incidence,
            )
        else:
            conv_r, it_r = _bp_parallel_nms_leg(
                num_det,
                num_faults,
                chk_ptr,
                chk_edges,
                chk_msg_idx,
                var_ptr,
                var_msg_idx,
                anchor,
                var_alphas,
                syndrome,
                relay_iter_per_leg,
                damping,
                llr_clip,
                c2v_msgs,
                v2c_msgs,
                posterior,
                hard_est,
            )
        total_iters += it_r
        if conv_r:
            return True, 1, total_iters

        unsat = _count_unsatisfied_checks(num_det, chk_ptr, chk_edges, hard_est, syndrome)
        if unsat < best_unsat:
            best_unsat = unsat
            best_posterior[:] = posterior
            prev_hard[:] = hard_est

    hard_est[:] = prev_hard
    posterior[:] = best_posterior
    return False, 2, total_iters


@njit(cache=True, nogil=True)
def _run_relay_bp_single_shot(
    num_det: int,
    num_faults: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    chk_msg_idx: np.ndarray,
    var_ptr: np.ndarray,
    var_msg_idx: np.ndarray,
    chk_order: np.ndarray,
    max_check_degree: int,
    prior_llrs: np.ndarray,
    var_alphas: np.ndarray,
    syndrome: np.ndarray,
    use_serial: bool,
    bp_max_iter: int,
    damping: float,
    llr_clip: float,
    relay_legs: int,
    relay_iter_per_leg: int,
    relay_gammas: np.ndarray,
    feedback=None,
) -> tuple[np.ndarray, np.ndarray, bool, int, int]:
    """Single-shot convenience wrapper around `_run_relay_bp_shot_inplace`."""
    nnz = chk_edges.shape[0]
    c2v_msgs = np.empty(nnz, dtype=np.float64)
    v2c_len = max(max_check_degree, 1) if use_serial else nnz
    v2c_msgs = np.empty(v2c_len, dtype=np.float64)
    posterior = np.empty(num_faults, dtype=np.float64)
    hard_est = np.empty(num_faults, dtype=np.uint8)
    anchor = np.empty(num_faults, dtype=np.float64)
    prev_hard = np.empty(num_faults, dtype=np.uint8)
    best_posterior = np.empty(num_faults, dtype=np.float64)

    conv, stage, total_iters = _run_relay_bp_shot_inplace(
        num_det,
        num_faults,
        chk_ptr,
        chk_edges,
        chk_msg_idx,
        var_ptr,
        var_msg_idx,
        chk_order,
        prior_llrs,
        var_alphas,
        syndrome,
        use_serial,
        bp_max_iter,
        damping,
        llr_clip,
        relay_legs,
        relay_iter_per_leg,
        relay_gammas,
        c2v_msgs,
        v2c_msgs,
        posterior,
        hard_est,
        anchor,
        prev_hard,
        best_posterior,
        feedback,
    )
    return hard_est, posterior, conv, stage, total_iters


@njit(cache=True, nogil=True)
def _predict_observables(obs_matrix: np.ndarray, hard: np.ndarray, out: np.ndarray) -> None:
    """Accumulate only active fault columns into a zero-initialized output."""
    for j in range(hard.size):
        if hard[j]:
            for i in range(out.size):
                out[i] ^= obs_matrix[i, j]


@njit(cache=True, nogil=True)
def _bp_risk(hard, prior_llrs, stage, iters, threshold, expected_cost):
    """Flag an unusually costly, late BP solution without access to logical labels."""
    if stage == 2 or (stage == 0 and iters < threshold):
        return False
    cost = 0.0
    for j in range(hard.size):
        if hard[j]:
            cost += prior_llrs[j]
    return cost >= expected_cost


@njit(cache=True, nogil=True)
def _run_relay_bp_batch_numba(
    syndromes: np.ndarray,
    num_det: int,
    num_faults: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    chk_msg_idx: np.ndarray,
    var_ptr: np.ndarray,
    var_msg_idx: np.ndarray,
    chk_order: np.ndarray,
    max_check_degree: int,
    prior_llrs: np.ndarray,
    var_alphas: np.ndarray,
    obs_matrix: np.ndarray,
    use_serial: bool,
    bp_max_iter: int,
    damping: float,
    llr_clip: float,
    relay_legs: int,
    relay_iter_per_leg: int,
    relay_gammas: np.ndarray,
    review_groups: np.ndarray,
    feedback=None,
    screening=None,
    posterior_review=False,
    incidence=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]]]:
    """Keep posteriors for failed BP and hard decisions only for shortlisted reviews."""
    n_shots = syndromes.shape[0]
    n_obs = obs_matrix.shape[0]
    obs_preds = np.zeros((n_shots, n_obs), dtype=np.uint8)
    stages = np.zeros(n_shots, dtype=np.int32)
    iters_arr = np.zeros(n_shots, dtype=np.int32)

    nnz = chk_edges.shape[0]
    c2v_msgs = np.empty(nnz, dtype=np.float64)
    v2c_len = max(max_check_degree, 1) if use_serial else nnz
    v2c_msgs = np.empty(v2c_len, dtype=np.float64)
    posterior = np.empty(num_faults, dtype=np.float64)
    hard_est = np.empty(num_faults, dtype=np.uint8)
    anchor = np.empty(num_faults, dtype=np.float64)
    prev_hard = np.empty(num_faults, dtype=np.uint8)
    best_posterior = np.empty(num_faults, dtype=np.float64)

    pending = []
    reviews = []
    for s in range(n_shots):
        if not syndromes[s].any():
            continue
        shot_feedback = None
        if feedback is not None:
            shot_feedback = (feedback[0], feedback[1], feedback[2][s], feedback[3])
        conv, stg, it_used = _run_relay_bp_shot_inplace(
            num_det,
            num_faults,
            chk_ptr,
            chk_edges,
            chk_msg_idx,
            var_ptr,
            var_msg_idx,
            chk_order,
            prior_llrs,
            var_alphas,
            syndromes[s],
            use_serial,
            bp_max_iter,
            damping,
            llr_clip,
            relay_legs,
            relay_iter_per_leg,
            relay_gammas,
            c2v_msgs,
            v2c_msgs,
            posterior,
            hard_est,
            anchor,
            prev_hard,
            best_posterior,
            shot_feedback,
            incidence,
        )
        stages[s] = stg
        iters_arr[s] = it_used
        if conv:
            minimum = 2 if posterior_review and stg == 0 and it_used < 10 else 3
            if review_groups.size and needs_review(hard_est, review_groups, minimum):
                reviews.append((s, hard_est.copy()))
            else:
                _predict_observables(obs_matrix, hard_est, obs_preds[s])
            if screening is not None:
                threshold, expected_cost, flags = screening
                flags[s] = _bp_risk(hard_est, prior_llrs, stg, it_used, threshold, expected_cost)
        else:
            pending.append((s, posterior.copy()))

    return obs_preds, stages, iters_arr, pending, reviews


# ---------------------------------------------------------------------------
# Bit-Packed OSD-CS Solver (Shared by Localized Sub-Clusters and Global OSD)
# ---------------------------------------------------------------------------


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


@njit(cache=True, nogil=True)
def _osd_cs_solve_submatrix(
    h_sub: np.ndarray,
    target_syn: np.ndarray,
    soft_posterior: np.ndarray,
    prior_costs: np.ndarray,
    osd_order: int,
) -> tuple[np.ndarray, bool]:
    """Solve H_sub @ e = target_syn (mod 2) via Bit-Packed Ordered Statistics Decoding (OSD-CS)."""
    m_loc, n_loc = h_sub.shape
    if n_loc == 0:
        for r in range(m_loc):
            if target_syn[r] != 0:
                return np.zeros(0, dtype=np.uint8), False
        return np.zeros(0, dtype=np.uint8), True
    packed_h = pack_bits_uint64(h_sub)
    return _osd_cs_solve_packed(
        packed_h, m_loc, n_loc, target_syn, soft_posterior, prior_costs, osd_order
    )


# ---------------------------------------------------------------------------
# GIL-Free Native Localized Cluster Growth & OSD-CS Post-Processor (LSD / AC)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _residual_syndrome(
    syndrome: np.ndarray, hard: np.ndarray, var_ptr: np.ndarray, var_chks: np.ndarray
) -> np.ndarray:
    """XOR only the checks incident to active faults into a copy of the syndrome."""
    residual = syndrome.copy()
    for v in range(hard.size):
        if hard[v]:
            for i in range(var_ptr[v], var_ptr[v + 1]):
                residual[var_chks[i]] ^= 1
    return residual


@njit(cache=True, nogil=True)
def _cluster_frontier(
    detectors: np.ndarray,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    owners: np.ndarray,
    cid: int,
    seen: np.ndarray,
    buffer: np.ndarray,
) -> np.ndarray:
    """Collect distinct boundary variables in first-visit order using per-shot scratch."""
    size = 0
    for d in detectors:
        for i in range(chk_ptr[d], chk_ptr[d + 1]):
            v = chk_edges[i]
            if owners[v] != cid and not seen[v]:
                seen[v] = True
                buffer[size] = v
                size += 1
    for i in range(size):
        seen[buffer[i]] = False
    return buffer[:size]


def _select_frontier(frontier: np.ndarray, posterior: np.ndarray, count: int) -> list[int]:
    """Select the lowest LLRs, preserving ascending variable-index order for ties."""
    scores = posterior[frontier]
    if count < frontier.size:
        idx = np.argpartition(scores, count)[: count + 1]
        idx = idx[np.argsort(scores[idx])]
    else:
        idx = np.argsort(scores)
    ranked = scores[idx]
    if np.any(ranked[1:] == ranked[:-1]):
        return sorted(set(frontier.tolist()), key=posterior.__getitem__)[:count]
    return frontier[idx[:count]].tolist()


@njit(cache=True, nogil=True)
def _select_frontier_numba(
    frontier: np.ndarray, posterior: np.ndarray, count: int, out_buf: np.ndarray
) -> np.ndarray:
    """Deterministic tie-preserving frontier selection in native Numba (ascending var index on ties)."""
    n_f = frontier.shape[0]
    if n_f <= count:
        for i in range(n_f):
            out_buf[i] = frontier[i]
        return out_buf[:n_f]

    # Determine the exact cutoff score at rank `count - 1`
    scores = np.empty(n_f, dtype=np.float64)
    for i in range(n_f):
        scores[i] = posterior[frontier[i]]
    ord_idx = np.argsort(scores)
    cutoff = scores[ord_idx[count - 1]]

    # Check if tie crosses or touches cutoff; if no tie around cutoff, ord_idx[:count] is exact
    has_tie = (scores[ord_idx[count]] == cutoff)
    if not has_tie and count >= 2:
        has_tie = (scores[ord_idx[count - 2]] == cutoff)

    if not has_tie:
        for i in range(count):
            out_buf[i] = frontier[ord_idx[i]]
        return out_buf[:count]

    # Exact deterministic tie break: take all strictly `< cutoff`, then `== cutoff` in ascending var id
    sorted_vars = np.sort(frontier)
    w_pos = 0
    for i in range(n_f):
        v = sorted_vars[i]
        if posterior[v] < cutoff:
            out_buf[w_pos] = v
            w_pos += 1
    for i in range(n_f):
        if w_pos >= count:
            break
        v = sorted_vars[i]
        if posterior[v] == cutoff:
            out_buf[w_pos] = v
            w_pos += 1
    return out_buf[:count]


@njit(cache=True, nogil=True)
def _peel_local_word(
    packed: np.ndarray, target: np.ndarray, n_cols: int
) -> tuple[int, np.uint64]:
    """Peel forced bits in a one-word cluster. Return -1 (conflict), 0 (stalled), or 1 (unique)."""
    known = np.uint64(0)
    ones = np.uint64(0)
    fixed = 0
    while True:
        before = fixed
        for r in range(target.size):
            row = packed[r, 0]
            missing = row & ~known
            if missing and (missing & (missing - np.uint64(1))):
                continue  # This check still has multiple unknowns.
            rhs = int(target[r])
            active = row & ones
            while active:
                rhs ^= 1
                active &= active - np.uint64(1)
            if not missing:
                if rhs:
                    return -1, ones
            else:
                known |= missing
                fixed += 1
                if rhs:
                    ones |= missing
        # Even the last assignment must be checked against earlier rows.
        if fixed == before:
            return (1 if fixed == n_cols else 0), ones


@njit(cache=True, nogil=True)
def _solve_localized_clusters_numba(
    syndrome: np.ndarray,
    bp_hard: np.ndarray,
    posterior: np.ndarray,
    num_det: int,
    num_vars: int,
    chk_ptr: np.ndarray,
    chk_edges: np.ndarray,
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    packed_h_dem: np.ndarray,
    prior_llrs: np.ndarray,
    osd_order: int,
    cluster_growth_step: int,
    max_cluster_vars: int,
    adaptive: bool = False,
    budget_stats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Local LSD. Accumulate local OSD calls, columns, calls avoided and global fallbacks."""
    if budget_stats is not None and budget_stats.size != 4:
        raise ValueError("Expected four LSD budget counters")
    fault_est = bp_hard.copy()
    s_res = _residual_syndrome(syndrome, fault_est, var_ptr, var_chks)

    unsat_dets = np.empty(num_det, dtype=np.int32)
    k_init = 0
    for d in range(num_det):
        if s_res[d] != 0:
            unsat_dets[k_init] = d
            k_init += 1
    if k_init == 0:
        return fault_est, np.empty(0, dtype=np.int64)

    # Intrusive singly-linked lists for O(1) cluster union over disjoint detector/variable sets
    det_owner = np.full(num_det, -1, dtype=np.int32)
    var_in_cluster = np.full(num_vars, -1, dtype=np.int32)
    det_next = np.full(num_det, -1, dtype=np.int32)
    var_next = np.full(num_vars, -1, dtype=np.int32)

    det_head = np.full(k_init, -1, dtype=np.int32)
    det_tail = np.full(k_init, -1, dtype=np.int32)
    var_head = np.full(k_init, -1, dtype=np.int32)
    var_tail = np.full(k_init, -1, dtype=np.int32)
    det_count = np.zeros(k_init, dtype=np.int32)
    var_count = np.zeros(k_init, dtype=np.int32)

    cluster_active = np.ones(k_init, dtype=np.bool_)
    clusters_solved = np.zeros(k_init, dtype=np.bool_)
    cluster_has_sol = np.zeros(k_init, dtype=np.bool_)
    cand_sol = np.zeros(num_vars, dtype=np.uint8)

    for cid in range(k_init):
        d = unsat_dets[cid]
        det_owner[d] = cid
        det_head[cid] = d
        det_tail[cid] = d
        det_count[cid] = 1

    frontier_seen = np.zeros(num_vars, dtype=np.bool_)
    frontier_buffer = np.empty(num_vars, dtype=np.int64)
    take_buffer = np.empty(num_vars, dtype=np.int64)
    det_local_row = np.full(num_det, -1, dtype=np.int32)

    step_k = cluster_growth_step if cluster_growth_step > 1 else 1
    safety_guard = 0

    while True:
        safety_guard += 1
        cid = -1
        for c_i in range(k_init):
            if cluster_active[c_i] and not clusters_solved[c_i]:
                cid = c_i
                break
        if cid == -1:
            break

        if var_count[cid] > max_cluster_vars or safety_guard > num_vars + 32:
            if budget_stats is not None:
                budget_stats[3] += 1
            global_sol, ok = _osd_cs_solve_packed(
                packed_h_dem,
                num_det,
                num_vars,
                syndrome,
                posterior,
                prior_llrs,
                osd_order,
            )
            fallback_sizes = np.empty(1, dtype=np.int64)
            fallback_sizes[0] = num_vars
            if ok:
                return global_sol, fallback_sizes
            return fault_est, fallback_sizes

        # Collect current detectors of `cid`
        n_d_cur = det_count[cid]
        cur_dets = np.empty(n_d_cur, dtype=np.int64)
        ptr_d = det_head[cid]
        idx_d = 0
        while ptr_d != -1:
            cur_dets[idx_d] = ptr_d
            idx_d += 1
            ptr_d = det_next[ptr_d]

        frontier = _cluster_frontier(
            cur_dets,
            chk_ptr,
            chk_edges,
            var_in_cluster,
            cid,
            frontier_seen,
            frontier_buffer,
        )
        if frontier.shape[0] == 0:
            clusters_solved[cid] = True
            continue

        take_k = step_k if step_k >= n_d_cur else n_d_cur
        take = _select_frontier_numba(frontier, posterior, take_k, take_buffer)

        # Absorb selected variables and merge touching clusters via intrusive linked lists
        for t_i in range(take.shape[0]):
            v_add = int(take[t_i])
            existing_c = var_in_cluster[v_add]
            if existing_c != -1:
                if existing_c != cid and cluster_active[existing_c]:
                    # Merge `existing_c` into `cid`
                    pv = var_head[existing_c]
                    while pv != -1:
                        var_in_cluster[pv] = cid
                        pv = var_next[pv]
                    if var_head[existing_c] != -1:
                        if var_head[cid] == -1:
                            var_head[cid] = var_head[existing_c]
                            var_tail[cid] = var_tail[existing_c]
                        else:
                            var_next[var_tail[cid]] = var_head[existing_c]
                            var_tail[cid] = var_tail[existing_c]
                        var_count[cid] += var_count[existing_c]

                    pd = det_head[existing_c]
                    while pd != -1:
                        det_owner[pd] = cid
                        pd = det_next[pd]
                    if det_head[existing_c] != -1:
                        det_next[det_tail[cid]] = det_head[existing_c]
                        det_tail[cid] = det_tail[existing_c]
                        det_count[cid] += det_count[existing_c]

                    clusters_solved[cid] = False
                    cluster_has_sol[cid] = False
                    cluster_active[existing_c] = False
                    cluster_has_sol[existing_c] = False
            else:
                var_in_cluster[v_add] = cid
                var_next[v_add] = -1
                if var_head[cid] == -1:
                    var_head[cid] = v_add
                    var_tail[cid] = v_add
                else:
                    var_next[var_tail[cid]] = v_add
                    var_tail[cid] = v_add
                var_count[cid] += 1

                for e_i in range(var_ptr[v_add], var_ptr[v_add + 1]):
                    d_inc = int(var_chks[e_i])
                    owner = det_owner[d_inc]
                    if owner == -1:
                        det_owner[d_inc] = cid
                        det_next[d_inc] = -1
                        det_next[det_tail[cid]] = d_inc
                        det_tail[cid] = d_inc
                        det_count[cid] += 1
                    elif owner != cid and cluster_active[owner]:
                        pv = var_head[owner]
                        while pv != -1:
                            var_in_cluster[pv] = cid
                            pv = var_next[pv]
                        if var_head[owner] != -1:
                            if var_head[cid] == -1:
                                var_head[cid] = var_head[owner]
                                var_tail[cid] = var_tail[owner]
                            else:
                                var_next[var_tail[cid]] = var_head[owner]
                                var_tail[cid] = var_tail[owner]
                            var_count[cid] += var_count[owner]

                        pd = det_head[owner]
                        while pd != -1:
                            det_owner[pd] = cid
                            pd = det_next[pd]
                        if det_head[owner] != -1:
                            det_next[det_tail[cid]] = det_head[owner]
                            det_tail[cid] = det_tail[owner]
                            det_count[cid] += det_count[owner]

                        clusters_solved[cid] = False
                        cluster_has_sol[cid] = False
                        cluster_active[owner] = False
                        cluster_has_sol[owner] = False

        # Assemble bit-packed local submatrix directly from sparse CSC (zero dense slicing!)
        n_loc = int(var_count[cid])
        m_loc = int(det_count[cid])
        v_arr = np.empty(n_loc, dtype=np.int64)
        pv = var_head[cid]
        iv = 0
        while pv != -1:
            v_arr[iv] = pv
            iv += 1
            pv = var_next[pv]
        v_arr = np.sort(v_arr)

        d_arr = np.empty(m_loc, dtype=np.int64)
        pd = det_head[cid]
        id_ = 0
        while pd != -1:
            d_arr[id_] = pd
            id_ += 1
            pd = det_next[pd]
        d_arr = np.sort(d_arr)

        target_local = np.empty(m_loc, dtype=np.uint8)
        for r in range(m_loc):
            d_id = d_arr[r]
            det_local_row[d_id] = r
            target_local[r] = s_res[d_id]

        n_words = (n_loc + 63) >> 6
        packed_sub = np.zeros((m_loc, n_words), dtype=np.uint64)
        post_sub = np.empty(n_loc, dtype=np.float64)
        cost_sub = np.empty(n_loc, dtype=np.float64)

        for c_i in range(n_loc):
            v_id = v_arr[c_i]
            post_sub[c_i] = posterior[v_id]
            cost_sub[c_i] = prior_llrs[v_id]
            word = c_i >> 6
            bit = np.uint64(1) << np.uint64(c_i & 63)
            est_bit = fault_est[v_id]
            for e_i in range(var_ptr[v_id], var_ptr[v_id + 1]):
                r_loc = det_local_row[var_chks[e_i]]
                packed_sub[r_loc, word] |= bit
                if est_bit:
                    target_local[r_loc] ^= np.uint8(1)

        for r in range(m_loc):
            det_local_row[d_arr[r]] = -1

        # Spend no Gaussian elimination effort on proven conflicts or unique
        # solutions. Ambiguous and multiword clusters keep the full OSD budget.
        if adaptive and n_words == 1:
            state, ones = _peel_local_word(packed_sub, target_local, n_loc)
            if state != 0:
                if budget_stats is not None:
                    budget_stats[2] += 1
                if state == 1:
                    clusters_solved[cid] = True
                    cluster_has_sol[cid] = True
                    for c_i in range(n_loc):
                        cand_sol[v_arr[c_i]] = (ones >> np.uint64(c_i)) & np.uint64(1)
                continue

        if budget_stats is not None:
            budget_stats[0] += 1
            budget_stats[1] += n_loc
        e_loc, is_solvable = _osd_cs_solve_packed(
            packed_sub,
            m_loc,
            n_loc,
            target_local,
            post_sub,
            cost_sub,
            osd_order,
        )
        if is_solvable:
            clusters_solved[cid] = True
            cluster_has_sol[cid] = True
            for c_i in range(n_loc):
                cand_sol[v_arr[c_i]] = e_loc[c_i]

    n_solved = 0
    for c_i in range(k_init):
        if cluster_active[c_i] and cluster_has_sol[c_i]:
            n_solved += 1

    recorded_sizes = np.empty(n_solved, dtype=np.int64)
    w_s = 0
    for c_i in range(k_init):
        if cluster_active[c_i] and cluster_has_sol[c_i]:
            recorded_sizes[w_s] = var_count[c_i]
            w_s += 1
            pv = var_head[c_i]
            while pv != -1:
                fault_est[pv] = cand_sol[pv]
                pv = var_next[pv]

    return fault_est, recorded_sizes


# ---------------------------------------------------------------------------
# Unified Decoder Class (Cycle-Aware Relay-BP + Localized Cluster LSD / Global OSD)
# ---------------------------------------------------------------------------


class CoDesignedQLDPCDecoder:
    """High-performance circuit-level DEM decoder supporting Co-Designed Relay-LSD & BP-OSD."""

    def __init__(
        self,
        dem_graph: DEMHypergraph,
        config: DecoderConfig | None = None,
        seed: int = 2026,
    ) -> None:
        self.dem = dem_graph
        self.config = config or DecoderConfig()
        self.rng = np.random.default_rng(seed)
        for key in ("cycle4_window", "bp_risk_threshold", "shortlist_size"):
            value = getattr(self.config, key)
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if not np.isfinite(self.config.cycle4_damping) or self.config.cycle4_damping < 0:
            raise ValueError("cycle4_damping must be nonnegative and finite")
        if self.config.cycle4_window and self.config.bp_schedule != "serial":
            raise ValueError("Dynamic four-cycle damping requires serial BP")
        if self.config.cycle4_rebound_only and not self.config.cycle4_window:
            raise ValueError("Rebound gating requires a positive cycle4_window")
        if self.config.shortlist_size and self.config.post_mode != "localized_cluster":
            raise ValueError("Shortlist decoding requires localized_cluster fallback")
        ratio = self.config.fast_review_ratio
        if not np.isfinite(ratio) or ratio < 1.0:
            raise ValueError("fast_review_ratio must be finite and at least 1")
        if ratio > 1.0 and not self.config.review_candidates:
            raise ValueError("A fast BP guard requires review_candidates")
        cutoff = self.config.fast_posterior_threshold
        if cutoff and not 0.5 <= cutoff <= 1.0:
            raise ValueError("fast_posterior_threshold must be zero or in [0.5, 1]")
        if cutoff and (not self.config.review_candidates or ratio > 1.0):
            raise ValueError("Posterior review requires review_candidates and fast_review_ratio=1")
        if self.config.posterior_osd and not self.config.shortlist_size:
            raise ValueError("Posterior OSD requires a positive shortlist_size")
        if not 0. <= self.config.expansion_threshold <= 1.:
            raise ValueError("expansion_threshold must be in [0, 1]")
        if self.config.expansion_threshold and not self.config.calibrate_posterior:
            raise ValueError("Candidate expansion requires calibrate_posterior")
        if self.config.calibrate_posterior and not (
            cutoff and self.config.posterior_osd and self.config.osd_order > 0
        ):
            raise ValueError("Calibration requires fast posterior review and positive-order posterior OSD")
        if self.config.transfer_strategy not in ("off", "bp", "balanced", "prior"):
            raise ValueError("Unknown transfer_strategy")
        if self.config.transfer_strategy != "off" and not self.config.calibrate_posterior:
            raise ValueError("Transfer search requires posterior calibration")
        if self.config.refine_recovery and not self.config.memory_distance:
            raise ValueError("Recovery refinement requires memory calibration")
        if self.config.memory_distance:
            _check_memory_distance(self.config.memory_distance)
            if self.config.transfer_strategy != "balanced":
                raise ValueError("Memory search requires the balanced transfer strategy")
        if self.config.adaptive_lsd and self.config.post_mode != "localized_cluster":
            raise ValueError("Adaptive LSD requires localized_cluster post-processing")
        self._review = None
        if self.config.review_candidates:
            self._review = PosteriorReview(self.dem) if cutoff else BPReview(self.dem, pair_context=ratio > 1.0)
        self._review_groups = self._review.groups if self._review else np.empty(0, dtype=np.int64)

        # Precompute per-variable cycle-aware NMS scaling factors
        c4 = self.dem.edge_cycle4_counts.astype(np.float64)
        self.var_alphas = (
            self.config.nms_alpha / (1.0 + self.config.cycle4_damping * np.log1p(c4))
        ).astype(np.float64)
        self._plain_alphas = np.full_like(self.var_alphas, self.config.nms_alpha)
        self._expected_cost = float(self.dem.priors @ self.dem.prior_llrs)
        if self.config.calibrate_posterior:
            p = self.dem.priors
            self._cost_scale = max(1e-12, float(np.sqrt(np.sum(p * (1. - p) * self.dem.prior_llrs**2))))

        # Order check layers by increasing degree
        chk_degs = self.dem.chk_ptr[1:] - self.dem.chk_ptr[:-1]
        self.chk_order = np.argsort(chk_degs, kind="stable").astype(np.int64)
        self._max_check_degree = int(chk_degs.max(initial=0))
        if self.config.refine_recovery:
            self._reverse_order = self.chk_order[::-1].copy()
            self._refine_gain = np.full_like(self.var_alphas, .60)

        # Pre-pack H_DEM once for zero-repacking global OSD-CS and fallback solves
        self._packed_h_dem = (
            pack_bits_uint64(self.dem.h_dem)
            if self.dem.num_detectors > 0 and self.dem.num_faults > 0
            else np.zeros((self.dem.num_detectors, 0), dtype=np.uint64)
        )

        if self.config.transfer_strategy != "off":
            from .transfer import memory_map, pivot_basis
            distance = self.config.memory_distance
            self._memory = memory_map(distance, self.dem.priors, self.dem.num_detectors) if distance else None
            self._basis = pivot_basis(self._packed_h_dem, self.dem.prior_llrs)
            self._prior_weight = {"bp": 0., "balanced": -1., "prior": 3.}[self.config.transfer_strategy]

        # Pre-sample disordered memory matrix for Relay-BP legs
        legs = max(self.config.relay_legs, 1)
        self.relay_gammas = self.rng.uniform(
            self.config.relay_gamma_min,
            self.config.relay_gamma_max,
            size=(legs, max(self.dem.num_faults, 1)),
        ).astype(np.float64)

        # Reusable worker pool across repeated `decode_batch` invocations
        self._pool: ThreadPoolExecutor | None = None
        self._pool_workers: int = 0
        self._pool_finalizer: weakref.finalize | None = None

    def _get_executor(self, workers: int) -> ThreadPoolExecutor:
        if self._pool is None or self._pool_workers != workers:
            self.close()
            pool = ThreadPoolExecutor(max_workers=workers)
            self._pool = pool
            self._pool_workers = workers
            self._pool_finalizer = weakref.finalize(self, pool.shutdown, wait=False)
        return self._pool

    def close(self) -> None:
        """Shut down any cached worker thread pool owned by this decoder."""
        if self._pool_finalizer is not None and self._pool_finalizer.alive:
            self._pool_finalizer()
        self._pool = None
        self._pool_workers = 0
        self._pool_finalizer = None

    def decode_detailed(
        self, syndrome: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int, int, list[int]]:
        """Decode a single binary detector syndrome vector.

        Returns:
            obs_pred: (num_observables,) uint8 predicted logical observable flips.
            fault_est: (num_faults,) uint8 estimated spacetime fault vector.
            stage: 0 (Leg-0 BP), 1 (Relay-BP), 2 (Post-processor).
            bp_iters: initial and Relay BP iterations, excluding optional post-processing sweeps.
            cluster_sizes: list of variable counts in solved local clusters (if any).
        """
        syn = np.asarray(syndrome, dtype=np.uint8) & 1
        if syn.shape != (self.dem.num_detectors,):
            raise ValueError(f"Expected syndrome with shape ({self.dem.num_detectors},)")
        if self.dem.num_faults == 0:
            return (
                np.zeros(self.dem.num_observables, dtype=np.uint8),
                np.zeros(0, dtype=np.uint8),
                0,
                0,
                [],
            )

        hard_est, posterior, conv, stage, iters = _run_relay_bp_single_shot(
            self.dem.num_detectors,
            self.dem.num_faults,
            self.dem.chk_ptr,
            self.dem.chk_edges,
            self.dem.chk_msg_idx,
            self.dem.var_ptr,
            self.dem.var_msg_idx,
            self.chk_order,
            self._max_check_degree,
            self.dem.prior_llrs,
            self.var_alphas,
            syn,
            self.config.bp_schedule == "serial",
            self.config.bp_max_iter,
            self.config.bp_damping,
            self.config.llr_clip,
            self.config.relay_legs,
            self.config.relay_iter_per_leg,
            self.relay_gammas,
            (self._plain_alphas, self.config.cycle4_window, np.zeros(2, dtype=np.int64),
             self.config.cycle4_rebound_only)
            if self.config.cycle4_window else None,
        )

        cluster_sizes: list[int] = []
        if not conv:
            if self.config.post_mode == "global_osd":
                hard_est, _ = _osd_cs_solve_packed(
                    self._packed_h_dem,
                    self.dem.num_detectors,
                    self.dem.num_faults,
                    syn,
                    posterior,
                    self.dem.prior_llrs,
                    self.config.osd_order,
                )
                cluster_sizes.append(int(self.dem.num_faults))
            elif self.config.post_mode == "localized_cluster":
                hard_est, cluster_sizes = self._solve_localized_clusters(
                    syn, hard_est, posterior
                )

        if self.config.fast_posterior_threshold and stage == 0 and iters < 10:
            if needs_review(hard_est, self._review_groups, 2):
                self._review.review_posterior(
                    hard_est, self.config.fast_posterior_threshold, self.config.calibrate_posterior,
                )
        elif self._review and needs_review(hard_est, self._review_groups):
            self._review.review_scored(hard_est, self._review_ratio(stage, iters))
        obs_pred = np.zeros(self.dem.num_observables, dtype=np.uint8)
        _predict_observables(self.dem.obs_matrix, hard_est, obs_pred)

        return obs_pred, hard_est, stage, int(iters), cluster_sizes

    def _refine_recovery(self, syndrome, candidate, width):
        from .refinement import refine_recovery

        return refine_recovery(
            candidate, syndrome, self.dem.prior_llrs, self.dem.obs_matrix,
            self.dem.var_ptr, self.dem.var_chks, self.dem.chk_ptr, self.dem.chk_edges,
            self._reverse_order, self._refine_gain, self.config.llr_clip, self._max_check_degree,
            self._expected_cost + self._cost_scale, self._basis, width, self.config.osd_order,
        )

    def _solve_localized_clusters(
        self,
        syndrome: np.ndarray,
        bp_hard: np.ndarray,
        posterior: np.ndarray,
        budget: np.ndarray | None = None,
        diagnostics: list | None = None,
    ) -> tuple[np.ndarray, list[int]]:
        """Try optional bounded OSD, then solve unresolved syndromes with local LSD."""
        if budget is None:
            budget = np.zeros(5, dtype=np.int64)
        if self.config.calibrate_posterior and self.dem.num_observables <= 64:
            args = (self.dem.var_ptr, self.dem.var_chks, syndrome, self.dem.prior_llrs,
                    posterior, self.dem.obs_matrix, self.config.shortlist_size, self.config.osd_order,
                    self._expected_cost, self._cost_scale, self.config.expansion_threshold)
            if self.config.transfer_strategy != "off":
                from .transfer import _solve_transfer
                candidate, solved, width, expanded, raw, risk, label, slots, retries = _solve_transfer(
                    *args, self._basis, self._prior_weight, self._memory,
                )
            else:
                from .adaptive_list import solve_adaptive
                candidate, solved, width, expanded, raw, risk, label = solve_adaptive(*args)
                slots = retries = 0
            sweeps = 0
            if self.config.refine_recovery and solved and expanded and raw < 0.:
                sweeps, extra = self._refine_recovery(syndrome, candidate, width)
                slots += extra
            if diagnostics is not None:
                diagnostics.extend((expanded, raw, risk, label, slots, retries, sweeps))
            if solved:
                budget[4] += 1
                return candidate, [width]
        elif self.config.shortlist_size:
            from .shortlist import solve_shortlist

            candidate, solved = solve_shortlist(
                self.dem.var_ptr, self.dem.var_chks, syndrome, self.dem.prior_llrs,
                posterior, self.config.shortlist_size, self.config.osd_order,
                self.dem.obs_matrix if self.config.posterior_osd else None,
                1.5 * self._expected_cost,
            )
            if solved:
                budget[4] += 1
                return candidate, [min(self.config.shortlist_size, self.dem.num_faults)]
        fault_est, sizes_arr = _solve_localized_clusters_numba(
            syndrome,
            bp_hard,
            posterior,
            self.dem.num_detectors,
            self.dem.num_faults,
            self.dem.chk_ptr,
            self.dem.chk_edges,
            self.dem.var_ptr,
            self.dem.var_chks,
            self._packed_h_dem,
            self.dem.prior_llrs,
            self.config.osd_order,
            self.config.cluster_growth_step,
            self.config.max_cluster_vars,
            self.config.adaptive_lsd,
            budget[:4],
        )
        return fault_est, sizes_arr.tolist()

    def decode_batch(
        self, syndromes: np.ndarray, *, workers: int = 1, trace: bool = False
    ) -> tuple[np.ndarray, DecodingTelemetry]:
        """Decode (shots, detectors) in bounded blocks, optionally on multiple CPU workers.

        Workers share read-only decoder parameters. Results and telemetry follow input order.
        With trace=True, shot_stages and shot_iterations match decode_detailed for each
        input. Stages are 0 (initial BP), 1 (relay BP) and 2 (post-processing).
        Dynamic damping and risk screening add shot_damped_sweeps and shot_bp_risk
        respectively when enabled. A risk flag is advisory and never changes a correction.
        With review_candidates enabled, shot_review_ambiguous marks competing logical
        classes and shot_review_changed records revisions on any exit. A revision is
        not a guarantee that the final logical prediction is correct.
        The guarded preset also records shot_fast_review_ratio, zero when there
        was no proposed fast BP change. review_withheld counts rejected proposals.
        For posterior review shot_fast_alternative records the largest alternative
        class probability on the local list. shot_fast_error_probability sums all
        alternative classes. A zero outside the reviewed set means no estimate.
        The calibrated preset records shot_expanded and first-list OSD error
        estimates before and after calibration in shot_probe_raw_risk and
        shot_probe_risk (-1 if unavailable). For scored BP or OSD probes up to
        64 observables, bit i of shot_probe_label is the original logical bit i.
        The transfer preset counts expanded-list assignments in shot_budget_slots.
        The count includes assignments pruned by the prior-weight bound.
        Memory sums this budget across all expanded rankings. Its
        shot_memory_retries counts extra rankings after the first (0 to 2).
        Refinement adds its assignments to the same budget and records
        its reverse BP sweeps separately in shot_refinement_sweeps.
        """
        if workers < 1:
            raise ValueError("workers must be at least 1")
        syn_batch = np.ascontiguousarray(np.asarray(syndromes, dtype=np.uint8) & 1)
        if syn_batch.ndim != 2 or syn_batch.shape[1] != self.dem.num_detectors:
            raise ValueError(f"Expected syndromes with shape (shots, {self.dem.num_detectors})")
        n_shots = syn_batch.shape[0]
        block_size = 64
        if n_shots <= block_size or not self.dem.num_faults:
            return self._decode_block(syn_batch, trace)

        blocks = (syn_batch[i : i + block_size] for i in range(0, n_shots, block_size))
        out = np.empty((n_shots, self.dem.num_observables), dtype=np.uint8)
        total = DecodingTelemetry(num_shots=n_shots)
        run = self._get_executor(workers).map if workers > 1 else map
        for i, (pred, stats) in enumerate(run(self._decode_block, blocks, repeat(trace))):
            start = i * block_size
            out[start : start + len(pred)] = pred
            total.bp_leg0_converged += stats.bp_leg0_converged
            total.relay_converged += stats.relay_converged
            total.post_invocations += stats.post_invocations
            total.total_bp_iterations += stats.total_bp_iterations
            total.num_clusters_total += stats.num_clusters_total
            total.damped_sweeps += stats.damped_sweeps
            total.shortened_legs += stats.shortened_legs
            total.bp_risk_count += stats.bp_risk_count
            total.local_eliminations += stats.local_eliminations
            total.local_elimination_columns += stats.local_elimination_columns
            total.local_solves_skipped += stats.local_solves_skipped
            total.global_fallbacks += stats.global_fallbacks
            total.review_ambiguous += stats.review_ambiguous
            total.review_changed += stats.review_changed
            total.review_withheld += stats.review_withheld
            total.shortlist_solved += stats.shortlist_solved
            total.candidate_expansions += stats.candidate_expansions
            total.budget_slots += stats.budget_slots
            total.memory_retries += stats.memory_retries
            total.refinement_sweeps += stats.refinement_sweeps
            total.cluster_sizes.extend(stats.cluster_sizes)
            total.shot_max_cluster_sizes.extend(stats.shot_max_cluster_sizes)
            if trace:
                total.shot_stages.extend(stats.shot_stages)
                total.shot_iterations.extend(stats.shot_iterations)
                total.shot_damped_sweeps.extend(stats.shot_damped_sweeps)
                total.shot_bp_risk.extend(stats.shot_bp_risk)
                total.shot_review_ambiguous.extend(stats.shot_review_ambiguous)
                total.shot_review_changed.extend(stats.shot_review_changed)
                total.shot_fast_review_ratio.extend(stats.shot_fast_review_ratio)
                total.shot_fast_alternative.extend(stats.shot_fast_alternative)
                total.shot_fast_error_probability.extend(stats.shot_fast_error_probability)
                total.shot_expanded.extend(stats.shot_expanded)
                total.shot_budget_slots.extend(stats.shot_budget_slots)
                total.shot_memory_retries.extend(stats.shot_memory_retries)
                total.shot_refinement_sweeps.extend(stats.shot_refinement_sweeps)
                total.shot_probe_raw_risk.extend(stats.shot_probe_raw_risk)
                total.shot_probe_risk.extend(stats.shot_probe_risk)
                total.shot_probe_label.extend(stats.shot_probe_label)
        return out, total

    def _review_ratio(self, stage, iters):
        return self.config.fast_review_ratio if stage == 0 and iters < 10 else 1.0

    def _review_candidate(self, hard, index, telemetry, trace, stage=2, iters=0) -> None:
        cutoff = self.config.fast_posterior_threshold
        if cutoff and stage == 0 and iters < 10:
            calibrate = self.config.calibrate_posterior
            if trace and calibrate and self.dem.num_observables <= 64:
                from .adaptive_list import _label
                telemetry.shot_probe_label[index] = _label(hard, self.dem.obs_matrix)
            ambiguous, changed, prob, risk = self._review.review_posterior(hard, cutoff, calibrate)
            telemetry.review_withheld += int(prob > .5 and not changed)
            if trace:
                telemetry.shot_fast_alternative[index] = prob
                telemetry.shot_fast_error_probability[index] = risk
        else:
            threshold = self._review_ratio(stage, iters)
            ambiguous, changed, ratio = self._review.review_scored(hard, threshold)
            telemetry.review_withheld += int(ratio > 0 and not changed)
            if trace and threshold > 1.0:
                telemetry.shot_fast_review_ratio[index] = ratio
        telemetry.review_ambiguous += int(ambiguous)
        telemetry.review_changed += int(changed)
        if trace:
            telemetry.shot_review_ambiguous[index] = ambiguous
            telemetry.shot_review_changed[index] = changed

    def _decode_block(
        self, syn_batch: np.ndarray, trace: bool = False
    ) -> tuple[np.ndarray, DecodingTelemetry]:
        n_shots = syn_batch.shape[0]
        telemetry = DecodingTelemetry(num_shots=n_shots)
        telemetry.shot_max_cluster_sizes = [0] * n_shots
        if trace and self.config.fast_review_ratio > 1.0:
            telemetry.shot_fast_review_ratio = [0.0] * n_shots
        if trace and self.config.transfer_strategy != "off":
            telemetry.shot_budget_slots = [0] * n_shots
        if trace and self.config.memory_distance:
            telemetry.shot_memory_retries = [0] * n_shots
        if trace and self.config.refine_recovery:
            telemetry.shot_refinement_sweeps = [0] * n_shots
        if trace and self.config.calibrate_posterior:
            telemetry.shot_expanded = [False] * n_shots
            telemetry.shot_probe_raw_risk = [-1.] * n_shots
            telemetry.shot_probe_risk = [-1.] * n_shots
            telemetry.shot_probe_label = [0] * n_shots
        if trace and self.config.fast_posterior_threshold:
            telemetry.shot_fast_alternative = [0.0] * n_shots
            telemetry.shot_fast_error_probability = [0.0] * n_shots
        if self.dem.num_faults == 0 or n_shots == 0:
            if trace:
                telemetry.shot_stages = [0] * n_shots
                telemetry.shot_iterations = [0] * n_shots
                if self.config.cycle4_window:
                    telemetry.shot_damped_sweeps = [0] * n_shots
                if self.config.bp_risk_threshold:
                    telemetry.shot_bp_risk = [False] * n_shots
                if self._review:
                    telemetry.shot_review_ambiguous = [False] * n_shots
                    telemetry.shot_review_changed = [False] * n_shots
            return np.zeros((n_shots, self.dem.num_observables), dtype=np.uint8), telemetry

        window = self.config.cycle4_window
        threshold = self.config.bp_risk_threshold
        counters = np.zeros((n_shots, 2), dtype=np.int64) if window else None
        flags = np.zeros(n_shots, dtype=np.bool_) if threshold else None
        obs_out, stages, iters_arr, pending, reviews = _run_relay_bp_batch_numba(
            syn_batch,
            self.dem.num_detectors,
            self.dem.num_faults,
            self.dem.chk_ptr,
            self.dem.chk_edges,
            self.dem.chk_msg_idx,
            self.dem.var_ptr,
            self.dem.var_msg_idx,
            self.chk_order,
            self._max_check_degree,
            self.dem.prior_llrs,
            self.var_alphas,
            self.dem.obs_matrix,
            self.config.bp_schedule == "serial",
            self.config.bp_max_iter,
            self.config.bp_damping,
            self.config.llr_clip,
            self.config.relay_legs,
            self.config.relay_iter_per_leg,
            self.relay_gammas,
            self._review_groups,
            (self._plain_alphas, window, counters, self.config.cycle4_rebound_only) if window else None,
            (threshold, self._expected_cost, flags) if threshold else None,
            bool(self.config.fast_posterior_threshold),
            (self.dem.var_ptr, self.dem.var_chks) if self.config.bp_schedule == "serial" else None,
        )

        if self._review:
            if trace:
                telemetry.shot_review_ambiguous = [False] * n_shots
                telemetry.shot_review_changed = [False] * n_shots
            for s_idx, hard in reviews:
                # Project exactly once. The XOR accumulator needs a zero output.
                self._review_candidate(hard, s_idx, telemetry, trace, stages[s_idx], iters_arr[s_idx])
                _predict_observables(self.dem.obs_matrix, hard, obs_out[s_idx])
        if counters is not None:
            if not self.config.cycle4_damping:
                counters[:, 0] = 0  # Early handoff without gain changes.
            telemetry.damped_sweeps = int(counters[:, 0].sum())
            telemetry.shortened_legs = int(counters[:, 1].sum())
            if trace:
                telemetry.shot_damped_sweeps = counters[:, 0].tolist()
        if flags is not None:
            telemetry.bp_risk_count = int(flags.sum())
            if trace:
                telemetry.shot_bp_risk = flags.tolist()
        telemetry.total_bp_iterations = int(np.sum(iters_arr))
        telemetry.bp_leg0_converged = int(np.sum(stages == 0))
        telemetry.relay_converged = int(np.sum(stages == 1))
        telemetry.post_invocations = len(pending)
        if trace:
            telemetry.shot_stages = stages.tolist()
            telemetry.shot_iterations = iters_arr.tolist()

        budget = np.zeros(5, dtype=np.int64)
        for s_idx, post in pending:
            syn = syn_batch[s_idx]

            if self.config.post_mode == "global_osd":
                fault_est, _ = _osd_cs_solve_packed(
                    self._packed_h_dem,
                    self.dem.num_detectors,
                    self.dem.num_faults,
                    syn,
                    post,
                    self.dem.prior_llrs,
                    self.config.osd_order,
                )
                c_sizes = [int(self.dem.num_faults)]
            else:
                fault_est = (post < 0.0).astype(np.uint8)
                c_sizes = []
                if self.config.post_mode == "localized_cluster":
                    details = [] if self.config.calibrate_posterior else None
                    fault_est, c_sizes = self._solve_localized_clusters(syn, fault_est, post, budget, details)
                    if details:
                        expanded, raw, risk, label, slots, retries, sweeps = details
                        telemetry.refinement_sweeps += sweeps
                        if trace and self.config.refine_recovery:
                            telemetry.shot_refinement_sweeps[s_idx] = sweeps
                        telemetry.memory_retries += retries
                        if trace and self.config.memory_distance:
                            telemetry.shot_memory_retries[s_idx] = retries
                        telemetry.budget_slots += slots
                        if trace and self.config.transfer_strategy != "off":
                            telemetry.shot_budget_slots[s_idx] = slots
                        telemetry.candidate_expansions += int(expanded)
                        if trace:
                            telemetry.shot_expanded[s_idx] = expanded
                            telemetry.shot_probe_raw_risk[s_idx] = raw
                            telemetry.shot_probe_risk[s_idx] = risk
                            telemetry.shot_probe_label[s_idx] = label

            if self._review and needs_review(fault_est, self._review_groups):
                self._review_candidate(fault_est, s_idx, telemetry, trace)
            _predict_observables(self.dem.obs_matrix, fault_est, obs_out[s_idx])
            telemetry.shot_max_cluster_sizes[s_idx] = max(c_sizes, default=0)
            telemetry.num_clusters_total += len(c_sizes)
            telemetry.cluster_sizes.extend(c_sizes)

        (telemetry.local_eliminations, telemetry.local_elimination_columns,
         telemetry.local_solves_skipped, telemetry.global_fallbacks,
         telemetry.shortlist_solved) = budget.tolist()
        return obs_out, telemetry


def make_baseline_bposd_config(bp_max_iter: int = 30, osd_order: int = 10) -> DecoderConfig:
    """Standard Parallel Flooding Normalized Min-Sum BP + Global OSD-CS baseline."""
    return DecoderConfig(
        bp_max_iter=bp_max_iter,
        bp_schedule="parallel",
        nms_alpha=0.75,
        bp_damping=0.0,
        cycle4_damping=0.0,
        relay_legs=0,
        post_mode="global_osd",
        osd_order=osd_order,
    )


def make_baseline_bplsd_config(bp_max_iter: int = 30, osd_order: int = 8) -> DecoderConfig:
    """Standard Parallel Flooding BP + Localized Cluster OSD-CS (BP-LSD baseline)."""
    return DecoderConfig(
        bp_max_iter=bp_max_iter,
        bp_schedule="parallel",
        nms_alpha=0.75,
        bp_damping=0.0,
        cycle4_damping=0.0,
        relay_legs=0,
        post_mode="localized_cluster",
        osd_order=osd_order,
    )


def make_codesigned_relay_lsd_config(
    nms_alpha: float = 0.82,
    bp_damping: float = 0.18,
    cycle4_damping: float = 0.10,
    relay_legs: int = 4,
    osd_order: int = 8,
) -> DecoderConfig:
    """Co-Designed Cycle-Aware Serial NMS-BP + Disordered Relay-BP + Localized Cluster LSD."""
    return DecoderConfig(
        bp_max_iter=24,
        bp_schedule="serial",
        nms_alpha=nms_alpha,
        bp_damping=bp_damping,
        cycle4_damping=cycle4_damping,
        relay_legs=relay_legs,
        relay_iter_per_leg=10,
        relay_gamma_min=-0.20,
        relay_gamma_max=0.65,
        post_mode="localized_cluster",
        osd_order=osd_order,
    )


def make_adaptive_relay_lsd_config(
    *, cycle4_damping: float = 0.06, cycle4_window: int = 3,
    bp_risk_threshold: int = 10, adaptive_lsd: bool = True,
) -> DecoderConfig:
    """Opt in to residual-triggered serial BP, convergence screening and LSD peeling.

    A window of zero uses static gains. Set damping to zero with a positive
    window to isolate early handoff without any gain changes.
    """
    cfg = make_codesigned_relay_lsd_config(0.85, 0.20, cycle4_damping)
    cfg.cycle4_window = cycle4_window
    cfg.bp_risk_threshold = bp_risk_threshold
    cfg.adaptive_lsd = adaptive_lsd
    return cfg


def make_accuracy_relay_lsd_config() -> DecoderConfig:
    """Review BP alternatives, then try bounded OSD before falling back to LSD."""
    cfg = make_adaptive_relay_lsd_config(
        cycle4_window=2, cycle4_damping=0.03, bp_risk_threshold=0,
    )
    cfg.cycle4_rebound_only = True
    cfg.relay_legs = 2
    cfg.review_candidates = True
    cfg.shortlist_size = 256
    cfg.osd_order = 64
    return cfg


def make_guarded_relay_lsd_config(*, fast_review_ratio: float = 1.10) -> DecoderConfig:
    """Require a clear logical-class winner on fast BP exits. 1.0 restores v0.5."""
    cfg = make_accuracy_relay_lsd_config()
    cfg.fast_review_ratio = fast_review_ratio
    return cfg


def make_posterior_relay_lsd_config(*, fast_posterior_threshold: float = .54) -> DecoderConfig:
    """Score competing logical classes on fast BP exits and in the OSD shortlist."""
    cfg = make_accuracy_relay_lsd_config()
    cfg.fast_posterior_threshold = fast_posterior_threshold
    cfg.posterior_osd = True
    return cfg


def make_calibrated_relay_lsd_config(*, expansion_threshold: float = .12) -> DecoderConfig:
    """Calibrate BP and initial OSD class risks and expand uncertain OSD lists."""
    cfg = make_posterior_relay_lsd_config()
    cfg.calibrate_posterior = True
    cfg.expansion_threshold = expansion_threshold
    return cfg


def make_transfer_relay_lsd_config(*, strategy: str = "balanced", expansion_threshold: float = .35) -> DecoderConfig:
    """Calibrate initial-list risk across code sizes and compare fixed-budget OSD rankings."""
    if strategy not in ("bp", "balanced", "prior"):
        raise ValueError("strategy must be bp, balanced or prior")
    cfg = make_calibrated_relay_lsd_config(expansion_threshold=expansion_threshold)
    cfg.transfer_strategy = strategy
    return cfg


def _check_memory_distance(distance):
    if not isinstance(distance, (int, np.integer)) or distance not in (6, 10, 12, 18):
        raise ValueError("Memory decoding requires BB distance 6, 10, 12 or 18")


def make_memory_relay_lsd_config(*, distance: int, expansion_threshold: float = .05) -> DecoderConfig:
    """Use distance-conditioned list risk and bounded retries. Distance 18 reuses the distance-12 fit."""
    _check_memory_distance(distance)
    cfg = make_transfer_relay_lsd_config(expansion_threshold=expansion_threshold)
    cfg.memory_distance = int(distance)
    return cfg


def make_refined_relay_lsd_config(*, distance: int) -> DecoderConfig:
    """Re-rank costly recoveries with a short reverse BP pass on the original prior."""
    cfg = make_memory_relay_lsd_config(distance=distance)
    cfg.refine_recovery = True
    return cfg
