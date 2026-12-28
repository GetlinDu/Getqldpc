"""Spacetime Detector Error Model (DEM) Hypergraph & Trapping-Set Spectrum Analyzer.

Extracts exact merged hypergraph parity-check matrices from `stim.DetectorErrorModel`
and evaluates fast Numba-accelerated topological metrics for circuit-decoder co-design:
  1. Per-variable and global probability-weighted 4-cycle spectrum (short cycles in DEM).
  2. 64-bit Zobrist XOR-hashing low-weight undetected logical error census (W_1, W_2, W_3, W_4),
     directly quantifying hook-error effective distance degradation in milliseconds.
  3. Symmetric (2, 2) / (3, 1) elementary trapping-set vulnerability indicators.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import numpy as np
from numba import njit
import stim

from .gf2 import pack_bits_uint64, popcount_uint64


@njit(cache=True)
def _build_dem_matrices_and_csr_numba(
    num_det: int,
    num_obs: int,
    n_faults: int,
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    obs_ptr: np.ndarray,
    obs_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled construction of dense H_DEM, obs_matrix, and CSR check->variable incidence."""
    total_nnz = var_chks.shape[0]
    h_dem = np.zeros((num_det, n_faults), dtype=np.uint8)
    obs_mat = np.zeros((num_obs, n_faults), dtype=np.uint8)
    chk_deg = np.zeros(num_det, dtype=np.int64)

    for j in range(n_faults):
        for idx in range(var_ptr[j], var_ptr[j + 1]):
            d = var_chks[idx]
            h_dem[d, j] = 1
            chk_deg[d] += 1
        for idx in range(obs_ptr[j], obs_ptr[j + 1]):
            o = obs_ids[idx]
            if o < num_obs:
                obs_mat[o, j] = 1

    chk_ptr = np.zeros(num_det + 1, dtype=np.int64)
    acc = 0
    for d in range(num_det):
        chk_ptr[d] = acc
        acc += chk_deg[d]
    chk_ptr[num_det] = acc

    chk_edges = np.empty(total_nnz, dtype=np.int64)
    chk_msg_idx = np.empty(total_nnz, dtype=np.int64)
    write_pos = chk_ptr[:-1].copy()

    for j in range(n_faults):
        for idx in range(var_ptr[j], var_ptr[j + 1]):
            d = var_chks[idx]
            pos = write_pos[d]
            chk_edges[pos] = j
            chk_msg_idx[pos] = idx
            write_pos[d] = pos + 1

    return h_dem, obs_mat, chk_ptr, chk_edges, chk_msg_idx


@dataclass
class DEMHypergraph:
    """Merged spacetime decoding hypergraph H_DEM (num_detectors x num_faults)."""

    num_detectors: int
    num_observables: int
    num_faults: int
    # Dense binary matrices (uint8) for linear algebra
    h_dem: np.ndarray  # (M, N) uint8
    obs_matrix: np.ndarray  # (K, N) uint8
    priors: np.ndarray  # (N,) float64 fault probabilities
    prior_llrs: np.ndarray  # (N,) float64 log((1 - p) / p)
    # CSR check->faults and CSC fault->checks incidence arrays for O(|E|) message passing
    chk_ptr: np.ndarray  # (M + 1,) int64
    chk_edges: np.ndarray  # (nnz,) int64
    chk_msg_idx: np.ndarray  # (nnz,) int64 index into message array [0..nnz-1]
    var_ptr: np.ndarray  # (N + 1,) int64
    var_chks: np.ndarray  # (nnz,) int64
    var_msg_idx: np.ndarray  # (nnz,) int64 index into message array [0..nnz-1]
    # Precomputed per-edge 4-cycle participation counts
    edge_cycle4_counts: np.ndarray  # (N,) int64
    # Analytical irreducible ambiguity rates captured during hyperedge merging
    undetected_logical_prob: float  # weight-1 faults with det==() and obs!=0
    identical_syndrome_ambiguity_prob: float  # weight-2 same-syndrome different-obs collision
    # Cached global 4-cycle metrics (with mutation-safe signature)
    total_4cycles: int = 0
    weighted_4cycle_score: float = 0.0
    _cycle4_cache_sig: tuple[int, int, float] | None = None

    @classmethod
    def from_stim_dem(
        cls,
        dem: stim.DetectorErrorModel,
        min_prob: float = 1e-12,
    ) -> "DEMHypergraph":
        """Parse and merge a `stim.DetectorErrorModel` into a canonical `DEMHypergraph`."""
        flat = dem.flattened()
        num_det = int(flat.num_detectors)
        num_obs = int(flat.num_observables)

        # Group mechanisms by sorted detector tuple -> dict[obs_tuple, combined_prob]
        grouped: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}
        undetected_logical_p = 0.0

        for inst in flat:
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            if p <= min_prob:
                continue

            dets_list: list[int] = []
            obs_list: list[int] = []
            prev_d = -1
            dets_canonical = True
            prev_o = -1
            obs_canonical = True

            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    d_id = int(t.val)
                    if d_id <= prev_d:
                        dets_canonical = False
                    prev_d = d_id
                    dets_list.append(d_id)
                elif t.is_logical_observable_id():
                    o_id = int(t.val)
                    if o_id <= prev_o:
                        obs_canonical = False
                    prev_o = o_id
                    obs_list.append(o_id)

            if dets_canonical:
                det_key = tuple(dets_list)
            else:
                dets_set: set[int] = set()
                for d_id in dets_list:
                    if d_id in dets_set:
                        dets_set.remove(d_id)
                    else:
                        dets_set.add(d_id)
                det_key = tuple(sorted(dets_set))

            if obs_canonical:
                obs_key = tuple(obs_list)
            else:
                obs_set: set[int] = set()
                for o_id in obs_list:
                    if o_id in obs_set:
                        obs_set.remove(o_id)
                    else:
                        obs_set.add(o_id)
                obs_key = tuple(sorted(obs_set))

            if not det_key:
                if obs_key:
                    undetected_logical_p = (
                        undetected_logical_p * (1.0 - p) + (1.0 - undetected_logical_p) * p
                    )
                continue

            obs_bucket = grouped.get(det_key)
            if obs_bucket is None:
                grouped[det_key] = {obs_key: p}
            else:
                prev_p = obs_bucket.get(obs_key, 0.0)
                obs_bucket[obs_key] = prev_p * (1.0 - p) + (1.0 - prev_p) * p

        # Build merged columns in deterministic sorted detector-tuple order
        sorted_det_keys = sorted(grouped.keys())
        n_faults = len(sorted_det_keys)
        obs_tuples: list[tuple[int, ...]] = []
        priors_list: list[float] = []
        ambiguity_prob = 0.0

        for det_key in sorted_det_keys:
            obs_bucket = grouped[det_key]
            if len(obs_bucket) == 1:
                obs_key, p_val = next(iter(obs_bucket.items()))
                total_odd_p = p_val
                best_obs = obs_key
            else:
                total_odd_p = 0.0
                best_obs = ()
                best_p = -1.0
                probs_sorted = sorted(obs_bucket.values(), reverse=True)
                ambiguity_prob += float(sum(probs_sorted[1:]))
                for o_key, p_val in obs_bucket.items():
                    total_odd_p = total_odd_p * (1.0 - p_val) + (1.0 - total_odd_p) * p_val
                    if p_val > best_p:
                        best_p = p_val
                        best_obs = o_key

            total_odd_p = float(np.clip(total_odd_p, 1e-12, 0.499999))
            obs_tuples.append(best_obs)
            priors_list.append(total_odd_p)

        var_ptr = np.zeros(n_faults + 1, dtype=np.int64)
        if n_faults > 0:
            np.cumsum([len(dt) for dt in sorted_det_keys], out=var_ptr[1:])
        total_nnz = int(var_ptr[n_faults])
        var_chks = np.fromiter(
            itertools.chain.from_iterable(sorted_det_keys),
            dtype=np.int64,
            count=total_nnz,
        )
        var_msg_idx = np.arange(total_nnz, dtype=np.int64)

        obs_ptr = np.zeros(n_faults + 1, dtype=np.int64)
        if n_faults > 0:
            np.cumsum([len(ot) for ot in obs_tuples], out=obs_ptr[1:])
        total_obs_nnz = int(obs_ptr[n_faults])
        obs_ids = np.fromiter(
            itertools.chain.from_iterable(obs_tuples),
            dtype=np.int64,
            count=total_obs_nnz,
        )

        h_dem, obs_mat, chk_ptr, chk_edges, chk_msg_idx = _build_dem_matrices_and_csr_numba(
            num_det, num_obs, n_faults, var_ptr, var_chks, obs_ptr, obs_ids
        )

        priors = np.asarray(priors_list, dtype=np.float64)
        prior_llrs = np.log((1.0 - priors) / priors)

        edge_c4, total_c4, weighted_c4 = _compute_cycle4_spectrum_numba(
            num_det, n_faults, var_ptr, var_chks, priors
        )
        cache_sig = (
            int(var_chks.size),
            int(var_chks.sum()) if var_chks.size > 0 else 0,
            float(priors.sum()) if priors.size > 0 else 0.0,
        )

        return cls(
            num_detectors=num_det,
            num_observables=num_obs,
            num_faults=n_faults,
            h_dem=h_dem,
            obs_matrix=obs_mat,
            priors=priors,
            prior_llrs=prior_llrs,
            chk_ptr=chk_ptr,
            chk_edges=chk_edges,
            chk_msg_idx=chk_msg_idx,
            var_ptr=var_ptr,
            var_chks=var_chks,
            var_msg_idx=var_msg_idx,
            edge_cycle4_counts=edge_c4,
            undetected_logical_prob=undetected_logical_p,
            identical_syndrome_ambiguity_prob=ambiguity_prob,
            total_4cycles=int(total_c4),
            weighted_4cycle_score=float(weighted_c4),
            _cycle4_cache_sig=cache_sig,
        )


@njit(cache=True)
def _compute_cycle4_spectrum_numba(
    num_det: int,
    num_faults: int,
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    priors: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """Exact O(N * w^2) 4-cycle count, per-edge participation, and prior-weighted score."""
    edge_c4 = np.zeros(num_faults, dtype=np.int64)
    if num_det < 2 or num_faults < 2:
        return edge_c4, 0, 0.0

    max_pair_events = 0
    for j in range(num_faults):
        deg = var_ptr[j + 1] - var_ptr[j]
        if deg >= 2:
            max_pair_events += (deg * (deg - 1)) >> 1
    if max_pair_events < 2:
        return edge_c4, 0, 0.0

    pair_counts = np.zeros((num_det, num_det), dtype=np.int32)
    pair_prob_sum = np.zeros((num_det, num_det), dtype=np.float64)
    pair_prob_sq_sum = np.zeros((num_det, num_det), dtype=np.float64)
    multi_d1 = np.empty((max_pair_events >> 1) + 1, dtype=np.int32)
    multi_d2 = np.empty((max_pair_events >> 1) + 1, dtype=np.int32)
    n_multi = 0

    for j in range(num_faults):
        start = var_ptr[j]
        end = var_ptr[j + 1]
        pj = priors[j]
        pj2 = pj * pj
        for a in range(start, end):
            u = var_chks[a]
            for b in range(a + 1, end):
                v = var_chks[b]
                if u <= v:
                    d1, d2 = u, v
                else:
                    d1, d2 = v, u
                c_new = pair_counts[d1, d2] + 1
                pair_counts[d1, d2] = c_new
                pair_prob_sum[d1, d2] += pj
                pair_prob_sq_sum[d1, d2] += pj2
                if c_new == 2:
                    multi_d1[n_multi] = d1
                    multi_d2[n_multi] = d2
                    n_multi += 1

    total_cycles = 0
    weighted_c4 = 0.0
    for k in range(n_multi):
        d1 = multi_d1[k]
        d2 = multi_d2[k]
        c = int(pair_counts[d1, d2])
        total_cycles += (c * (c - 1)) // 2
        s1 = pair_prob_sum[d1, d2]
        s2 = pair_prob_sq_sum[d1, d2]
        weighted_c4 += 0.5 * (s1 * s1 - s2)

    for j in range(num_faults):
        start = var_ptr[j]
        end = var_ptr[j + 1]
        acc = 0
        for a in range(start, end):
            u = var_chks[a]
            for b in range(a + 1, end):
                v = var_chks[b]
                if u <= v:
                    d1, d2 = u, v
                else:
                    d1, d2 = v, u
                c = int(pair_counts[d1, d2])
                if c >= 2:
                    acc += c - 1
        edge_c4[j] = acc

    return edge_c4, total_cycles, weighted_c4


@njit(cache=True)
def _column_first_and_hashes_numba(
    num_det: int,
    var_ptr: np.ndarray,
    var_chks: np.ndarray,
    det_hashes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-column minimum detector index (num_det if empty) and 64-bit Zobrist hash."""
    n = var_ptr.shape[0] - 1
    first = np.full(n, num_det, dtype=np.int64)
    hashes = np.zeros(n, dtype=np.uint64)
    for j in range(n):
        s = var_ptr[j]
        e = var_ptr[j + 1]
        if s < e:
            min_d = var_chks[s]
            h = det_hashes[min_d]
            for idx in range(s + 1, e):
                d = var_chks[idx]
                if d < min_d:
                    min_d = d
                h ^= det_hashes[d]
            first[j] = min_d
            hashes[j] = h
    return first, hashes


@njit(cache=True)
def _xor3_nonzero_packed(mat: np.ndarray, a: int, b: int, c: int) -> bool:
    for w in range(mat.shape[1]):
        if (mat[a, w] ^ mat[b, w] ^ mat[c, w]) != np.uint64(0):
            return True
    return False


@njit(cache=True)
def _xor4_nonzero_packed(mat: np.ndarray, a: int, b: int, c: int, d: int) -> bool:
    for w in range(mat.shape[1]):
        if (mat[a, w] ^ mat[b, w] ^ mat[c, w] ^ mat[d, w]) != np.uint64(0):
            return True
    return False


@njit(cache=True)
def _first_set_bit_xor_packed(
    h_packed: np.ndarray, a: int, b: int, num_det: int
) -> int:
    """Return smallest detector index in supp(h_a XOR h_b), or num_det if zero."""
    n_words = h_packed.shape[1]
    for w in range(n_words):
        diff = h_packed[a, w] ^ h_packed[b, w]
        if diff != np.uint64(0):
            lowest = diff & (~diff + np.uint64(1))
            tz = popcount_uint64(lowest - np.uint64(1))
            bit_idx = (w << 6) + tz
            return bit_idx if bit_idx < num_det else num_det
    return num_det


@njit(cache=True)
def _zobrist_low_weight_logical_census_numba(
    h_cols_packed: np.ndarray,
    obs_cols_packed: np.ndarray,
    num_det: int,
    priors: np.ndarray,
    first: np.ndarray,
    hashes: np.ndarray,
    active_w4: np.ndarray,
) -> tuple[int, float, int, float]:
    """Exact bit-packed W3 census on all columns and W4 census on active_w4 columns.

    Exploits two exact invariants on columns sorted by minimum detector `first`:
      1. In any cancelling tuple, first[a] == first[b] (the global minimum detector cancels).
      2. For any cancelling quartet a < b < c < d, either:
         - Case A: first[c] == first[d] (both (a, b) and (c, d) are same-first pairs), or
         - Case B: first[c] < first[d], which forces first[c] == min(supp(h_a XOR h_b))
           and d >= first_end[first[c]], eliminating the O(N^2) second-pair scan.
    """
    n = priors.size
    if n < 3:
        return 0, 0.0, 0, 0.0

    # Contiguous ranges [first_start[f], first_end[f]) for each minimum detector f in 0..num_det
    first_start = np.zeros(num_det + 1, dtype=np.int32)
    first_end = np.zeros(num_det + 1, dtype=np.int32)
    cur_f = 0
    for j in range(n):
        fj = int(first[j])
        while cur_f < fj:
            first_end[cur_f] = j
            cur_f += 1
            first_start[cur_f] = j
    while cur_f <= num_det:
        first_end[cur_f] = n
        cur_f += 1
        if cur_f <= num_det:
            first_start[cur_f] = n

    counts = np.zeros(num_det + 1, dtype=np.int64)
    for j in range(n):
        if active_w4[j]:
            counts[first[j]] += 1
    pair_count = int(np.sum(counts * (counts - 1) // 2))

    def bucket_table(num_entries: int) -> tuple[np.ndarray, np.uint64]:
        if num_entries > 2**31 - 1:
            raise OverflowError("Too many entries for the census index. Reduce top_k_w4.")
        size = 1
        while size < 2 * max(num_entries, 1):
            size *= 2
        return np.full(size, -1, dtype=np.int32), np.uint64(size - 1)

    # Single-column Zobrist table (chains are in strictly descending index order)
    heads, mask = bucket_table(n)
    links = np.empty(n, dtype=np.int32)
    for j in range(n):
        bucket = hashes[j] & mask
        links[j] = heads[bucket]
        heads[bucket] = j

    pair_heads, pair_mask = bucket_table(pair_count)
    pairs = np.empty((pair_count, 3), dtype=np.int32)
    pair_idx = 0

    w3_count = 0
    w4_count = 0
    w3_prob = 0.0
    w4_prob = 0.0

    for a in range(n):
        fa = int(first[a])
        end_a = int(first_end[fa])
        ha = hashes[a]
        pa = priors[a]
        act_a = active_w4[a]

        for b in range(a + 1, end_a):
            target = ha ^ hashes[b]
            p_ab = pa * priors[b]

            # 1. Exact W3 lookup: c > b with h_c == h_a XOR h_b
            c = heads[target & mask]
            while c > b:
                if (
                    hashes[c] == target
                    and _xor3_nonzero_packed(obs_cols_packed, a, b, c)
                    and not _xor3_nonzero_packed(h_cols_packed, a, b, c)
                ):
                    w3_count += 1
                    w3_prob += p_ab * priors[c]
                c = links[c]

            if not (act_a and active_w4[b]):
                continue

            # 2. Exact W4 Case A (first[c] == first[d]):
            # Treat current (a, b) as the second pair (c', d') and match against earlier
            # active same-first pairs (a0, b0) already stored in pair_heads with b0 < a.
            p_bucket = target & pair_mask
            idx = pair_heads[p_bucket]
            while idx >= 0:
                a0 = pairs[idx, 0]
                b0 = pairs[idx, 1]
                idx = pairs[idx, 2]
                if (
                    b0 < a
                    and (hashes[a0] ^ hashes[b0]) == target
                    and _xor4_nonzero_packed(obs_cols_packed, a0, b0, a, b)
                    and not _xor4_nonzero_packed(h_cols_packed, a0, b0, a, b)
                ):
                    w4_count += 1
                    w4_prob += priors[a0] * priors[b0] * p_ab

            # Insert (a, b) into pair_heads for future Case-A pairs
            pairs[pair_idx, 0] = a
            pairs[pair_idx, 1] = b
            pairs[pair_idx, 2] = pair_heads[p_bucket]
            pair_heads[p_bucket] = pair_idx
            pair_idx += 1

            # 3. Exact W4 Case B (first[c] < first[d]):
            # Necessarily first[c] == f_ab = min(supp(h_a XOR h_b)) and d >= first_end[f_ab].
            f_ab = _first_set_bit_xor_packed(h_cols_packed, a, b, num_det)
            if f_ab < num_det:
                c_start = int(first_start[f_ab])
                if b + 1 > c_start:
                    c_start = b + 1
                c_end = int(first_end[f_ab])
                for c_col in range(c_start, c_end):
                    if not active_w4[c_col]:
                        continue
                    needed_d = target ^ hashes[c_col]
                    p_abc = p_ab * priors[c_col]
                    d_col = heads[needed_d & mask]
                    while d_col >= c_end:
                        if (
                            active_w4[d_col]
                            and hashes[d_col] == needed_d
                            and _xor4_nonzero_packed(obs_cols_packed, a, b, c_col, d_col)
                            and not _xor4_nonzero_packed(h_cols_packed, a, b, c_col, d_col)
                        ):
                            w4_count += 1
                            w4_prob += p_abc * priors[d_col]
                        d_col = links[d_col]

    return w3_count, w3_prob, w4_count, w4_prob


@dataclass
class DEMTopologicalReport:
    """Comprehensive analytical decoder-friendliness and fault-tolerance report for a DEM."""

    num_detectors: int
    num_faults: int
    circuit_depth: int
    total_4cycles: int
    weighted_4cycle_score: float
    max_edge_4cycle_degree: int
    mean_edge_4cycle_degree: float
    w1_logical_prob: float
    w2_ambiguity_prob: float
    w3_logical_count: int
    w3_logical_prob: float
    w4_logical_count: int
    w4_logical_prob: float
    estimated_low_weight_dem_distance: int | None
    composite_surrogate_cost: float
    w4_faults_considered: int = 0
    w4_truncated: bool = False


def analyze_dem_topology(
    dem_graph: DEMHypergraph,
    circuit_depth: int = 0,
    top_k_w4: int | None = None,
    zobrist_seed: int = 20261223,
) -> DEMTopologicalReport:
    """Count all W3 and W4 hazards in the merged DEM by default.

    An explicit top_k_w4 restricts only W4 to the highest-scoring columns.
    With no hazard found, distance 5 means at least 5 in the merged DEM;
    a truncated search instead returns None.
    """
    if top_k_w4 is not None and top_k_w4 < 0:
        raise ValueError("top_k_w4 must be nonnegative or None.")
    n = dem_graph.num_faults
    k4 = n if top_k_w4 is None else min(n, top_k_w4)
    active_w4 = np.ones(n, dtype=np.bool_)
    if k4 < n:
        # Preserve the prior and logical-flip weighting used for Stage 1 screening.
        scores = dem_graph.priors * np.where(dem_graph.obs_matrix.any(axis=0), 6.0, 1.0)
        active_w4[np.argsort(-scores, kind="stable")[k4:]] = False
    truncated = k4 < n and n >= 4

    cur_sig = (
        int(dem_graph.var_chks.size),
        int(dem_graph.var_chks.sum()) if dem_graph.var_chks.size > 0 else 0,
        float(dem_graph.priors.sum()) if dem_graph.priors.size > 0 else 0.0,
    )
    if dem_graph._cycle4_cache_sig == cur_sig:
        total_c4 = dem_graph.total_4cycles
        weighted_c4 = dem_graph.weighted_4cycle_score
    else:
        edge_c4, total_c4, weighted_c4 = _compute_cycle4_spectrum_numba(
            dem_graph.num_detectors,
            dem_graph.num_faults,
            dem_graph.var_ptr,
            dem_graph.var_chks,
            dem_graph.priors,
        )
        dem_graph.edge_cycle4_counts = edge_c4
        dem_graph.total_4cycles = int(total_c4)
        dem_graph.weighted_4cycle_score = float(weighted_c4)
        dem_graph._cycle4_cache_sig = cur_sig

    if n >= 3:
        rng = np.random.default_rng(zobrist_seed)
        det_hashes = rng.integers(
            1,
            np.iinfo(np.uint64).max,
            size=max(dem_graph.num_detectors, 1),
            dtype=np.uint64,
        )
        first, hashes = _column_first_and_hashes_numba(
            dem_graph.num_detectors,
            dem_graph.var_ptr,
            dem_graph.var_chks,
            det_hashes,
        )
        if np.any(first[1:] < first[:-1]):
            order = np.argsort(first, kind="stable")
            h_cols = np.ascontiguousarray(dem_graph.h_dem[:, order].T)
            obs_cols = np.ascontiguousarray(dem_graph.obs_matrix[:, order].T)
            priors_ord = dem_graph.priors[order]
            first_ord = first[order]
            hashes_ord = hashes[order]
            active_ord = active_w4[order]
        else:
            h_cols = np.ascontiguousarray(dem_graph.h_dem.T)
            obs_cols = np.ascontiguousarray(dem_graph.obs_matrix.T)
            priors_ord = dem_graph.priors
            first_ord = first
            hashes_ord = hashes
            active_ord = active_w4

        h_cols_packed = pack_bits_uint64(h_cols)
        obs_cols_packed = (
            pack_bits_uint64(obs_cols)
            if obs_cols.shape[1] > 0
            else np.zeros((n, 0), dtype=np.uint64)
        )
        w3_cnt, w3_p, w4_cnt, w4_p = _zobrist_low_weight_logical_census_numba(
            h_cols_packed,
            obs_cols_packed,
            dem_graph.num_detectors,
            priors_ord,
            first_ord,
            hashes_ord,
            active_ord,
        )
    else:
        w3_cnt, w3_p, w4_cnt, w4_p = 0, 0.0, 0, 0.0

    if dem_graph.undetected_logical_prob > 0:
        est_d = 1
    elif dem_graph.identical_syndrome_ambiguity_prob > 0:
        est_d = 2
    elif w3_cnt > 0:
        est_d = 3
    elif w4_cnt > 0:
        est_d = 4
    else:
        est_d = None if truncated else 5

    max_c4 = int(np.max(dem_graph.edge_cycle4_counts)) if dem_graph.num_faults > 0 else 0
    mean_c4 = float(np.mean(dem_graph.edge_cycle4_counts)) if dem_graph.num_faults > 0 else 0.0

    # Composite surrogate objective combining dominant physical logical error modes
    # and BP short-cycle trapping penalty (scaled onto comparable log/probability units):
    logical_hazard_prob = (
        1e3 * dem_graph.undetected_logical_prob
        + 1e2 * dem_graph.identical_syndrome_ambiguity_prob
        + 20.0 * w3_p
        + 5.0 * w4_p
    )
    cycle_penalty = 0.05 * weighted_c4 + 1e-7 * float(total_c4)
    depth_penalty = 1e-6 * float(circuit_depth)
    composite_cost = float(logical_hazard_prob + cycle_penalty + depth_penalty)

    return DEMTopologicalReport(
        num_detectors=dem_graph.num_detectors,
        num_faults=dem_graph.num_faults,
        circuit_depth=circuit_depth,
        total_4cycles=int(total_c4),
        weighted_4cycle_score=float(weighted_c4),
        max_edge_4cycle_degree=max_c4,
        mean_edge_4cycle_degree=mean_c4,
        w1_logical_prob=dem_graph.undetected_logical_prob,
        w2_ambiguity_prob=dem_graph.identical_syndrome_ambiguity_prob,
        w3_logical_count=int(w3_cnt),
        w3_logical_prob=float(w3_p),
        w4_logical_count=int(w4_cnt),
        w4_logical_prob=float(w4_p),
        estimated_low_weight_dem_distance=est_d,
        composite_surrogate_cost=composite_cost,
        w4_faults_considered=int(k4),
        w4_truncated=bool(truncated),
    )
