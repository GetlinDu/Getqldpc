"""Sparse residuals and localized cluster growth must preserve v0.1.1 decisions."""

import numpy as np
import pytest
import stim

from getqldpc.decoder import (
    CoDesignedQLDPCDecoder,
    _osd_cs_solve_submatrix,
    _residual_syndrome,
    _select_frontier,
    make_codesigned_relay_lsd_config,
)
from getqldpc.dem_analysis import DEMHypergraph


def test_osd_sweep_reads_noncontiguous_columns_across_packed_words() -> None:
    # The best pair straddles a 64-bit word boundary. A single flipped column
    # in the third word is the best choice if the pair sweep is disabled.
    h = np.zeros((3, 130), dtype=np.uint8)
    h[:, :3] = np.eye(3, dtype=np.uint8)
    h[:, 63], h[:, 64], h[:, 129] = [1, 1, 0], [0, 0, 1], [1, 1, 1]
    scores = np.arange(130, dtype=np.float64) + 10
    scores[[0, 1, 2, 63, 64, 129]] = np.arange(6)
    costs = np.full(130, 10.0)
    costs[[63, 64, 129]] = [1, 1, 3]
    for order, expected in [(0, [0, 1, 2]), (1, [129]), (2, [63, 64])]:
        result, ok = _osd_cs_solve_submatrix(h, np.ones(3, dtype=np.uint8), scores, costs, order)
        assert ok and np.flatnonzero(result).tolist() == expected


def test_sparse_residual_matches_dense_parity_without_modifying_inputs() -> None:
    rng = np.random.default_rng(700)
    h = rng.integers(0, 2, (23, 600), dtype=np.uint8)
    var_ptr = np.r_[0, h.sum(axis=0, dtype=np.int64).cumsum()]
    var_chks = np.nonzero(h.T)[1].copy()
    syndrome = rng.integers(0, 2, h.shape[0], dtype=np.uint8)
    original = syndrome.copy()
    for weight in (0, 1, 40, 600):
        hard = np.zeros(h.shape[1], dtype=np.uint8)
        hard[rng.choice(h.shape[1], weight, replace=False)] = 1
        expected = syndrome ^ ((h.astype(np.int32) @ hard) & 1)
        actual = _residual_syndrome(syndrome, hard, var_ptr, var_chks)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(syndrome, original)


def test_frontier_preserves_tie_order_at_selection_boundary() -> None:
    rng = np.random.default_rng(223)
    frontier = rng.permutation(180)[:72]
    scores = rng.normal(size=180)
    for posterior in (scores, scores.round(), np.zeros_like(scores)):
        reference = sorted(set(frontier.tolist()), key=lambda v: float(posterior[v]))
        for count in (1, 4, 21, 72, 90):
            assert _select_frontier(frontier, posterior, count) == reference[:count]


@pytest.mark.parametrize(
    "scores,active,cluster_sizes",
    [
        ([8, 2, 9, 7, 1, 0, 6, 3, 8, 9], [1, 3, 4, 5, 9], [4, 3]),
        ([0] * 10, [0, 5, 9], [1, 3, 3]),
    ],
)
def test_local_cluster_merges_match_v011(scores, active, cluster_sizes) -> None:
    # Two disconnected components, with competing faults on the first component.
    faults = ["D0", "D0 D1 L0", "D1", "D1 D2", "D2", "D2 D3", "D3", "D4", "D4 D5", "D5"]
    dem = stim.DetectorErrorModel("\n".join(f"error(0.01) {f}" for f in faults))
    graph = DEMHypergraph.from_stim_dem(dem)
    cfg = make_codesigned_relay_lsd_config()
    cfg.cluster_growth_step = 1
    decoder = CoDesignedQLDPCDecoder(graph, cfg)
    syndrome = np.array([1, 0, 1, 1, 0, 1], dtype=np.uint8)
    hard = np.zeros(graph.num_faults, dtype=np.uint8)
    hard[4] = 1
    estimate, sizes = decoder._solve_localized_clusters(
        syndrome, hard, np.array(scores, dtype=np.float64)
    )
    np.testing.assert_array_equal((graph.h_dem @ estimate) & 1, syndrome)
    assert np.flatnonzero(estimate).tolist() == active
    assert sizes == cluster_sizes
