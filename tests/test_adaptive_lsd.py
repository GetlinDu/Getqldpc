"""Adaptive LSD can avoid elimination only when forced checks determine the outcome."""

import numpy as np
import pytest
import stim

from getqldpc import DEMHypergraph
from getqldpc.decoder import _peel_local_word, _solve_localized_clusters_numba
from getqldpc.gf2 import pack_bits_uint64


def test_peeling_checks_bit_63_and_contradiction_after_last_assignment():
    # The last row determines bit 63. The remaining bits resolve in reverse order.
    h = np.eye(64, dtype=np.uint8) ^ np.eye(64, k=1, dtype=np.uint8)
    target = np.zeros(64, dtype=np.uint8)
    target[-1] = 1
    assert _peel_local_word(pack_bits_uint64(h), target, 64) == (1, 2**64 - 1)
    # The first check becomes inconsistent only after the next two are processed.
    h = np.array([[1, 1], [1, 0], [0, 1]], dtype=np.uint8)
    assert _peel_local_word(pack_bits_uint64(h), np.array([1, 0, 0], np.uint8), 2)[0] == -1


def _inputs(faults, target, limit=256):
    dem = stim.DetectorErrorModel("\n".join(f"error(0.02) {entry}" for entry in faults))
    graph = DEMHypergraph.from_stim_dem(dem)
    return (
        np.asarray(target, dtype=np.uint8), np.zeros(graph.num_faults, dtype=np.uint8),
        graph.prior_llrs, graph.num_detectors, graph.num_faults, graph.chk_ptr, graph.chk_edges,
        graph.var_ptr, graph.var_chks, pack_bits_uint64(graph.h_dem), graph.prior_llrs,
        8, graph.num_faults, limit,
    ), graph


@pytest.mark.parametrize("limit", [256, 0])
def test_forced_checks_skip_unsolvable_then_unique_cluster_or_use_fallback(limit):
    # Starting at D1 forces D0 D1. That contradicts D0 until the next growth step.
    args, graph = _inputs(["D0", "D0 D1"], [0, 1], limit)
    ref = _solve_localized_clusters_numba(*args)
    fixed = np.zeros(4, dtype=np.int64)
    adaptive = np.zeros_like(fixed)
    for enabled, counters in [(False, fixed), (True, adaptive)]:
        estimate, sizes = _solve_localized_clusters_numba(*args, enabled, counters)
        np.testing.assert_array_equal(estimate, ref[0])
        np.testing.assert_array_equal(sizes, ref[1])
        np.testing.assert_array_equal((graph.h_dem @ estimate) & 1, args[0])
    assert fixed.tolist() == ([2, 3, 0, 0] if limit else [1, 1, 0, 1])
    assert adaptive.tolist() == ([0, 0, 2, 0] if limit else [0, 0, 1, 1])


@pytest.mark.parametrize("columns", [4, 65])
def test_ambiguous_and_multiword_clusters_keep_full_budget(columns):
    faults = ["D0 " + " ".join(f"D{k+1}" for k in range(7) if j & (1 << k))
              for j in range(columns)]
    args, graph = _inputs(faults, [1] + [0] * (columns - 1).bit_length())
    fixed, sizes = _solve_localized_clusters_numba(*args)
    stats = np.zeros(4, dtype=np.int64)
    actual, actual_sizes = _solve_localized_clusters_numba(*args, True, stats)
    np.testing.assert_array_equal(actual, fixed)
    np.testing.assert_array_equal(actual_sizes, sizes)
    np.testing.assert_array_equal((graph.h_dem @ actual) & 1, args[0])
    assert stats.tolist() == [1, columns, 0, 0]
