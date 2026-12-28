"""Regression tests for low-weight logical faults in merged detector error models."""

from itertools import combinations

import numpy as np
import pytest
import stim

from getqldpc.codes import preset_bb_36_4_6
from getqldpc.dem_analysis import DEMHypergraph, analyze_dem_topology
from getqldpc.encoding import (
    NoiseModelConfig,
    build_bb_algebraic_schedule,
    build_naive_baseline_schedule,
    compile_projective_encoding_circuit,
)


def _graph(*faults: str) -> DEMHypergraph:
    dem = stim.DetectorErrorModel("\n".join(f"error(0.01) {f}" for f in faults))
    return DEMHypergraph.from_stim_dem(dem)


def test_four_faults_counted_once_and_truncation_is_explicit() -> None:
    graph = _graph("D0", "D1 L0", "D2", "D0 D1 D2")
    full = analyze_dem_topology(graph)
    assert full.w4_logical_count == 1
    assert full.w4_logical_prob == pytest.approx(1e-8)
    assert full.estimated_low_weight_dem_distance == 4
    assert full.w4_faults_considered == 4 and not full.w4_truncated

    partial = analyze_dem_topology(graph, top_k_w4=3)
    assert partial.w4_logical_count == 0
    assert partial.w4_faults_considered == 3 and partial.w4_truncated
    assert partial.estimated_low_weight_dem_distance is None


def test_census_accepts_noncanonical_column_order() -> None:
    graph = _graph("D0", "D1 L0", "D2", "D0 D1 D2")
    # Supply the same incidence data with the three-detector column last.
    order = [0, 2, 3, 1]
    graph.h_dem = graph.h_dem[:, order].copy()
    graph.obs_matrix = graph.obs_matrix[:, order].copy()
    graph.edge_cycle4_counts = graph.edge_cycle4_counts[order]
    graph.var_ptr = np.array([0, 1, 2, 3, 6])
    graph.var_chks = np.array([0, 1, 2, 0, 1, 2])
    graph.chk_edges = np.array([0, 3, 1, 3, 2, 3])
    graph.chk_msg_idx = np.array([0, 3, 1, 4, 2, 5])
    assert analyze_dem_topology(graph).w4_logical_count == 1


def test_census_matches_brute_force_across_seeds_and_observable_words() -> None:
    graph = _graph("D0", "D1 L64", "D2", "D0 D1 D2", "D0 D1", "D1 D2 L2", "D0 D2")
    graph.priors[:] = np.linspace(0.001, 0.02, graph.num_faults)
    for weight in (3, 4):
        expected = [
            np.prod(graph.priors[list(cols)])
            for cols in combinations(range(graph.num_faults), weight)
            if not np.any(np.bitwise_xor.reduce(graph.h_dem[:, cols], axis=1))
            and np.any(np.bitwise_xor.reduce(graph.obs_matrix[:, cols], axis=1))
        ]
        for seed in (1, 2, 20261223):
            report = analyze_dem_topology(graph, zobrist_seed=seed)
            assert getattr(report, f"w{weight}_logical_count") == len(expected)
            assert getattr(report, f"w{weight}_logical_prob") == pytest.approx(sum(expected))


def test_w4_does_not_cut_off_large_groups_of_equal_syndromes() -> None:
    # Each of 50 pairs cancels to D100. Only the first pair flips L0.
    faults = [f"D{i}" + (" L0" if i == 0 else "") for i in range(50)]
    graph = _graph(*faults, *(f"D{i} D100" for i in range(50)))
    report = analyze_dem_topology(graph)
    assert report.w4_logical_count == 49
    assert report.w4_logical_prob == pytest.approx(49e-8)


def test_bb36_full_census_baseline_and_published_schedule() -> None:
    code = preset_bb_36_4_6()
    baseline = build_naive_baseline_schedule(code)
    optimized = build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
    for schedule, expected in ((baseline, 1512), (optimized, 0)):
        circuit = compile_projective_encoding_circuit(
            code, schedule, rounds=3, basis="Z", noise=NoiseModelConfig(p=0.00175)
        )
        graph = DEMHypergraph.from_stim_dem(
            circuit.detector_error_model(approximate_disjoint_errors=True)
        )
        report = analyze_dem_topology(graph)
        assert report.w3_logical_count == 0
        assert report.w4_logical_count == expected
        assert report.w4_faults_considered == graph.num_faults
        assert not report.w4_truncated
