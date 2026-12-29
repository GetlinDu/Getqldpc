"""Causality, open boundaries and final syndrome consistency of the window decoder."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from getqldpc.ablation import ARCHIVED
from getqldpc.codes import AVAILABLE_PRESETS
from getqldpc.decoder import CoDesignedQLDPCDecoder, make_memory_relay_lsd_config
from getqldpc.dem_analysis import DEMHypergraph
from getqldpc.encoding import NoiseModelConfig, build_bb_algebraic_schedule, compile_projective_encoding_circuit
from getqldpc.window import SlidingWindowDecoder, projective_round_sizes


def graph_from(text):
    return DEMHypergraph.from_stim_dem(stim.DetectorErrorModel(text))


def test_causal_prefix_carries_crossing_faults_and_never_commits_lookahead():
    graph = graph_from("""
        error(0.1) D0 D1 L0
        error(0.1) D1 D2 L1
        error(0.1) D2 D3 L0
        error(0.1) D3 D4 L1
        error(0.1) D4 L2
    """)
    plan = SlidingWindowDecoder(graph, (1,) * 5, window_size=2, commit_size=1)
    assert plan.num_windows == 4 and plan.max_window_detectors == 2
    # D0 forces column 0. The remaining D1 forces a provisional D1-D2,
    # which must be reconsidered with D2 available in the next window.
    for tail in ([0, 1, 1], [1, 0, 0]):
        stream = plan.stream()
        assert stream.push([1]) is None
        first = stream.push([0])
        assert (first.start_block, first.stop_block, first.observed_blocks) == (0, 1, 2)
        np.testing.assert_array_equal(first.fault_ids, [0])
        np.testing.assert_array_equal(first.frame, [1, 0, 0])
        events = [first]
        for bit in tail:
            event = stream.push([bit])
            if event is not None:
                events.append(event)
        events.append(stream.flush())
        np.testing.assert_array_equal(events[1].fault_ids, [1])
        np.testing.assert_array_equal(first.frame, [1, 0, 0])
        assert [(e.start_block, e.stop_block) for e in events] == [(0, 1), (1, 2), (2, 3), (3, 5)]
        active = np.concatenate([e.fault_ids for e in events])
        assert len(active) == len(set(active))
        np.testing.assert_array_equal(graph.h_dem[:, active].sum(axis=1) % 2, [1, 0, *tail])
        np.testing.assert_array_equal(graph.obs_matrix[:, active].sum(axis=1) % 2, stream.frame)


def test_projected_columns_merge_only_in_lookahead():
    graph = graph_from("error(0.1) D0\nerror(0.2) D1 L0\nerror(0.3) D1 D2 L1")
    plan = SlidingWindowDecoder(graph, np.ones(3, np.uint64), window_size=np.uint64(2), commit_size=1)
    np.testing.assert_allclose(plan._windows[0].decoder.dem.priors, [.1, .2 + .3 - 2 * .2 * .3])
    for last in (0, 1):
        frame, hard = plan.decode_detailed([0, 1, last])
        np.testing.assert_array_equal(hard, [0, 1 - last, last])
        np.testing.assert_array_equal(frame, [1 - last, last])


def test_valid_global_syndrome_can_have_infeasible_suffix_after_commit():
    graph = graph_from("error(0.2) D0\nerror(0.001) D0 D1\nerror(0.2) D1 D2")
    syndrome = np.array([1, 1, 0], dtype=np.uint8)
    _, hard, *_ = CoDesignedQLDPCDecoder(graph).decode_detailed(syndrome)
    np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syndrome)
    stream = SlidingWindowDecoder(graph, (1, 1, 1), window_size=2, commit_size=1).stream()
    stream.push([1])
    # D0 and the open D1 projection are more probable than the joint D0 D1
    # fault. Once D0 is committed, the only remaining fault toggles D1 and D2.
    np.testing.assert_array_equal(stream.push([1]).fault_ids, [0])
    stream.push([0])
    with pytest.raises(ValueError, match="Unsatisfied syndrome"):
        stream.flush()


def test_window_validation_and_impossible_syndromes():
    graph = graph_from("error(0.1) D0 D2")
    # A manually constructed DEM can store detector incidence in either order.
    graph.var_chks[:] = [2, 0]
    graph.chk_msg_idx[:] = [1, 0]
    with pytest.raises(ValueError, match="overlap"):
        SlidingWindowDecoder(graph, (1,) * 3, window_size=2, commit_size=1)
    np.testing.assert_array_equal(graph.var_chks, [2, 0])
    with pytest.raises(ValueError, match="round_sizes"):
        SlidingWindowDecoder(graph, (1, 1))
    with pytest.raises(ValueError, match="commit_size"):
        SlidingWindowDecoder(graph, (1,) * 3, window_size=2, commit_size=2)
    empty = graph_from("detector D2")
    plan = SlidingWindowDecoder(empty, (1,) * 3, window_size=2, commit_size=1)
    with pytest.raises(ValueError, match="Unsatisfied syndrome"):
        plan.decode_detailed([0, 0, 1])
    failed = plan.stream()
    failed.push([1])
    with pytest.raises(ValueError, match="Unsatisfied syndrome"):
        failed.push([0])
    with pytest.raises(ValueError, match="failed stream"):
        failed.push([0])
    stream = plan.stream()
    with pytest.raises(ValueError, match="before receiving"):
        stream.flush()
    for bad in ([2], [0, 1]):
        with pytest.raises(ValueError, match="binary block"):
            stream.push(bad)
    for _ in range(3):
        stream.push([0])
    assert stream.flush().fault_ids.size == 0
    with pytest.raises(ValueError, match="already"):
        stream.flush()
    with pytest.raises(ValueError, match="already"):
        stream.push([0])
    assert plan.decode_batch(np.zeros((0, 3), dtype=np.uint8)).shape == (0, 0)


def test_projective_counts_for_unequal_check_counts():
    code = SimpleNamespace(hx=np.empty((2, 5)), hz=np.empty((3, 5)))
    assert projective_round_sizes(code, np.uint64(3), "X") == (2, 5, 5, 2)
    assert projective_round_sizes(code, 3, "Z") == (3, 5, 5, 3)
    assert projective_round_sizes(code, 1) == (3, 3)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_bb36_stream_batch_and_full_width_equivalence(basis):
    code = AVAILABLE_PRESETS["bb_36"]()
    schedule = build_bb_algebraic_schedule(code, *ARCHIVED)
    circuit = compile_projective_encoding_circuit(
        code, schedule, rounds=6, basis=basis, noise=NoiseModelConfig(p=.003, model="si1000"),
    )
    sizes = projective_round_sizes(code, 6, basis)
    coords = circuit.get_detector_coordinates()
    types = [int(coords[i][2]) for i in range(circuit.num_detectors)]
    boundary = [int(basis == "Z")] * sizes[0]
    assert types == boundary + ([0] * len(code.hx) + [1] * len(code.hz)) * 5 + boundary
    graph = DEMHypergraph.from_stim_dem(circuit.detector_error_model(approximate_disjoint_errors=True))
    config = make_memory_relay_lsd_config(distance=code.nominal_distance)
    direct = CoDesignedQLDPCDecoder(graph, config, seed=29)
    full = SlidingWindowDecoder(graph, sizes, config, window_size=len(sizes), seed=29)
    sliding = SlidingWindowDecoder(graph, sizes, config, window_size=4, commit_size=2, seed=29)
    shots = circuit.compile_detector_sampler(seed=35).sample(6)
    original = shots.copy()
    assert full.num_windows == 1 and sliding.num_windows == 3
    assert sliding.max_window_detectors < graph.num_detectors
    expected = []
    for syn in shots:
        obs, hard = direct.decode_detailed(syn)[:2]
        full_obs, full_hard = full.decode_detailed(syn)
        np.testing.assert_array_equal(full_obs, obs)
        np.testing.assert_array_equal(full_hard, hard)
        obs, hard = sliding.decode_detailed(syn)
        np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syn)
        np.testing.assert_array_equal((graph.obs_matrix @ hard) & 1, obs)
        expected.append(obs)
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = np.vstack(list(pool.map(sliding.decode_batch, np.array_split(shots, 2))))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(shots, original)
    sliding.close()
    full.close()
    direct.close()
