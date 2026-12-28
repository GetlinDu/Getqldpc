"""Check batched decoding against individual shots and known logical flips."""

from typing import Literal

import numpy as np
import pytest
import stim

import getqldpc.decoder as decoder_module
from getqldpc import (
    CoDesignedQLDPCDecoder,
    DecoderConfig,
    DEMHypergraph,
    NoiseModelConfig,
    compile_projective_encoding_circuit,
    make_codesigned_relay_lsd_config,
)
from getqldpc.codes import preset_bb_36_4_6
from getqldpc.encoding import build_bb_algebraic_schedule, get_universal_bb_depth7_schedules


@pytest.mark.parametrize(
    "schedule,post_mode", [("serial", "localized_cluster"), ("parallel", "global_osd")]
)
@pytest.mark.parametrize("force_post", [False, True])
def test_batch_matches_individual_shots(
    schedule: Literal["serial", "parallel"],
    post_mode: Literal["localized_cluster", "global_osd"],
    force_post: bool,
) -> None:
    # Singleton faults make every five-bit syndrome achievable.
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("""
        error(0.01) D0
        error(0.02) D1
        error(0.01) D2 L0
        error(0.03) D3
        error(0.02) D4 L1
        error(0.01) D0 D1 L0
        error(0.02) D1 D2
        error(0.01) D2 D3 L1
        error(0.01) D3 D4
        error(0.03) D0 D4
    """))
    config = DecoderConfig(
        bp_schedule=schedule,
        post_mode=post_mode,
        bp_max_iter=0 if force_post else 1,
        relay_legs=0 if force_post else 1,
        relay_iter_per_leg=2,
    )
    decoder = CoDesignedQLDPCDecoder(graph, config)
    # Strided input with zero syndromes on both sides of a batch boundary.
    rng = np.random.default_rng(41)
    syndromes = rng.integers(0, 2, (139, 2 * graph.num_detectors), dtype=np.uint8)[:, ::2]
    syndromes[[0, 63, 64, 128]] = 0
    expected = [decoder.decode_detailed(s) for s in syndromes]
    predictions, stats = decoder.decode_batch(syndromes)

    np.testing.assert_array_equal(predictions, [shot[0] for shot in expected])
    stages = [shot[2] for shot in expected]
    assert stats.num_shots == len(syndromes)
    assert stats.bp_leg0_converged == stages.count(0)
    assert stats.relay_converged == stages.count(1)
    assert stats.post_invocations == stages.count(2)
    assert stats.total_bp_iterations == sum(shot[3] for shot in expected)
    assert stats.cluster_sizes == [size for shot in expected for size in shot[4]]
    assert stats.shot_max_cluster_sizes == [max(shot[4], default=0) for shot in expected]
    assert stats.num_clusters_total == len(stats.cluster_sizes)
    if force_post:
        assert stats.post_invocations == np.count_nonzero(syndromes.any(axis=1)) > 64
    else:
        assert set(stages) == {0, 1, 2}

    parallel_predictions, parallel_stats = decoder.decode_batch(syndromes, workers=2)
    np.testing.assert_array_equal(parallel_predictions, predictions)
    assert parallel_stats == stats
    with pytest.raises(ValueError):
        decoder.decode_batch(syndromes, workers=0)
    with pytest.raises(ValueError, match="shape"):
        decoder.decode_batch(syndromes[:, :-1])

    empty, empty_stats = decoder.decode_batch(syndromes[:0])
    assert empty.shape == (0, graph.num_observables)
    assert empty_stats.num_shots == empty_stats.post_invocations == 0
    assert empty_stats.shot_max_cluster_sizes == []


def test_blocks_retain_posteriors_only_for_unconverged_shots(monkeypatch) -> None:
    # Check the memory bound without machine-specific timing or RSS thresholds.
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("error(0.02) D0 L0"))
    decoder = CoDesignedQLDPCDecoder(graph, DecoderConfig(bp_max_iter=0, relay_legs=0))
    syndromes = np.zeros((193, 1), dtype=np.uint8)
    syndromes[[63, 64, 192]] = 1
    decode = decoder_module._run_relay_bp_batch_numba
    blocks = []

    def record(batch, *args):
        result = decode(batch, *args)
        pending = result[3]
        blocks.append((len(batch), [idx for idx, _ in pending]))
        return result

    monkeypatch.setattr(decoder_module, "_run_relay_bp_batch_numba", record)
    predictions, stats = decoder.decode_batch(syndromes)
    assert blocks == [(64, [63]), (64, [0]), (64, []), (1, [0])]
    assert stats.post_invocations == 3
    np.testing.assert_array_equal(predictions, syndromes)


def test_no_faults_and_zero_syndromes_need_no_elimination() -> None:
    for spec in ("detector D0\nlogical_observable L0", "error(0.01) D0 L0"):
        graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel(spec))
        decoder = CoDesignedQLDPCDecoder(graph)
        predictions, stats = decoder.decode_batch(np.zeros((129, 1), np.uint8), workers=2)
        assert predictions.shape == (129, 1) and not predictions.any()
        assert stats.post_invocations == stats.total_bp_iterations == 0
        assert stats.shot_max_cluster_sizes == [0] * 129


def test_custom_layer_order_and_single_shot_shape() -> None:
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("""
        error(0.02) D0 L0
        error(0.03) D0 D1
        error(0.04) D0 D2
    """))
    decoder = CoDesignedQLDPCDecoder(graph)
    # The widest check now runs first. Its scratch space must still fit all edges.
    decoder.chk_order = decoder.chk_order[::-1].copy()
    predicted, _ = decoder.decode_batch(graph.h_dem.T)
    np.testing.assert_array_equal(predicted, graph.obs_matrix.T)
    for syndrome, expected in zip(graph.h_dem.T, graph.obs_matrix.T):
        np.testing.assert_array_equal(decoder.decode_detailed(syndrome)[0], expected)
    for shape in [(2,), (4,), (1, 3)]:
        with pytest.raises(ValueError, match="shape"):
            decoder.decode_detailed(np.zeros(shape, dtype=np.uint8))


def test_relay_batch_predicts_every_bb36_single_fault() -> None:
    code = preset_bb_36_4_6()
    schedule = build_bb_algebraic_schedule(code, *get_universal_bb_depth7_schedules()[10])
    circuit = compile_projective_encoding_circuit(
        code, schedule, rounds=2, noise=NoiseModelConfig(p=0.0025)
    )
    graph = DEMHypergraph.from_stim_dem(
        circuit.detector_error_model(approximate_disjoint_errors=True)
    )
    decoder = CoDesignedQLDPCDecoder(graph, make_codesigned_relay_lsd_config(), seed=11)
    predictions, _ = decoder.decode_batch(graph.h_dem.T)
    np.testing.assert_array_equal(predictions, graph.obs_matrix.T)
