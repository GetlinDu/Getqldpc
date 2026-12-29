"""Optional batch diagnostics must match individual decoder exits."""

from dataclasses import replace

import numpy as np
import pytest
import stim

from getqldpc import CoDesignedQLDPCDecoder, DecoderConfig, DEMHypergraph


@pytest.mark.parametrize("workers", [1, 3])
def test_trace_preserves_shot_order_across_blocks(workers: int) -> None:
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
    config = DecoderConfig(bp_max_iter=1, relay_legs=1, relay_iter_per_leg=2)
    decoder = CoDesignedQLDPCDecoder(graph, config)
    batch = np.random.default_rng(41).integers(0, 2, (139, 10), dtype=np.uint8)[:, ::2]
    batch[[0, 63, 64, 128]] = 0
    expected = [decoder.decode_detailed(s) for s in batch]
    try:
        pred, stats = decoder.decode_batch(batch, workers=workers, trace=True)
        plain_pred, plain_stats = decoder.decode_batch(batch, workers=workers)
    finally:
        decoder.close()

    np.testing.assert_array_equal(pred, [item[0] for item in expected])
    assert stats.shot_stages == [item[2] for item in expected]
    assert stats.shot_iterations == [item[3] for item in expected]
    assert set(stats.shot_stages) == {0, 1, 2}
    assert sum(stats.shot_iterations) == stats.total_bp_iterations
    np.testing.assert_array_equal(plain_pred, pred)
    assert plain_stats == replace(stats, shot_stages=[], shot_iterations=[])


@pytest.mark.parametrize("shots,has_faults", [(0, True), (1, True), (130, False)])
def test_trace_short_and_fault_free_batches(shots: int, has_faults: bool) -> None:
    spec = "error(0.01) D0 L0" if has_faults else "detector D0\nlogical_observable L0"
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel(spec))
    decoder = CoDesignedQLDPCDecoder(graph)
    batch = np.full((shots, 1), int(has_faults), dtype=np.uint8)
    pred, stats = decoder.decode_batch(batch, trace=True)
    assert pred.shape == (shots, 1)
    expected = [decoder.decode_detailed(s) for s in batch]
    assert stats.shot_stages == [item[2] for item in expected]
    assert stats.shot_iterations == [item[3] for item in expected]
