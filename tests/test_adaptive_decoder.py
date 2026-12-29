"""Regression cases for residual feedback and advisory BP risk screening."""

from dataclasses import replace

import numpy as np
import pytest
import stim

from getqldpc import (
    CoDesignedQLDPCDecoder,
    DEMHypergraph,
    make_adaptive_relay_lsd_config,
    make_codesigned_relay_lsd_config,
)
from getqldpc.decoder import _bp_risk


@pytest.fixture(scope="module")
def graph():
    # Singletons make all 16 syndromes reachable. The triple shares two
    # checks with each of D0 D1 and D1 D2, creating two four-cycles.
    return DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("""
        error(0.031) D0
        error(0.021) D1 L0
        error(0.065) D0 D1
        error(0.032) D2
        error(0.046) D1 D2
        error(0.020) D0 D1 D2
        error(0.074) D3
        error(0.091) D0 D3
        error(0.073) D2 D3
    """))


@pytest.mark.parametrize("window", [1, 3])
@pytest.mark.parametrize("beta", [0.0, 0.06])
def test_stalled_legs_hand_off_after_three_windows(graph, window, beta):
    cfg = make_adaptive_relay_lsd_config(cycle4_window=window, cycle4_damping=beta)
    decoder = CoDesignedQLDPCDecoder(graph, replace(cfg, relay_legs=1), seed=2026)
    _, t = decoder.decode_batch([[0, 1, 0, 0]], trace=True)
    # Each leg establishes a reference, stalls, then hands off. A positive
    # damping coefficient changes the gain only on the next sweep after a stall.
    assert t.shortened_legs == 2
    assert t.shot_stages == [2] and t.shot_iterations == [2 * 3 * window]
    assert t.shot_damped_sweeps == [2 if beta else 0]
    assert t.shot_bp_risk == [False]


def test_progress_after_pulse_resets_stall_and_zero_shot_skips_feedback(graph):
    cfg = make_adaptive_relay_lsd_config(cycle4_window=1, cycle4_damping=0.06)
    batch = np.array([[0, 1, 0, 1], [0, 0, 0, 0]], dtype=np.uint8)
    _, t = CoDesignedQLDPCDecoder(graph, cfg).decode_batch(batch, trace=True)
    # Residual weights 2, 2, 1, 2, 0. Improvement at sweep 3 allows a
    # second pulse, rather than a premature switch to Relay.
    assert t.shot_stages == [0, 0] and t.shot_iterations == [5, 0]
    assert t.shot_damped_sweeps == [2, 0] and t.shortened_legs == 0
    assert t.shot_bp_risk[1] is False
    no_pulse = replace(cfg, cycle4_damping=0.0)
    assert CoDesignedQLDPCDecoder(graph, no_pulse).decode_detailed(batch[0])[3] == 4


def test_bp_risk_uses_only_exit_state_and_prior_cost():
    hard = np.array([1, 0, 1], np.uint8)
    prior = np.array([1.5, 20.0, 2.5])
    assert not _bp_risk(hard, prior, 0, 9, 10, 4.0)
    assert _bp_risk(hard, prior, 0, 10, 10, 4.0)
    assert _bp_risk(hard, prior, 1, 3, 10, 4.0)
    assert not _bp_risk(hard, prior, 1, 30, 10, 4.1)
    assert not _bp_risk(hard, prior, 2, 64, 10, 4.0)


def test_adaptive_batch_matches_individual_and_screening_is_advisory(graph):
    cfg = make_adaptive_relay_lsd_config(cycle4_window=1, bp_risk_threshold=2)
    cfg.relay_legs = 1
    decoder = CoDesignedQLDPCDecoder(graph, cfg)
    batch = ((np.arange(137)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    try:
        pred, traced = decoder.decode_batch(batch, trace=True)
        parallel, threaded = decoder.decode_batch(batch, workers=3, trace=True)
        plain, totals = decoder.decode_batch(batch)
        singles = [decoder.decode_detailed(row) for row in batch]
    finally:
        decoder.close()

    assert set(traced.shot_stages) == {0, 1, 2}
    np.testing.assert_array_equal(pred, [r[0] for r in singles])
    assert traced.shot_stages == [r[2] for r in singles]
    assert traced.shot_iterations == [r[3] for r in singles]
    assert traced.damped_sweeps == sum(traced.shot_damped_sweeps) > 0
    assert traced.bp_risk_count == sum(traced.shot_bp_risk) > 0
    np.testing.assert_array_equal(parallel, pred)
    assert threaded == traced
    np.testing.assert_array_equal(plain, pred)
    assert totals == replace(traced, shot_stages=[], shot_iterations=[],
                             shot_damped_sweeps=[], shot_bp_risk=[])

    unchecked = CoDesignedQLDPCDecoder(graph, replace(cfg, bp_risk_threshold=0))
    other, stats = unchecked.decode_batch(batch, trace=True)
    np.testing.assert_array_equal(other, pred)
    assert stats == replace(traced, shot_bp_risk=[], bp_risk_count=0)


def test_disabled_features_restore_static_preset(graph):
    cfg = make_adaptive_relay_lsd_config(
        cycle4_window=0, cycle4_damping=0.12, bp_risk_threshold=0, adaptive_lsd=False
    )
    assert cfg == make_codesigned_relay_lsd_config(0.85, 0.20, 0.12)
    _, t = CoDesignedQLDPCDecoder(graph, cfg).decode_batch([[0, 1, 0, 0]], trace=True)
    assert t.shot_damped_sweeps == t.shot_bp_risk == []
    assert t.shortened_legs == t.damped_sweeps == t.bp_risk_count == 0


@pytest.mark.parametrize("field,value", [
    ("cycle4_window", -1), ("cycle4_window", 1.5), ("cycle4_damping", np.nan),
    ("bp_risk_threshold", -1), ("bp_schedule", "parallel"), ("post_mode", "global_osd"),
])
def test_invalid_adaptive_settings(graph, field, value):
    with pytest.raises(ValueError):
        CoDesignedQLDPCDecoder(graph, replace(make_adaptive_relay_lsd_config(), **{field: value}))
