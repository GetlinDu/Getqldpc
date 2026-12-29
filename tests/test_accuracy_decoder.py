"""End-to-end checks of the accuracy preset, including a recorded fast BP failure."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import stim

from getqldpc import CoDesignedQLDPCDecoder, DEMHypergraph, ablation, make_accuracy_relay_lsd_config


@pytest.mark.archive
def test_fast_bp_review_changes_logic_but_preserves_syndrome_across_workers():
    archive = Path(__file__).resolve().parents[1] / "results" / "adaptive_v040"
    report = ablation._load_report(archive)
    with ablation._open_archive(archive, report) as data:
        graph, syn, truth = ablation._recorded_inputs(report, report["cells"][0], data)
    syndrome = syn[2881]
    expected = np.unpackbits(truth[2881], count=graph.num_observables)
    cfg = make_accuracy_relay_lsd_config()
    unchecked = CoDesignedQLDPCDecoder(graph, replace(cfg, review_candidates=False))
    before, original, stage, iters, _ = unchecked.decode_detailed(syndrome)
    assert stage == 0 and iters < 10 and np.any(before != expected)

    decoder = CoDesignedQLDPCDecoder(graph, cfg)
    # Cover both sides of the 64-shot block boundary and ordered zero-syndrome traces.
    batch = np.zeros((131, graph.num_detectors), np.uint8)
    ids = [0, 63, 64, 130]
    batch[ids] = syndrome
    try:
        pred, hard, new_stage, new_iters, _ = decoder.decode_detailed(syndrome)
        serial, trace = decoder.decode_batch(batch, trace=True)
        parallel, other = decoder.decode_batch(batch, workers=3, trace=True)
        plain, totals = decoder.decode_batch(batch, workers=2)
    finally:
        decoder.close()
    assert (new_stage, new_iters) == (stage, iters)
    for correction in (original, hard):
        np.testing.assert_array_equal((graph.h_dem @ correction) & 1, syndrome)
    np.testing.assert_array_equal((graph.obs_matrix @ hard) & 1, pred)
    np.testing.assert_array_equal(pred, expected)
    np.testing.assert_array_equal(serial[ids], np.tile(pred, (len(ids), 1)))
    np.testing.assert_array_equal(parallel, serial)
    np.testing.assert_array_equal(plain, serial)
    assert trace == other
    assert trace.review_changed == totals.review_changed == len(ids)
    assert trace.review_ambiguous == totals.review_ambiguous == len(ids)
    assert np.flatnonzero(trace.shot_review_changed).tolist() == ids
    assert trace.shot_review_changed == trace.shot_review_ambiguous
    assert totals.shot_review_changed == totals.shot_review_ambiguous == []


def test_revised_zero_prediction_replaces_nonzero_relay_output():
    # Regression from the pilot order. XORing the revised decision onto the
    # original one would silently retain the old bits here.
    _, graph = ablation._circuit(
        dict(code="bb_36", basis="Z", rounds=3, noise="si1000"),
        dict(p=.003, params=dict(tx=ablation.PILOT[0], tz=ablation.PILOT[1])),
    )
    syn = np.zeros(graph.num_detectors, dtype=np.uint8)
    syn[[6, 22, 39, 40, 83, 91, 98, 99, 101, 103, 106]] = 1
    cfg = make_accuracy_relay_lsd_config()
    dec = CoDesignedQLDPCDecoder(graph, cfg, seed=503000)
    reference = CoDesignedQLDPCDecoder(graph, replace(cfg, review_candidates=False), seed=503000)
    before = reference.decode_detailed(syn)[0]
    after, hard, stage, *_ = dec.decode_detailed(syn)
    batch, stats = dec.decode_batch(syn[None], trace=True)
    assert stage == 1 and before.any() and not after.any()
    assert stats.shot_review_changed == [True]
    np.testing.assert_array_equal(batch[0], after)
    np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syn)


def test_shortlist_accepts_reachable_target_and_falls_back_to_lsd_otherwise():
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel(
        "error(0.02) D0 L0\nerror(0.01) D1 L1"
    ))
    cfg = replace(make_accuracy_relay_lsd_config(), bp_max_iter=0, relay_legs=0, shortlist_size=1)
    decoder = CoDesignedQLDPCDecoder(graph, cfg)
    # The single selected column D0 can resolve only the second target.
    batch = np.array([[1, 1], [1, 0]], np.uint8)
    pred, stats = decoder.decode_batch(batch, trace=True)
    assert stats.shot_stages == [2, 2] and stats.shortlist_solved == 1
    assert stats.local_solves_skipped == 2
    np.testing.assert_array_equal(pred, batch)
    for row in batch:
        single, hard, *_ = decoder.decode_detailed(row)
        np.testing.assert_array_equal(single, row)
        np.testing.assert_array_equal((graph.h_dem @ hard) & 1, row)


def test_rebound_gate_ignores_flat_residual_but_keeps_rising_trigger():
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("""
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
    cfg = replace(make_accuracy_relay_lsd_config(), relay_legs=0, cycle4_window=1)
    unrestricted = replace(cfg, cycle4_rebound_only=False)
    batch = [[0, 1, 0, 0], [1, 0, 1, 0]]
    _, gated = CoDesignedQLDPCDecoder(graph, cfg).decode_batch(batch, trace=True)
    _, both = CoDesignedQLDPCDecoder(graph, unrestricted).decode_batch(batch, trace=True)
    assert gated.shot_damped_sweeps == [0, 1]
    assert both.shot_damped_sweeps == [1, 1]


@pytest.mark.parametrize("kwargs", [
    dict(shortlist_size=-1), dict(shortlist_size=1.5), dict(cycle4_window=0),
    dict(post_mode="global_osd", adaptive_lsd=False),
])
def test_invalid_accuracy_settings(kwargs):
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("error(0.02) D0 L0"))
    with pytest.raises(ValueError):
        CoDesignedQLDPCDecoder(graph, replace(make_accuracy_relay_lsd_config(), **kwargs))
