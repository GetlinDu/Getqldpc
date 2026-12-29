"""Distance-conditioned risk, reranking bounds and traces across worker blocks."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.special import expit, logit

from getqldpc import (
    CoDesignedQLDPCDecoder, DEMHypergraph, ablation, make_memory_relay_lsd_config,
)
from getqldpc.gf2 import pack_bits_uint64
from getqldpc.transfer import (
    MEMORY_COEFFICIENTS, _solve_transfer, assignment_count, memory_map, memory_risk, pivot_basis,
)

ARCHIVE = Path(__file__).resolve().parents[1] / "results/memory_v100"


@pytest.mark.archive
@pytest.mark.parametrize("distance,rows", [(6, 108), (6, 432), (10, 900), (12, 1728)])
def test_frozen_probabilities_use_fault_count_and_detector_count(distance, rows):
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    weights = fit["fits"][str(distance)]["coefficients"]
    assert weights == list(MEMORY_COEFFICIENTS[distance])
    prior = np.full(rows * 10, .001)
    factors = memory_map(distance, prior, rows)
    for raw, old in [(0., .12), (.2, .34), (1., 1.)]:
        x = [1., *logit(np.clip([old, raw], 1e-6, 1. - 1e-6)), np.log(.01), np.log(rows / 108.)]
        assert memory_risk(raw, old, factors) == pytest.approx(expit(np.dot(x, weights)), abs=1e-14)


@pytest.mark.parametrize("distance", [0, -1, 4, 6.5, "12", None])
def test_memory_factory_rejects_unknown_distances(distance):
    with pytest.raises(ValueError, match="distance"):
        make_memory_relay_lsd_config(distance=distance)


def test_config_validation_and_empty_graph_trace():
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("detector D0"))
    cfg = make_memory_relay_lsd_config(distance=6)
    with pytest.raises(ValueError, match="balanced"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, transfer_strategy="prior"))
    with pytest.raises(ValueError, match="distance"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, memory_distance=8))
    dec = CoDesignedQLDPCDecoder(graph, cfg)
    try:
        _, trace = dec.decode_batch(np.zeros((5, 1)), trace=True)
        assert trace.memory_retries == 0 and trace.shot_memory_retries == [0] * 5
    finally:
        dec.close()


@pytest.mark.parametrize("expected,retries", [(1., 2), (4., 1)])
def test_infeasible_probe_recovers_and_accounts_for_each_pass(expected, retries):
    h = np.zeros((2, 400), np.uint8)
    h[0, :-1] = h[1, -1] = 1
    prior = np.full(400, 4.)
    basis = pivot_basis(pack_bits_uint64(h), prior)
    y = np.array([0, 1], np.uint8)
    args = (np.arange(401), np.nonzero(h.T)[1], y, prior, np.arange(400.),
            h.copy(), 1, 4, expected, 1.)
    factors = (0., 1., 0.)
    off = _solve_transfer(*args, 0., basis, -1., factors)
    assert not off[1] and not off[3] and off[-2:] == (0, 0)
    hard, ok, width, expanded, raw, risk, _, slots, count = _solve_transfer(
        *args, .05, basis, -1., factors)
    assert ok and expanded and raw == risk == -1.
    assert count == retries
    assert slots == (1 + retries) * assignment_count(width - len(basis), 20, 32)
    np.testing.assert_array_equal(h @ hard % 2, y)


@pytest.mark.parametrize("risk,passes", [(.01, 0), (.10, 1), (.2, 2), (.5, 3)])
def test_solved_probe_gate_keeps_the_original_decision_on_ties(risk, passes):
    h = np.eye(2, dtype=np.uint8)
    prior = np.array([1., 2.])
    y = np.array([1, 0], np.uint8)
    result = _solve_transfer(np.arange(3), np.arange(2), y, prior, prior, h, 2, 4,
                             3., 1., .05, pivot_basis(pack_bits_uint64(h), prior), -1.,
                             (float(logit(risk)), 0., 0.))
    hard, ok, _, expanded, raw, actual, label, slots, retries = result
    assert ok and expanded == (passes > 0) and raw == 0. and actual == pytest.approx(risk)
    assert label == 1 and slots == passes and retries == max(0, passes - 1)
    np.testing.assert_array_equal(hard, y)


@pytest.mark.archive
def test_scaled_replay_uses_cell_rounds_distance_and_both_relay_seeds():
    report = ablation._load_report(ARCHIVE)
    cell = next(c for c in report["cells"] if c["code"] == "bb_90" and c["rounds"] == 10 and c["p"] == .003)
    i = cell["index"]
    with ablation._open_archive(ARCHIVE, report) as data:
        graph, syn, _ = ablation._recorded_inputs(report, cell, data)
        assert graph.num_detectors == 900
        retries = data[f"{i}_memory_memory_retries"]
        size = len(syn) // 2
        probes = [np.flatnonzero(retries[:size] > 0)[0], np.flatnonzero(retries[:size] == 0)[0]]
        ids = np.resize(probes, 131)
        expected = data[f"{i}_memory_pred"][ids]
        other = size + int(np.flatnonzero(retries[size:] > 0)[0])
    dec = CoDesignedQLDPCDecoder(graph, make_memory_relay_lsd_config(distance=10), seed=cell["decoder_seeds"][0])
    try:
        pred, trace = dec.decode_batch(syn[ids], trace=True, workers=3)
        untraced, total = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(np.packbits(pred, axis=1), expected)
        np.testing.assert_array_equal(untraced, pred)
        np.testing.assert_array_equal(trace.shot_memory_retries, retries[ids])
        assert total.memory_retries == trace.memory_retries == retries[ids].sum()
        assert total.shot_memory_retries == []
        for j, idx in enumerate(probes):
            logical, hard, *_ = dec.decode_detailed(syn[idx])
            np.testing.assert_array_equal(logical, pred[j])
            np.testing.assert_array_equal(graph.h_dem @ hard % 2, syn[idx])
    finally:
        dec.close()
    result = ablation.replay(ARCHIVE, cell_index=i, method="memory", shot=other)
    assert result["decoders"]["memory"]["memory_retries"] == retries[other]
