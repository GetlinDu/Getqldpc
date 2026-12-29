"""Cross-size risk, span-preserving expansion and fixed assignment counts."""

from dataclasses import replace
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.special import expit, logit

from getqldpc import (
    CoDesignedQLDPCDecoder, DEMHypergraph, ablation, make_transfer_relay_lsd_config,
)
from getqldpc.gf2 import pack_bits_uint64
from getqldpc.transfer import COEFFICIENTS, assignment_count, pivot_basis, solve_transfer, transfer_risk

ARCHIVE = Path(__file__).resolve().parents[1] / "results/transfer_v090"


@pytest.mark.archive
def test_frozen_risk_matches_training_features_at_new_size():
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    assert fit["coefficients"] == list(COEFFICIENTS)
    assert {c["code"] for c in fit["cells"]} == {"bb_36", "bb_72", "bb_90"}
    for p in (0., .15, 1.):
        x = [1., logit(np.clip(p, 1e-6, 1. - 1e-6)), .7,
             np.log(432 / 108.), np.log(130. / 432), 41 / np.sqrt(432)]
        assert transfer_risk(p, .7, 130., 432, 41) == pytest.approx(expit(np.dot(x, COEFFICIENTS)))
    assert transfer_risk(.1, .2, 20., 108, 15) != transfer_risk(.1, .2, 80., 432, 30)


@pytest.mark.parametrize("free", [0, 1, 2, 8, 65, 300])
def test_candidate_budget_matches_osd_windows(free):
    count = 1 + min(240, free) + comb(min(80, free), 2) + comb(min(32, free), 3)
    assert assignment_count(free, 80, 32) == count


def test_basis_recovers_a_missing_check_across_all_rankings():
    # A posterior-only shortlist of any width below 400 misses the last check.
    h = np.zeros((2, 400), np.uint8)
    h[0, :-1] = 1
    h[1, -1] = 1
    prior = np.full(400, 4.)
    basis = pivot_basis(pack_bits_uint64(h), prior)
    assert len(basis) == 2 and 399 in basis
    y = np.array([0, 1], np.uint8)
    args = (np.arange(401), np.nonzero(h.T)[1], y, prior, np.arange(400.),
            h.copy(), 1, 4, 1., 1.)
    assert not solve_transfer(*args, 0., basis, -1.)[1]
    for weight in (-1., 0., 3.):
        hard, ok, width, expanded, raw, risk, label, slots = solve_transfer(*args, .35, basis, weight)
        assert ok and expanded and width < 400
        assert raw == risk == -1. and label == 0
        assert slots == assignment_count(width - len(basis), 20, 32)
        np.testing.assert_array_equal(h @ hard % 2, y)


def test_rank_deficiency_and_impossible_syndrome_do_not_fabricate_a_solution():
    h = np.ones((2, 3), np.uint8)
    prior = np.ones(3)
    basis = pivot_basis(pack_bits_uint64(h), prior)
    assert len(basis) == 1
    result = solve_transfer(np.arange(0, 7, 2), np.nonzero(h.T)[1], np.array([1, 0], np.uint8),
                            prior, prior, h[:1], 1, 4, 1., 1., .35, basis, -1.)
    assert not result[1] and result[3] and result[-1] == 0


def test_configuration_and_empty_graph():
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("detector D0"))
    cfg = make_transfer_relay_lsd_config()
    with pytest.raises(ValueError, match="strategy"):
        make_transfer_relay_lsd_config(strategy="unknown")
    with pytest.raises(ValueError, match="transfer_strategy"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, transfer_strategy="other"))
    with pytest.raises(ValueError, match="calibration"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, calibrate_posterior=False, expansion_threshold=0.))
    dec = CoDesignedQLDPCDecoder(graph, cfg)
    try:
        _, trace = dec.decode_batch(np.zeros((4, 1)), trace=True)
        assert trace.budget_slots == 0 and trace.shot_budget_slots == [0] * 4
    finally:
        dec.close()


@pytest.mark.archive
def test_transfer_replay_and_scalar_batch_agree_across_worker_blocks():
    report = ablation._load_report(ARCHIVE)
    cell = next(c for c in report["cells"] if c["code"] == "bb_90" and c["p"] == .0065)
    i = cell["index"]
    with ablation._open_archive(ARCHIVE, report) as data:
        graph, syn, _ = ablation._recorded_inputs(report, cell, data)
        expanded = data[f"{i}_transfer_expanded"]
        risk = data[f"{i}_transfer_probe_risk"]
        size = len(syn) // len(cell["decoder_seeds"])
        probes = [int(np.flatnonzero(mask[:size])[0]) for mask in (
            expanded & (risk >= 0), expanded & (risk < 0), ~expanded,
        )]
        ids = np.resize(probes, 131)
        expected = data[f"{i}_transfer_pred"][ids]
        slots = data[f"{i}_transfer_budget_slots"][ids]
    dec = CoDesignedQLDPCDecoder(graph, make_transfer_relay_lsd_config(), seed=cell["decoder_seeds"][0])
    try:
        y, trace = dec.decode_batch(syn[ids], trace=True, workers=3)
        other, total = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(np.packbits(y, axis=1), expected)
        np.testing.assert_array_equal(y, other)
        np.testing.assert_array_equal(trace.shot_budget_slots, slots)
        assert total.budget_slots == trace.budget_slots == slots.sum()
        assert total.shot_budget_slots == []
        for j, index in enumerate(probes):
            pred, hard, *_ = dec.decode_detailed(syn[index])
            np.testing.assert_array_equal(pred, y[j])
            np.testing.assert_array_equal(graph.h_dem @ hard % 2, syn[index])
    finally:
        dec.close()
    replay = ablation.replay(ARCHIVE, cell_index=i, method="transfer", shot=probes[0])
    assert replay["decoders"]["transfer"]["budget_slots"] == slots[0]
