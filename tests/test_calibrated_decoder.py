"""Calibration, bounded list expansion, and consistency of trace and actual decisions."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import stim

from getqldpc import (
    CoDesignedQLDPCDecoder, DEMHypergraph, ablation, make_calibrated_relay_lsd_config,
    make_posterior_relay_lsd_config,
)
from getqldpc.adaptive_list import POST_COEFFICIENTS, calibrated_risk, solve_adaptive
from getqldpc.posterior import FAST_INVERSE_TEMPERATURE, PosteriorReview, calibrated_error

ARCHIVE = Path(__file__).resolve().parents[1] / "results/calibrated_v080"


@pytest.mark.archive
def test_frozen_logistic_maps_match_the_fit_and_handle_extreme_probabilities():
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    assert [FAST_INVERSE_TEMPERATURE] == fit["fast"]["coefficients"]
    assert list(POST_COEFFICIENTS) == fit["post"]["coefficients"]
    assert [calibrated_error(p) for p in (0., .5, 1.)] == [0., .5, 1.]
    assert .1 < calibrated_error(.1) < .5 < calibrated_error(.9) < .9
    assert 0 <= calibrated_risk(0., -1e6) < calibrated_risk(.5, 0.) < calibrated_risk(1., 1e6) <= 1.
    assert calibrated_risk(.2, .3) < calibrated_risk(.2, .4)


def test_temperature_preserves_conditional_alternative_mass_and_strict_cutoff():
    review = PosteriorReview.__new__(PosteriorReview)
    review.estimate = lambda hard: ({0: .3, 1: .6, 2: .1}, {1: [0]})
    hard = np.array([0], np.uint8)
    _, _, alt, risk = review.review_posterior(hard, 1., True)
    assert risk == pytest.approx(calibrated_error(.7))
    assert alt / risk == pytest.approx(.6 / .7)
    assert not review.review_posterior(hard, alt, True)[1] and hard[0] == 0
    assert review.review_posterior(hard, alt - 1e-6, True)[1] and hard[0] == 1


def test_expand_unreachable_list_and_preserve_every_detector():
    args = (np.array([0, 1, 2]), np.array([0, 1]), np.array([0, 1], np.uint8),
            np.ones(2), np.arange(2, dtype=float), np.eye(2, dtype=np.uint8), 1, 4, 1., 1.)
    _, ok, width, expanded, *_ = solve_adaptive(*args, 0.)
    assert not ok and not expanded and width == 1
    hard, ok, width, expanded, raw, risk, _ = solve_adaptive(*args, .99)
    assert ok and expanded and width == 2 and hard.tolist() == [0, 1]
    assert raw == risk == -1.


def test_expand_only_above_risk_gate_and_report_initial_decision():
    # The two equally likely classes in the first list hide a cheaper third class.
    args = (np.arange(4), np.zeros(3, dtype=int), np.ones(1, np.uint8),
            np.array([4., 4., 1.]), np.array([-5., -4., 1.]),
            np.eye(3, dtype=np.uint8), 2, 4, 4., 1.)
    first, ok, width, expanded, raw, risk, label = solve_adaptive(*args, .99)
    assert ok and width == 2 and not expanded and first[2] == 0
    assert raw == pytest.approx(.5) and risk == pytest.approx(calibrated_risk(.5, 0.))
    assert label == 1 << int(np.flatnonzero(first)[0])
    hard, ok, width, expanded, *probe = solve_adaptive(*args, risk)
    assert ok and expanded and width == 3 and hard.tolist() == [0, 0, 1]
    assert probe == [raw, risk, label]


def test_calibrated_is_opt_in_and_wide_observables_fall_back():
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("error(.1) D0 L64"))
    cfg = make_calibrated_relay_lsd_config()
    assert not make_posterior_relay_lsd_config().calibrate_posterior
    for changes in (dict(expansion_threshold=-1.), dict(expansion_threshold=np.nan),
                    dict(expansion_threshold=1.1), dict(calibrate_posterior=False),
                    dict(posterior_osd=False), dict(fast_posterior_threshold=0.), dict(osd_order=0)):
        with pytest.raises(ValueError):
            CoDesignedQLDPCDecoder(graph, replace(cfg, **changes))
    dec = CoDesignedQLDPCDecoder(graph, cfg)
    try:
        details = []
        hard, _ = dec._solve_localized_clusters(np.ones(1, np.uint8), np.zeros(1, np.uint8),
                                                np.zeros(1), diagnostics=details)
        assert hard.tolist() == [1] and not details
        _, trace = dec.decode_batch(np.zeros((3, 1), np.uint8), trace=True)
        assert trace.shot_expanded == [False] * 3
        assert trace.shot_probe_risk == trace.shot_probe_raw_risk == [-1.] * 3
    finally:
        dec.close()


@pytest.mark.archive
def test_bb144_scalar_batch_and_replay_preserve_pre_expansion_trace():
    report = ablation._load_report(ARCHIVE)
    cell = report["cells"][3]
    with ablation._open_archive(ARCHIVE, report) as data:
        graph, syn, _ = ablation._recorded_inputs(report, cell, data)
        expanded = data["3_calibrated_expanded"]
        risk = data["3_calibrated_probe_risk"]
        size = len(syn) // len(cell["decoder_seeds"])
        one = [np.flatnonzero(mask[:size])[0] for mask in (
            expanded & (risk < 0), expanded & (risk >= 0), ~expanded & (risk >= 0),
        )]
        ids = np.resize(one, 131)
        expected = data["3_calibrated_pred"][ids]
    dec = CoDesignedQLDPCDecoder(graph, make_calibrated_relay_lsd_config(), seed=cell["decoder_seeds"][0])
    try:
        pred, trace = dec.decode_batch(syn[ids], workers=3, trace=True)
        plain, counts = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(np.packbits(pred, axis=1), expected)
        np.testing.assert_array_equal(pred, plain)
        np.testing.assert_array_equal(trace.shot_expanded, expanded[ids])
        np.testing.assert_allclose(trace.shot_probe_risk, risk[ids])
        assert counts.candidate_expansions == trace.candidate_expansions == expanded[ids].sum()
        assert counts.shot_expanded == counts.shot_probe_risk == []
        for j, i in enumerate(one):
            bits, hard, stage, _, _ = dec.decode_detailed(syn[i])
            assert stage == 2
            np.testing.assert_array_equal(bits, pred[j])
            np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syn[i])
    finally:
        dec.close()
    shot = ablation.replay(ARCHIVE, cell_index=3, method="calibrated", shot=int(one[1]))
    row = shot["decoders"]["calibrated"]
    assert row["expanded"] and row["probe_risk"] == pytest.approx(risk[one[1]])


@pytest.mark.archive
def test_fast_probes_score_the_original_bp_label_before_revisions():
    report = ablation._load_report(ARCHIVE)
    cell = report["cells"][0]
    with ablation._open_archive(ARCHIVE, report) as data:
        graph, syn, _ = ablation._recorded_inputs(report, cell, data)
        ids = np.flatnonzero(data["0_posterior_alternative"] > 0.)
        risk = data["0_calibrated_error_probability"][ids]
        raw = data["0_posterior_error_probability"][ids]
        labels = data["0_calibrated_probe_label"][ids]
        assert data["0_calibrated_changed"][ids].any()
    assert len(ids) and np.allclose(risk, [calibrated_error(p) for p in raw])
    base = replace(make_posterior_relay_lsd_config(), review_candidates=False,
                   fast_posterior_threshold=0.)
    dec = CoDesignedQLDPCDecoder(graph, base)
    try:
        pred, trace = dec.decode_batch(syn[ids], trace=True)
        assert all(s == 0 for s in trace.shot_stages) and max(trace.shot_iterations) < 10
        np.testing.assert_array_equal(labels, pred @ (1 << np.arange(graph.num_observables)))
    finally:
        dec.close()
