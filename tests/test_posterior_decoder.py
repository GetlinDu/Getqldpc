"""Exact list probabilities, BP decisions and batch trace consistency."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import stim

from getqldpc import (
    CoDesignedQLDPCDecoder, DEMHypergraph, ablation, make_posterior_relay_lsd_config,
)
from getqldpc.benchmark import evaluate_pipeline_curve
from getqldpc.cli import build_parser
from getqldpc.posterior import PosteriorReview
from getqldpc.shortlist import solve_shortlist

ARCHIVE = Path(__file__).resolve().parents[1] / "results/posterior_v070"


def _grid(p=.02, extra="", outside=False):
    # Both disjoint covers have the same syndrome. The last pair may cross
    # a component boundary, leaving just two local active columns.
    edge = " D78" if outside else ""
    dem = stim.DetectorErrorModel(f"""
        error(0.02) D0 D1 D2
        error(0.02) D3 D4 D5
        error(0.02) D6 D7 D8{edge}
        error({p}) D0 D3 D6 L70
        error({p}) D1 D4 D7
        error({p}) D2 D5 D8{edge}
        {extra}
    """)
    graph = DEMHypergraph.from_stim_dem(dem)
    hard = np.array([len(set(np.flatnonzero(c) // 3) - {26}) == 1 for c in graph.h_dem.T], np.uint8)
    return graph, hard


@pytest.mark.parametrize("outside", [False, True])
def test_normalized_posterior_strict_cutoff_and_wide_masks(outside):
    graph, hard = _grid(p=.024, outside=outside)
    base = hard.copy()
    rev = PosteriorReview(graph)
    probs, reps = rev.estimate(hard)
    assert len(probs) == len(reps) == 2
    odds = (.024 / .976 * .98 / .02) ** 3
    assert probs[0] == pytest.approx(1 / (1 + odds))
    alternative = max(probs.values())
    assert alternative == pytest.approx(odds / (1 + odds))
    assert rev.review_posterior(hard, alternative)[:2] == (True, False)
    np.testing.assert_array_equal(base, hard)
    assert rev.review_posterior(hard, .54)[:2] == (True, True)
    np.testing.assert_array_equal((graph.h_dem @ hard) & 1, (graph.h_dem @ base) & 1)
    assert ((graph.obs_matrix @ hard) & 1)[70] == 1


def test_logical_mass_is_summed_once_and_competing_classes_stay_separate():
    extra = "error(.02) D0 D4 D8 L70\nerror(.02) D1 D5 D6\nerror(.02) D2 D3 D7"
    graph, hard = _grid(extra=extra)
    flagged, changed, best, risk = PosteriorReview(graph).review_posterior(hard, .54)
    assert flagged and changed
    assert best == pytest.approx(2 / 3) and risk == pytest.approx(2 / 3)
    graph, hard = _grid(extra=extra.replace("L70", "L1"))
    flagged, changed, best, risk = PosteriorReview(graph).review_posterior(hard, .54)
    assert flagged and not changed
    assert best == pytest.approx(1 / 3) and risk == pytest.approx(2 / 3)


@pytest.mark.benchmark
def test_posterior_opt_in_cutoff_and_warmup():
    cfg = make_posterior_relay_lsd_config()
    assert not build_parser().parse_args([]).posterior
    assert build_parser().parse_args(["--posterior", "--accuracy", "--guarded"]).posterior
    graph, _ = _grid()
    for threshold in (-1., .4, 1.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="threshold"):
            CoDesignedQLDPCDecoder(graph, replace(cfg, fast_posterior_threshold=threshold))
    for opts in (dict(review_candidates=False), dict(fast_review_ratio=1.1), dict(shortlist_size=0)):
        with pytest.raises(ValueError):
            CoDesignedQLDPCDecoder(graph, replace(cfg, **opts))
    code = ablation.AVAILABLE_PRESETS["bb_18"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    pipeline = evaluate_pipeline_curve(
        "posterior", code, schedule, cfg, [.006], rounds=2, max_shots=131, batch_size=70,
        workers=2, target_errors=200,
    )
    assert pipeline.points[0].shots == 131


def test_retry_reranks_columns_but_preserves_the_full_syndrome():
    # The first one-column list includes an expensive fault. A second ordering
    # exposes a lower-cost alternative with the same detector signature.
    args = (np.array([0, 1, 2]), np.array([0, 0]), np.array([1], np.uint8),
            np.array([4., 1.]), np.array([-5., 0.]), 1, 4, np.array([[0, 1]], np.uint8))
    assert solve_shortlist(*args, 4.)[0].tolist() == [1, 0]
    assert solve_shortlist(*args, 3.)[0].tolist() == [0, 1]


@pytest.mark.archive
def test_batch_scores_replay_and_scalar_paths_agree():
    report = ablation._load_report(ARCHIVE)
    cfg = make_posterior_relay_lsd_config()
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            prob = data[f"{i}_posterior_alternative"]
            yes, no = np.flatnonzero(prob > cfg.fast_posterior_threshold), np.flatnonzero(
                (prob > 0) & (prob <= cfg.fast_posterior_threshold))
            if yes.size and no.size:
                break
        else:
            pytest.fail("Expected both accepted and rejected alternatives")
        graph, syn, _ = ablation._recorded_inputs(report, cell, data)
        ids = np.resize([yes[0], no[-1]], 131)
        expected = data[f"{i}_posterior_pred"][ids]
        risk = data[f"{i}_posterior_error_probability"][ids]
    dec = CoDesignedQLDPCDecoder(graph, cfg)
    try:
        out, t = dec.decode_batch(syn[ids], workers=3, trace=True)
        serial, plain = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(serial, out)
        np.testing.assert_array_equal(np.packbits(out, axis=1), expected)
        np.testing.assert_allclose(t.shot_fast_alternative, prob[ids], rtol=1e-12)
        np.testing.assert_allclose(t.shot_fast_error_probability, risk, atol=1e-12)
        assert np.all(risk + 1e-12 >= prob[ids])
        assert plain.shot_fast_alternative == plain.shot_fast_error_probability == []
        assert t.review_changed == plain.review_changed == 66
        for j in range(2):
            bits, hard, stage, iterations, _ = dec.decode_detailed(syn[ids[j]])
            np.testing.assert_array_equal(bits, out[j])
            np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syn[ids[j]])
            assert stage == 0 and iterations < 10
    finally:
        dec.close()
    shot = ablation.replay(ARCHIVE, cell_index=i, shot=int(ids[0]), method="posterior")
    row = shot["decoders"]["posterior"]
    assert row["fast_alternative"] == pytest.approx(prob[ids[0]])
    assert row["fast_error_probability"] == pytest.approx(risk[0])


@pytest.mark.archive
def test_cutoff_trial_uses_the_v060_archive():
    dev = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    previous = ablation._load_report(ARCHIVE.parent / "guarded_v060")
    assert previous["shots_sha256"] == dev["shots_sha256"]
    cfg = make_posterior_relay_lsd_config()
    assert cfg.fast_posterior_threshold in [t["threshold"] for t in dev["trials"]]
    for trial in dev["trials"]:
        assert trial["errors_after"] == dev["errors"] + trial["introduced"] - trial["rescued"]
