"""Small, deterministic cases for fast-BP logical-class guard decisions."""

from dataclasses import replace

import numpy as np
import pytest
import stim

from getqldpc import (
    CoDesignedQLDPCDecoder, DEMHypergraph, make_accuracy_relay_lsd_config,
    make_guarded_relay_lsd_config,
)
from getqldpc.bp_review import BPReview


def _grid(p=.023, extra=""):
    # The three rows and three columns produce the same nine detectors.
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel(f"""
        error(0.02) D0 D1 D2
        error(0.02) D3 D4 D5
        error(0.02) D6 D7 D8
        error({p}) D0 D3 D6 L0
        error({p}) D1 D4 D7
        error({p}) D2 D5 D8
        error(0.02) D9
        {extra}
    """))
    original = {(0, 1, 2), (3, 4, 5), (6, 7, 8), (9,)}
    hard = np.array([tuple(np.flatnonzero(c)) in original for c in graph.h_dem.T], np.uint8)
    return graph, hard


def test_guard_uses_strict_odds_ratio_and_keeps_legacy_review():
    graph, hard = _grid()
    review = BPReview(graph, pair_context=True)
    legacy = hard.copy()
    assert review.review(legacy) == (True, True)
    score = review.review_scored(hard.copy(), 1.1)[2]
    assert score == pytest.approx((.023 / .977 * .98 / .02) ** 3)
    before = hard.copy()
    assert review.review_scored(hard, score) == (True, False, score)
    np.testing.assert_array_equal(hard, before)
    assert review.review_scored(hard, 1.1) == (True, True, score)
    np.testing.assert_array_equal(hard, legacy)


@pytest.mark.parametrize("logical, changed, divisor", [("", False, 2), ("L1", True, 1)])
def test_shared_pair_evidence_counts_once_only_for_matching_logic(logical, changed, divisor):
    # D0 D1 + D2 D9 has the same prior odds as the first row + shared D9.
    graph, hard = _grid(extra=f"error(0.02) D0 D1\nerror(0.02) D2 D9 {logical}")
    review = BPReview(graph, pair_context=True)
    _, proposed, raw = review.review_scored(hard.copy())
    assert proposed
    ambiguous, revised, score = review.review_scored(hard, 1.1)
    assert ambiguous and revised == changed
    assert score == pytest.approx(raw / divisor)


def test_ties_and_missing_competitors_cannot_trigger_changes():
    graph, hard = _grid(p=.02)
    review = BPReview(graph, pair_context=True)
    assert review.review_scored(hard.copy(), 1.1) == (True, False, 0.0)
    assert review.review_scored(np.zeros_like(hard), 1.1) == (False, False, 0.0)


def test_guard_applies_only_before_iteration_ten_on_initial_bp():
    graph, _ = _grid()
    cfg = make_guarded_relay_lsd_config(fast_review_ratio=1.2)
    decoder = CoDesignedQLDPCDecoder(graph, cfg)
    assert decoder._review_ratio(0, 9) == 1.2
    for stage, iters in ((0, 10), (1, 9), (2, 9)):
        assert decoder._review_ratio(stage, iters) == 1.0
    assert make_guarded_relay_lsd_config(fast_review_ratio=1.0) == make_accuracy_relay_lsd_config()
    for ratio in (.99, np.inf, np.nan):
        with pytest.raises(ValueError, match="fast_review_ratio"):
            CoDesignedQLDPCDecoder(graph, replace(cfg, fast_review_ratio=ratio))
    with pytest.raises(ValueError, match="review_candidates"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, review_candidates=False))
