"""Signal-only tests for low-weight, syndrome-preserving BP review."""

import numpy as np
import pytest
import stim

from getqldpc import DEMHypergraph
from getqldpc.bp_review import BPReview, needs_review


# The rows and columns of a 3x3 grid give two disjoint ways to flip all nine checks.
ROWS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
COLS = [(0, 3, 6), (1, 4, 7), (2, 5, 8)]
DIAGS = [(0, 4, 8), (1, 5, 6), (2, 3, 7)]


def _example(original, alternatives, p=.03, logical="L0"):
    lines = []
    for index, group in enumerate([original] + alternatives):
        for j, checks in enumerate(group):
            dets = " ".join(f"D{i}" for i in checks)
            obs = logical if index and j == 0 else ""
            lines.append(f"error({p if index else .02}) {dets} {obs}")
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("\n".join(lines)))
    columns = [tuple(np.flatnonzero(col)) for col in graph.h_dem.T]
    hard = np.array([col in original for col in columns], dtype=np.uint8)
    return graph, BPReview(graph), hard


def _check_change(graph, review, hard, expected_weight):
    before = hard.copy()
    assert needs_review(hard, review.groups)
    assert review.review(hard) == (True, True)
    assert hard.sum() == expected_weight
    flips = hard ^ before
    assert not np.any((graph.h_dem @ flips) & 1)
    assert np.any((graph.obs_matrix @ flips) & 1)


def test_triplet_correction_preserves_all_detectors_and_changes_logic():
    graph, review, hard = _example(ROWS, [COLS], logical="L70")
    _check_change(graph, review, hard, 3)
    assert review.review(hard) == (True, False)  # Already in the higher-mass class.


def test_equal_priors_and_three_possible_pivots_do_not_triple_count():
    a = [(0, 1, 2), (0, 3, 4), (0, 5, 6)]
    b = [(0, 2, 3), (0, 4, 5), (0, 1, 6)]
    _, review, hard = _example(a, [b], p=.02)
    before = hard.copy()
    assert review.review(hard) == (True, False)
    np.testing.assert_array_equal(hard, before)


def test_sum_prior_odds_by_logical_class():
    # Each individual alternative is less likely, but the two together win.
    graph, review, hard = _example(ROWS, [COLS, DIAGS], p=.018)
    _check_change(graph, review, hard, 3)
    _, review, hard = _example(ROWS, [COLS], p=.018)
    assert review.review(hard) == (True, False)


def test_equivalent_logical_class_is_not_a_warning():
    _, review, hard = _example(ROWS, [COLS], logical="")
    before = hard.copy()
    assert review.review(hard) == (False, False)
    np.testing.assert_array_equal(hard, before)


@pytest.mark.parametrize("size", [3, 4])
def test_shorter_equivalent_correction(size):
    # The four degree-three columns of a tetrahedron XOR to zero.
    a = [(0, 1, 2), (0, 3, 4), (1, 3, 5)]
    graph, review, hard = _example(a, [[(2, 4, 5)]])
    if size == 4:
        hard[:] = 1
    _check_change(graph, review, hard, 4 - size)


def test_review_gate_requires_three_hits_in_one_eligible_component():
    groups = np.array([0, -1, 1, 0, 1, 0], dtype=np.int64)
    hard = np.ones(6, dtype=np.uint8)
    hard[-1] = 0
    assert not needs_review(hard, groups)
    hard[-1] = 1
    assert needs_review(hard, groups)
    _, review, hard = _example(ROWS, [COLS], p=.001)
    assert review.groups.dtype == np.int64 and review.groups.shape == hard.shape
    assert not needs_review(hard, review.groups)


def test_review_fails_closed_on_dense_or_excessive_search():
    dense = [(0, 1, i) for i in range(2, 11)]
    _, review, hard = _example(dense[:3], [dense[3:]])
    assert np.all(review.groups == -1)
    _, review, hard = _example(ROWS, [COLS, DIAGS])
    hard[:] = 1
    assert review.review(hard) == (False, False)
    assert hard.all()
