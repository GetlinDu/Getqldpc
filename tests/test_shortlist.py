"""Regression tests for prior-adjusted column selection and packed OSD."""

import numpy as np
import pytest

from getqldpc.shortlist import solve_shortlist


def _solve(h, target, prior, post, limit, order=64):
    ptr = np.r_[0, np.cumsum(h.sum(axis=0))].astype(np.int32)
    checks = np.nonzero(h.T)[1].astype(np.int32)
    return solve_shortlist(
        ptr, checks, np.asarray(target, dtype=np.uint8), np.asarray(prior, dtype=float),
        np.asarray(post, dtype=float), limit, order,
    )


def test_shortlist_selection_and_unreachable_detector():
    h = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    # The posterior alone favors column 0. Adding the prior selects column 1.
    prior, post = [8, 1, 4], [-4, -2, 2]
    hard, ok = _solve(h, [0, 1], prior, post, 1)
    assert ok and hard.tolist() == [0, 1, 0]
    # The full matrix can realize this syndrome, but the shortlist cannot.
    hard, ok = _solve(h, [1, 1], prior, post, 1)
    assert not ok and hard.tolist() == [0, 0, 0]


@pytest.mark.parametrize("limit", [3, 256])
def test_full_shortlist_orders_by_score_and_minimizes_prior_cost(limit):
    h = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    prior, post = [2, 2, 3], [-2, -1, 1]
    pivot, ok = _solve(h, [1, 1], prior, post, limit, order=0)
    assert ok and pivot.tolist() == [1, 1, 0]
    hard, ok = _solve(h, [1, 1], prior, post, limit)
    assert ok and hard.tolist() == [0, 0, 1]


@pytest.mark.parametrize("limit", [64, 65, 129])
def test_packed_shortlist_word_boundaries_and_scatter(limit):
    # Reverse scores omit the first three columns. Every selected bit is needed.
    n = limit + 3
    h = np.eye(n, dtype=np.uint8)
    target = np.ones(n, dtype=np.uint8)
    target[:3] = 0
    hard, ok = _solve(h, target, np.ones(n), -np.arange(n), limit)
    assert ok and hard.dtype == np.uint8
    np.testing.assert_array_equal(hard, target)


@pytest.mark.parametrize("n, limit", [(0, 256), (2, 0)])
def test_empty_shortlist_can_only_solve_zero_syndrome(n, limit):
    h = np.ones((1, n), dtype=np.uint8)
    for target in (0, 1):
        hard, ok = _solve(h, [target], np.ones(n), np.zeros(n), limit)
        assert ok == (target == 0)
        assert hard.shape == (n,) and not hard.any()


def test_negative_limit_is_invalid():
    with pytest.raises(ValueError, match="nonnegative"):
        _solve(np.eye(1, dtype=np.uint8), [0], [1], [0], -1)
