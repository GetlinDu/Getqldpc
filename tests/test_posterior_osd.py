"""Check posterior OSD against direct enumeration of small fault models."""

from itertools import product

import numpy as np
import pytest

from getqldpc.gf2 import pack_bits_uint64
from getqldpc.posterior_osd import posterior_osd


def _solve(h, target, prior, obs, order=64):
    return posterior_osd(
        pack_bits_uint64(h), *h.shape, np.array(target, np.uint8),
        np.arange(h.shape[1], dtype=float), np.array(prior, dtype=float), order, obs,
    )


def test_posterior_osd_combines_distinct_patterns_and_scales_small_likelihoods():
    h = np.ones((1, 3), np.uint8)
    obs = np.array([[0, 1, 1]], np.uint8)
    # Two slightly less probable patterns together outweigh the cheapest one.
    args = h, [1], [1000., 1000.1, 1000.2], obs
    hard, ok = _solve(*args)
    assert ok and hard.tolist() == [0, 1, 0]
    assert _solve(*args, order=0)[0].tolist() == [1, 0, 0]
    assert _solve(h[:, :2], [1], [2., 2.], obs[:, :2])[0].tolist() == [1, 0]


@pytest.mark.parametrize("rank", [0, 1, 4, 64, 65, 129])
@pytest.mark.parametrize("width", [2, 3])
def test_posterior_osd_matches_enumeration(rank, width):
    rng = np.random.default_rng(764 + rank)
    # The first rank columns are pivots. The final row enforces consistency.
    h = np.zeros((rank + 1, rank + width), np.uint8)
    h[:rank, :rank] = np.eye(rank, dtype=np.uint8)
    h[:rank, rank:] = rng.integers(2, size=(rank, width))
    obs = np.zeros((64, rank + width), np.uint8)
    obs[-1] = rng.integers(2, size=rank + width)
    prior = rng.normal(size=rank + width)
    target = np.r_[rng.integers(2, size=rank), 0].astype(np.uint8)
    candidates = []
    for values in product(range(2), repeat=width):
        free = np.array(values, np.uint8)
        piv = target[:rank] ^ ((h[:rank, rank:] @ free) & 1)
        candidates.append(np.r_[piv, free])
    cost = np.array(candidates) @ prior
    labels = np.array(candidates) @ obs[-1] & 1
    winner = np.bincount(labels, weights=np.exp(-cost)).argmax()
    best = np.where(labels == winner, cost, np.inf).argmin()
    hard, ok = _solve(h, target, prior, obs)
    assert ok
    np.testing.assert_array_equal(hard, candidates[best])
    target[-1] = 1
    hard, ok = _solve(h, target, prior, obs)
    assert not ok and not hard.any()


def test_large_observable_space_retains_minimum_cost_fallback():
    h = np.ones((1, 3), np.uint8)
    obs = np.zeros((65, 3), np.uint8)
    obs[-1, 1:] = 1
    hard, ok = _solve(h, [1], [1., 1.1, 1.2], obs)
    assert ok and hard.tolist() == [1, 0, 0]
