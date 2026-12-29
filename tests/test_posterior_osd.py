"""Check posterior OSD against direct enumeration of small fault models."""

from itertools import product

import numpy as np
import pytest

from getqldpc.gf2 import pack_bits_uint64
from getqldpc.posterior_osd import posterior_list, posterior_osd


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
    mass = np.bincount(labels, weights=np.exp(-cost))
    winner = mass.argmax()
    best = np.where(labels == winner, cost, np.inf).argmin()
    hard, ok = _solve(h, target, prior, obs)
    assert ok
    np.testing.assert_array_equal(hard, candidates[best])
    listed, solved, probability = posterior_list(
        pack_bits_uint64(h), *h.shape, target, np.arange(h.shape[1], dtype=float), prior, 64, obs,
    )
    assert solved and probability == pytest.approx(mass[winner] / mass.sum(), abs=1e-13)
    np.testing.assert_array_equal(listed, candidates[best])
    target[-1] = 1
    hard, ok = _solve(h, target, prior, obs)
    assert not ok and not hard.any()


def test_large_observable_space_retains_minimum_cost_fallback():
    h = np.ones((1, 3), np.uint8)
    obs = np.zeros((65, 3), np.uint8)
    obs[-1, 1:] = 1
    hard, ok = _solve(h, [1], [1., 1.1, 1.2], obs)
    assert ok and hard.tolist() == [1, 0, 0]


@pytest.mark.parametrize("window", [0, 3, 4, 40])
def test_triple_window_changes_the_normalized_list(window):
    # Only three of four free columns may be active. The fourth lies beyond
    # the triple window unless explicitly enabled.
    h = np.array([[1, 1, 0, 1, 1], [0, 0, 0, 0, 0]], np.uint8)
    target = np.array([1, 0], np.uint8)
    obs = np.array([[0, 1, 0, 1, 1], [1, 1, 1, 0, 0]], np.uint8)
    prior = np.array([3., -.4, .8, -.2, -.7])
    candidates = []
    for bits in product(range(2), repeat=5):
        if sum(bits[1:]) > 3 or (sum(bits[1:]) == 3 and any(bits[window + 1:])):
            continue
        if np.array_equal((h @ bits) & 1, target):
            candidates.append(bits)
    labels = (np.array(candidates) @ obs.T & 1) @ [1, 2]
    costs = np.array(candidates) @ prior
    masses = np.bincount(labels, weights=np.exp(-costs))
    best = np.argmin(np.where(labels == masses.argmax(), costs, np.inf))
    args = (pack_bits_uint64(h), *h.shape, target, np.arange(5.), prior, 64, obs)
    hard, ok, prob = posterior_list(*args, window)
    assert ok and prob == pytest.approx(masses.max() / masses.sum(), abs=1e-13)
    np.testing.assert_array_equal(hard, candidates[best])
    target[1] = 1
    _, ok, prob = posterior_list(*args, window)
    assert not ok and prob == -1.


def test_expensive_patterns_and_fallback_scores():
    # One free column flips all 70 pivots. The all-pivot solution is too
    # costly to matter after finding a cheaper competing class.
    h = np.column_stack([np.eye(70, dtype=np.uint8), np.ones(70, np.uint8)])
    args = (pack_bits_uint64(h), *h.shape, np.ones(70, np.uint8), np.arange(71.), np.ones(71))
    obs = np.zeros((1, 71), np.uint8)
    obs[0, -1] = 1
    hard, ok, prob = posterior_list(*args, 64, obs)
    assert ok and prob == pytest.approx(1.) and hard[-1] and hard.sum() == 1
    assert posterior_list(*args, 0, obs)[2] == -1.
    assert posterior_list(*args, 64, np.zeros((65, 71), np.uint8))[2] == -1.
    with pytest.raises(ValueError, match="triple_limit"):
        posterior_list(*args, 64, obs, -1)


@pytest.mark.parametrize("rank", [0, 3, 65, 128])
def test_equal_priors_match_general_list_at_word_boundaries(rank):
    rng = np.random.default_rng(710 + rank)
    k = rank + 35
    h = np.column_stack((np.eye(rank, dtype=np.uint8), rng.integers(2, size=(rank, 35), dtype=np.uint8)))
    syndrome = rng.integers(2, size=rank, dtype=np.uint8)
    obs = rng.integers(2, size=(64, k), dtype=np.uint8)
    args = (pack_bits_uint64(h), rank, k, syndrome, np.arange(k, dtype=float),
            np.full(k, 2.75153531), 64, obs, 32)
    from getqldpc.posterior_osd import _posterior_list
    plain, ok, mass = _posterior_list(*args, False)
    fast, solved, prob = posterior_list(*args)
    assert solved and ok and prob == pytest.approx(mass, abs=1e-12)
    np.testing.assert_array_equal(fast, plain)
