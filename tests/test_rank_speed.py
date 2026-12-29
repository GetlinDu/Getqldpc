"""Exactness at the boundaries of the packed posterior-list fast paths."""

import numpy as np
import pytest

from getqldpc.gf2 import pack_bits_uint64
from getqldpc.posterior_osd import posterior_list


@pytest.mark.parametrize("rank", [65, 108, 128])
@pytest.mark.parametrize("logical", [4, 64])
def test_two_words_match_three_words_exactly(rank, logical):
    rng = np.random.default_rng(123 + rank)
    # Include shared pivot flips and columns beyond the selected window.
    free = (rng.random((rank, 205)) < .04).astype(np.uint8)
    free[[0, 63, 64, rank - 1], :5] = 1
    target = np.zeros(rank, np.uint8)
    target[[0, 63, 64, rank - 1]] = 1
    obs = rng.integers(2, size=(logical, rank + 205), dtype=np.uint8)
    prior = rng.uniform(1.5, 5., rank + 205)

    def solve(extra):
        # Additional zero-syndrome pivots never flip or change the cost.
        m = rank + extra
        h = np.column_stack((np.eye(m, dtype=np.uint8), np.pad(free, ((0, extra), (0, 0)))))
        return posterior_list(
            pack_bits_uint64(h), *h.shape, np.pad(target, (0, extra)),
            np.arange(h.shape[1], dtype=float), np.insert(prior, rank, np.full(extra, 6.)),
            64, np.insert(obs, [rank], np.zeros((logical, extra), np.uint8), axis=1), 32,
        )

    hard, ok, mass = solve(0)
    padded, solved, reference = solve(129 - rank)
    assert ok and solved and 0 < mass < 1 and mass == reference
    assert not padded[rank:129].any()
    np.testing.assert_array_equal(hard, np.r_[padded[:rank], padded[129:]])


def test_byte_label_table_can_fill_then_revisit_all_classes():
    # Zero and the 255 singles fill the table. Every pair revisits a class.
    labels = np.arange(1, 256, dtype=np.uint8)
    obs = np.unpackbits(labels[None, :], axis=0, bitorder="little")
    hard, ok, mass = posterior_list(
        np.zeros((1, 4), np.uint64), 1, 255, np.zeros(1, np.uint8),
        np.arange(255, dtype=float), np.full(255, 4.), 90, obs, 0,
    )
    assert ok and not hard.any()
    assert mass == pytest.approx(1 / (1 + 255 * np.exp(-4.) + 4005 * np.exp(-8.)))
