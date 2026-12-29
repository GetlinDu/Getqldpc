"""The optimized packed elimination must preserve the full ordered row transform."""

import numpy as np
import pytest

from getqldpc.gf2 import pack_bits_uint64, rref_packed_ordered


def _reference(packed, order, rhs):
    mat, out = packed.copy(), rhs.copy()
    pivots = []
    for c in order:
        rank = len(pivots)
        ones = np.flatnonzero(mat[:, c // 64] & (np.uint64(1) << np.uint64(c % 64)))
        eligible = ones[ones >= rank]
        if not len(eligible):
            continue
        first = eligible[0]
        for block in (mat, out):
            block[[rank, first]] = block[[first, rank]]
            block[ones[ones != first]] ^= block[rank]
        pivots.append(c)
    return mat, out, np.array(pivots, dtype=np.int64), len(pivots)


@pytest.mark.parametrize("rows,cols,density", [
    (0, 0, 0.), (127, 65, .2), (255, 220, .02), (256, 128, .5),
    (267, 519, .013), (270, 550, .01), (900, 256, .004),
])
@pytest.mark.parametrize("rhs_words", [0, 1, 3])
def test_ordered_elimination_matches_reference(rows, cols, density, rhs_words):
    rng = np.random.default_rng(53 + rows)
    mat = (rng.random((rows, cols)) < density).astype(np.uint8)
    if rows:
        # Force row exchanges across groups, zero columns and dependent rows.
        mat[:19] = 0
        mat[-1] = mat[31] ^ mat[40]
        mat[:, 1] = 0
        mat[:, -1] = mat[:, 0]
    packed = pack_bits_uint64(mat)
    rhs = rng.bit_generator.random_raw((rows, rhs_words))
    order = rng.permutation(cols)
    inputs = [x.copy() for x in (packed, order, rhs)]
    expected = _reference(packed, order, rhs)
    actual = rref_packed_ordered(packed, cols, order, rhs)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip((packed, order, rhs), inputs, strict=True):
        np.testing.assert_array_equal(a, b)
