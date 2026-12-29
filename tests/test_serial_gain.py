"""The fixed-gain serial sweep must exactly match the per-edge implementation."""

import numpy as np
import pytest

from getqldpc.decoder import _bp_serial_nms_leg


@pytest.mark.parametrize("gains", [[.85] * 5, [.85, .85, .85, .85, .74]])
def test_plain_gain_sweeps_match_per_edge_updates(gains):
    # Include a singleton (clipped second minimum), tied minima and both signs.
    ptr = np.array([0, 3, 4, 7, 10])
    edges = np.array([0, 1, 2, 3, 2, 3, 4, 0, 2, 4])
    plain = np.array(gains)
    h = np.zeros((4, 5), np.uint8)
    for i in range(4):
        h[i, edges[ptr[i]:ptr[i + 1]]] = 1
    columns = np.r_[0, h.sum(axis=0).cumsum()].astype(np.int64)
    checks = np.nonzero(h.T)[1]
    for bits in range(16):
        syndrome = ((bits >> np.arange(4)) & 1).astype(np.uint8)

        def run(dynamic, incidence=None):
            msgs = np.zeros(edges.size)
            post = np.array([-1., 1., 12., -6., .5])
            hard = np.zeros(5, dtype=np.uint8)
            # A long feedback window prevents pulses or early handoff.
            feedback = (plain, 10, np.zeros(2, dtype=np.int64), True) if dynamic else None
            result = _bp_serial_nms_leg(
                4, 5, ptr, edges, np.arange(4), plain * .6 if dynamic else plain,
                syndrome, 6, .2, 3., msgs, np.empty(3), post, hard, feedback, incidence,
            )
            return result, msgs, post, hard

        reference = run(False)
        for test in (run(True), run(True, (columns, checks))):
            for actual, expected in zip(test, reference):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("clip", [0., 2., 5.])
@pytest.mark.parametrize("inputs", [[-1e80, 1e80, -9., 7.], [-4., 4., -1., -0.]])
def test_serial_row_matches_direct_exclusion(clip, inputs):
    # Include a tie created by clipping and an input above the minimum sentinel.
    post = np.array(inputs)
    messages = np.zeros(4)
    syndrome = np.array([1], np.uint8)
    _bp_serial_nms_leg(
        1, 4, np.array([0, 4]), np.arange(4), np.array([0]), np.full(4, .75),
        syndrome, 1, .25, clip, messages, np.empty(4), post, np.empty(4, np.uint8),
    )
    clipped = np.clip(inputs, -clip, clip)
    for idx in range(4):
        others = np.delete(clipped, idx)
        sign = 1 if np.count_nonzero(others < 0) % 2 else -1
        assert messages[idx] == .75 * sign * .75 * min(abs(others))


@pytest.mark.parametrize("tied", [False, True])
def test_large_row_two_minima_with_nonzero_incoming_messages(tied):
    n = 257
    inputs = np.linspace(-128., -2., n)
    inputs[102] = .375
    inputs[-2] = -.375 if tied else -.5
    old = np.arange(n) / 16.
    messages = old.copy()
    post = inputs + old
    gains = np.full(n, .85)
    _bp_serial_nms_leg(
        1, n, np.array([0, n]), np.arange(n), np.array([0]), gains,
        np.array([1], np.uint8), 1, .2, 35., messages, np.empty(n), post,
        np.empty(n, np.uint8), (gains, 2, np.zeros(2, np.int64), True),
    )
    expected = np.empty(n)
    for i in range(n):
        others = np.delete(inputs, i)
        sign = 1 if np.count_nonzero(others < 0) % 2 else -1
        expected[i] = sign * (.85 * np.min(np.abs(others))) * .8 + .2 * old[i]
    np.testing.assert_array_equal(messages, expected)
    np.testing.assert_array_equal(post, (inputs + old) + (expected - old))


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("values", [
    [-1e80], [9., -1e80], [-2., -9., 18.], [-0., 0., -7.],
    # Pair merges with a later minimum, equal pair minima, and an odd tail.
    [5., -1.5, .5, .25, -3., 2.], [2., -.5, -.5, 1., 6.], [7., 2., -1., 3., -.125],
    [-1e80, 1e80, -0., -9., -2., 1e90], [-1e80, 1e80, 9., -1e80],
])
def test_deferred_clipping_preserves_exclusion_and_parity(uniform, values):
    post = np.array(values)
    n = len(post)
    messages = np.zeros(n)
    gains = np.full(n, .75)
    feedback = (gains, 2, np.zeros(2, np.int64), True) if uniform else None
    _bp_serial_nms_leg(
        1, n, np.array([0, n]), np.arange(n), np.array([0]), gains,
        np.array([1], np.uint8), 1, .25, 3., messages, np.empty(n), post,
        np.empty(n, np.uint8), feedback,
    )
    for i in range(n):
        remaining = np.delete(np.clip(values, -3., 3.), i)
        sign = 1 if np.count_nonzero(remaining < 0.) % 2 else -1
        mag = min(3., .75 * np.min(np.abs(remaining), initial=1e30))
        assert messages[i] == .75 * sign * mag
