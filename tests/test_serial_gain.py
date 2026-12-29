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
