"""Paired decoder ablations, multiple comparisons and schedule heterogeneity."""

from math import erfc, sqrt

import numpy as np
import pytest

from getqldpc.ablation_stats import heterogeneity, holm_adjust, paired_effect


def _effect(both, treatment_only, control_only, neither):
    counts = [both, treatment_only, control_only, neither]
    treatment = np.repeat([True, True, False, False], counts)
    control = np.repeat([True, False, True, False], counts)
    return paired_effect(treatment, control)


def test_paired_effect_matches_published_example() -> None:
    # statsmodels confint_proportions_paired example, table [[10, 5], [2, 20]].
    result = _effect(10, 5, 2, 20)
    assert result == pytest.approx({
        "shots": 37, "both_failed": 10, "treatment_only": 5, "control_only": 2,
        "delta": 3 / 37, "ci95_low": -0.0643926050711, "ci95_high": 0.2211160178958,
        "p_value": 2 * (1 + 7 + 21) / 128,
    })
    assert all(type(value) in (int, float) for value in result.values())


@pytest.mark.parametrize("counts, low, high", [
    ((20, 12, 2, 16), 0.0562, 0.3292),
    ((0, 29, 1, 0), 0.6666, 0.9882),
    ((0, 30, 0, 0), 0.8395, 1.0),
    ((30, 0, 0, 24), -0.0358, 0.0358),
    ((54, 0, 0, 0), -0.0664, 0.0664),
    ((0, 0, 0, 54), -0.0664, 0.0664),
])
def test_newcombe_method_10_table_iii_and_swapped_labels(counts, low, high) -> None:
    # Newcombe (1998), Statistics in Medicine 17, 2635–2650, Table III.
    both, t, c, neither = counts
    effect = _effect(*counts)
    reverse = _effect(both, c, t, neither)
    assert (effect["ci95_low"], effect["ci95_high"]) == pytest.approx((low, high), abs=5e-5)
    assert reverse["ci95_low"] == pytest.approx(-effect["ci95_high"])
    assert reverse["ci95_high"] == pytest.approx(-effect["ci95_low"])
    assert reverse["delta"] == -effect["delta"]
    assert reverse["p_value"] == effect["p_value"]
    if t + c == 0:
        assert effect["p_value"] == 1


def test_sparse_pairs_and_invalid_inputs() -> None:
    assert _effect(0, 1, 0, 0)["p_value"] == 1
    assert _effect(0, 6, 0, 1)["p_value"] == 2 / 64
    for a, b in [([], []), ([True], [True, False]), ([[True]], [[False]]), ([1], [0])]:
        with pytest.raises(ValueError):
            paired_effect(np.array(a), np.array(b))


def test_holm_adjust_restores_order_and_handles_ties() -> None:
    assert holm_adjust([]) == []
    assert holm_adjust([0.021, 0.8, 0.01, 0.02, 0.8]) == pytest.approx([0.08, 1, 0.05, 0.08, 1])
    for p in [np.nan, -1e-9, 1.01]:
        with pytest.raises(ValueError):
            holm_adjust([p])


def test_schedule_heterogeneity_and_sparse_guard() -> None:
    positive = _effect(0, 30, 10, 60)
    negative = _effect(0, 10, 30, 60)
    # Two effects ±0.2 with sampling variances 36 / 9900 each. Q has one df.
    assert heterogeneity([positive, negative]) == pytest.approx(
        {"q": 22, "df": 1, "p_value": erfc(sqrt(11))}
    )
    assert heterogeneity([positive, positive])["p_value"] == pytest.approx(1)
    assert heterogeneity([positive]) is None
    assert heterogeneity([positive, negative, _effect(0, 9, 30, 61)]) is None
    assert heterogeneity([positive, _effect(0, 0, 0, 100)]) is None
