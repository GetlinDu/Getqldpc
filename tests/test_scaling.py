"""Power-law fits and finite-size crossing checks on controlled binomial data."""

import json

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from getqldpc.scaling import analyze, crossing_resamples


def _report(first, second=(), shots=1000):
    cells = []
    for code, errors in (("bb_36", first), ("bb_144", second)):
        for i, count in enumerate(errors):
            cells.append(dict(code=code, p=.001 * 2**i, shots=shots,
                              noise="si1000", decoders={"transfer": {"failures": count}}))
    return dict(methods=["transfer"], fit_max_p=.004, cells=cells[::-1])


def test_binomial_scaling_fit_and_profile_endpoints():
    report = _report([10, 40, 160, 800])
    report["cells"].extend([dict(report["cells"][0], noise="uniform"),
                            dict(report["cells"][0], code="bb_72")])
    stats = analyze(report)
    json.dumps(stats, allow_nan=False)
    assert list(stats["transfer"]["fits"]) == ["bb_36"]
    fit = stats["transfer"]["fits"]["bb_36"]
    assert fit["status"] == "ok" and fit["points"] == 3 and fit["failures"] == 210
    assert fit["slope"] == pytest.approx(2.) and fit["d_eff"] == pytest.approx(4.)
    assert fit["ci95_low"] < fit["d_eff"] < fit["ci95_high"]
    y = np.array([10, 40, 160])

    def nll(q):
        return -np.sum(y * np.log(q) + (1000 - y) * np.log1p(-q))

    for d in (fit["ci95_low"], fit["ci95_high"]):
        ratios = np.array([.25, .5, 1.]) ** (d / 2)
        fit_nll = minimize_scalar(lambda a: nll(a * ratios), method="bounded", bounds=(0., 1.))
        assert 2 * (fit_nll.fun - nll(y / 1000)) == pytest.approx(chi2.ppf(.95, 1))


def test_zero_failure_rows_contribute_to_fit():
    fit = analyze(_report([0, 40, 160]))["transfer"]["fits"]["bb_36"]
    assert fit["points"] == 3 and fit["failures"] == 200
    assert fit["d_eff"] > 4.


@pytest.mark.parametrize("counts, reason", [
    ([1, 1, 5], "sparse"), ([0, 0, 100], "sparse"), ([30, 60], "sparse"),
    ([30, 60, 700], "saturated"), ([30, 20, 10], "nonincreasing"), ([40, 40, 40], "nonincreasing"),
])
def test_unreliable_distances_are_withheld(counts, reason):
    fit = analyze(_report(counts))["transfer"]["fits"]["bb_36"]
    assert fit["status"] == reason
    assert fit["d_eff"] is fit["ci95_low"] is fit["ci95_high"] is None


def test_crossing_uses_log_grid_and_flags_overlapping_intervals():
    crossing, = analyze(_report([100, 150], [50, 200]))["transfer"]["crossings"]
    assert crossing["codes"] == ["bb_36", "bb_144"]
    assert crossing["bracket"] == [.001, .002]
    assert crossing["p"] == pytest.approx(.001 * np.sqrt(2))
    assert crossing["status"] == "resolved"
    uncertain, = analyze(_report([5, 10, 14], [4, 10, 15]))["transfer"]["crossings"]
    assert uncertain["status"] == "uncertain" and uncertain["p"] == .002


@pytest.mark.parametrize("other, status", [
    ([0, 5, 14], "unbracketed"), ([0, 10, 15], "unbracketed"), ([1, 8, 17], "multiple"),
])
def test_no_threshold_from_ties_extrapolation_or_multiple_crossings(other, status):
    row, = analyze(_report([0, 10, 15], other))["transfer"]["crossings"]
    assert row["p"] is row["bracket"] is None
    assert row["status"] == status


def test_duplicate_grid_points_and_invalid_counts_are_rejected():
    report = _report([50, 70, 90])
    report["cells"].append(report["cells"][0])
    with pytest.raises(ValueError):
        analyze(report)
    with pytest.raises(ValueError):
        analyze(_report([1001]))
    with pytest.raises(ValueError):
        analyze(_report([2.5]))


def test_crossing_resamples_keep_the_same_shots_for_both_decoders():
    report = _report([10, 100, 200], [1, 30, 380])
    report["methods"] = ["base", "transfer"]
    for cell in report["cells"]:
        cell["decoders"]["base"] = cell["decoders"]["transfer"]
        n = cell["decoders"]["base"]["failures"]
        cell["effects"] = {"base": dict(both_failed=n, control_only=0, treatment_only=0)}
    report["scaling"] = analyze(report)
    result = crossing_resamples(report, draws=300)
    pair, = result["pairs"]
    assert pair["retained"] > 290
    assert pair["delta_quantiles"] == [0., 0.]
    report["scaling"]["base"]["crossings"][0]["bracket"] = None
    assert not crossing_resamples(report, draws=50)["pairs"]
