"""Finite-size inference on synthetic binomial curves with a known crossing."""

import json

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

from getqldpc.finite_size import analyze_finite_size


def _grid(shots=50000, pc=.006, power=1.2, slope=6., offset=0.):
    rows = []
    for code, d in (("bb_72", 6), ("bb_144", 12), ("bb_288", 18)):
        for p in (.005, .0055, .006, .0065, .007):
            x = (d / 12)**power * np.log(p / pc)
            probability = expit(-1.2 + slope * x + offset * (d == 12))
            rows.append(dict(code=code, distance=d, p=p, shots=shots, failures=round(shots * probability)))
    return rows


def test_joint_likelihood_profiles_and_sensitivity():
    cells = _grid()
    # Different shot budgets must not give all grid points equal weight.
    for i, row in enumerate(cells):
        row["shots"] *= 1 + i % 3
        row["failures"] *= 1 + i % 3
    report = analyze_finite_size(cells[::-1])
    json.dumps(report, allow_nan=False)
    fit = report["joint"]
    assert fit["status"] == "ok" and fit["dof"] == 11
    assert fit["pc"] == pytest.approx(.006, rel=1e-4)
    assert fit["nu"] == pytest.approx(1 / 1.2, rel=1e-4)
    assert fit["intercept"] == pytest.approx(-1.2, rel=1e-4)
    assert fit["slope"] == pytest.approx(6., rel=1e-4)
    assert fit["deviance"] < .001 and fit["gof_p"] > .99
    assert len(report["crossings"]) == 3
    assert all(c["p"] == .006 and c["status"] == "resolved" for c in report["crossings"])
    assert report["sensitivity"]["drop_low"]["range"] == [.0055, .007]
    assert report["sensitivity"]["drop_high"]["range"] == [.005, .0065]
    for subfit in report["sensitivity"].values():
        assert subfit["points"] == 12 and subfit["pc"] == pytest.approx(.006, rel=1e-4)

    # Independently refit each endpoint using unscaled rates and no gradient.
    y, n, p, d = np.array([(c["failures"], c["shots"], c["p"], c["distance"]) for c in cells]).T

    def nll(theta):
        a, b, nu, pc = theta
        eta = a + b * (d / 12)**(1 / nu) * np.log(p / pc)
        return n @ np.logaddexp(0., eta) - y @ eta

    theta = np.array([fit[k] for k in ("intercept", "slope", "nu", "pc")])
    for i, key in ((2, "nu"), (3, "pc")):
        bounds = fit[key + "_ci95"]
        assert bounds[0] < fit[key] < bounds[1]
        for value in bounds:
            prof = minimize(lambda v: nll(np.insert(v, i, value)), np.delete(theta, i),
                            method="Nelder-Mead", options={"xatol": 1e-9})
            assert 2 * (prof.fun - nll(theta)) == pytest.approx(chi2.ppf(.95, 1), abs=1e-5)


@pytest.mark.parametrize("options, status", [
    (dict(shots=64), "sparse"), (dict(slope=0.), "unidentified"),
    (dict(pc=.0075), "unbracketed"), (dict(power=5.), "boundary"),
    (dict(power=.01), "unidentified"), (dict(offset=.9), "rejected"),
])
def test_no_threshold_from_poor_or_unidentified_fits(options, status):
    fit = analyze_finite_size(_grid(**options))["joint"]
    assert fit["status"] == status
    assert fit["pc"] is fit["nu"] is fit["pc_ci95"] is fit["nu_ci95"] is None
    if status == "rejected":
        assert fit["gof_p"] < .05


def test_distance_includes_zero_and_critical_fit_uses_only_common_grid():
    rows = _grid()[:-1]
    for p, y in zip([.0025, .003, .0035, .004], [0, 8, 21, 59]):
        rows.append(dict(code="bb_288", distance=18, shots=2000, p=p, failures=y))
    out = analyze_finite_size(rows)
    assert out["joint"]["points"] == 12
    assert out["joint"]["range"] == [.005, .0065]
    main = out["fits"]["bb_288"]
    assert main["points"] == 4 and main["failures"] == 88 and main["d_eff"] > 0.
    sub = out["fit_sensitivity"]["bb_288"]
    assert sub["points"] == 3 and sub["failures"] == 29
    assert analyze_finite_size(rows[:10])["joint"]["status"] == "sparse"


@pytest.mark.parametrize("bad", [
    {}, {"p": 0.}, {"shots": 0}, {"failures": -1}, {"failures": 3.5}, {"distance": 8},
    {"noise": "uniform"}, {"rounds": 7},
])
def test_invalid_or_incomparable_cells_are_rejected(bad):
    rows = _grid()
    if bad:
        rows[-1].update(bad)
    else:
        rows.append(rows[0])
    with pytest.raises(ValueError):
        analyze_finite_size(rows)
