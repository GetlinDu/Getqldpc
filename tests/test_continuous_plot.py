"""Window timing units and statistical safeguards in the v1.2 figures."""

from matplotlib.figure import Figure
import numpy as np
import pytest

from getqldpc.ablation_stats import paired_effect
from getqldpc.benchmark import wilson_ci95
from getqldpc.continuous_plot import _comparison, _curves, _joint_fit, plot_continuous, plot_followup, plot_scaling
from getqldpc.finite_size import analyze_finite_size


def test_window_width_share_includes_short_tail_and_times_use_ms(tmp_path):
    cell = dict(code="bb_288", p=.003, rounds=18, shots=10, widths={"6": 41, "8": 9, "5": 10},
                failures=dict(fixed=2, adaptive=1), us_per_shot=dict(fixed=16000, adaptive=18000),
                effect=paired_effect(np.arange(10) < 1, np.arange(10) < 2))
    assert _comparison(cell, 8) == pytest.approx((.15, 16, 18, .125))
    path = tmp_path / "comparison.png"
    plot_continuous(dict(cells=[cell], min_width=6, max_width=8), path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="windows"):
        _comparison(dict(cell, widths={"8": 1}), 8)


def test_zero_failure_limits_do_not_enter_the_measured_curve(tmp_path):
    cells = [dict(code=code, distance=d, shots=1000, p=p, failures=k)
             for code, d in (("bb_144", 12), ("bb_288", 18))
             for p, k in ((.004, 10), (.003, 0))]
    ax = Figure().subplots()
    _curves(ax, cells, .004)
    for line in ax.lines[:2]:
        np.testing.assert_allclose(line.get_ydata(), [np.nan, .01])
    assert len(ax.lines[2:]) == 2
    for limit in ax.lines[2:]:
        assert limit.get_marker() == "v"
        np.testing.assert_allclose(limit.get_ydata(), [wilson_ci95(0, 1000)[1]])
    scaling = analyze_finite_size(cells)
    path = tmp_path / "scaling.png"
    plot_scaling(dict(rounds=3, fit_max_p=.004, cells=cells, scaling=scaling,
                      extended_fits=scaling["fits"], extended_max_p=.0045), path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_followup_keeps_zero_rates_and_unbracketed_pairs(tmp_path):
    cells = [dict(code=code, distance=d, shots=200, p=p, failures=k)
             for code, d, counts in (("bb_72", 6, [10, 50]), ("bb_144", 12, [2, 60]), ("bb_288", 18, [0, 15]))
             for p, k in zip((.0065, .008), counts)]
    scaling = analyze_finite_size(cells, crossing_range=(.0065, .008))
    assert [x["p"] is None for x in scaling["crossings"]] == [False, True, True]
    ax = Figure().subplots()
    _curves(ax, cells)
    assert ax.get_yscale() == "linear"
    assert ax.containers[-1].lines[0].get_ydata()[0] == 0.
    path = tmp_path / "followup.png"
    plot_followup(dict(rounds=3, cells=cells, scaling=scaling), path)
    assert path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("status", ["ok", "rejected", "unidentified", "boundary", "sparse"])
def test_crossing_is_only_shown_after_checks_pass(status):
    fit = dict(status=status, pc=.0062, pc_ci95=[.006, .0064], range=[.005, .007], gof_p=.12)
    fig = Figure()
    _joint_fit(fig, dict(joint=fit, sensitivity={}))
    labels = [label.get_text() for label in fig.texts]
    assert ("0.620%" in labels) == (status == "ok")
    assert any("0.640%" in label for label in labels) == (status == "ok")
