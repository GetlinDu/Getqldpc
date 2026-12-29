"""The v1.1 figures use paired counts and retain sparse and single-rate settings."""

import numpy as np
import pytest

from getqldpc.ablation_stats import paired_effect
from getqldpc.refined_plot import _performance_rows, plot_crossings, plot_performance, plot_report
from getqldpc.scaling import analyze


def _report(series):
    def summary(old, new):
        return dict(shots=len(old), effects={"memory": paired_effect(new, old)}, decoders={
            "memory": dict(failures=int(old.sum())), "refined": dict(failures=int(new.sum())),
        })

    report = dict(methods=["memory", "refined"], cells=[], by_code={}, fit_max_p=.004, rounds=3)
    cases = []
    for code, counts in series.items():
        group = []
        for i, count in enumerate(counts):
            x = np.arange(500 * (i + 1))
            pair = x < count, x < max(0, count - 1)
            group.append(pair)
            cell = summary(*pair)
            cell.update(p=.002 + i * .001, code=code, noise="si1000")
            cell["decoders"]["memory"]["us_per_shot"] = 100. * (i + 1)
            cell["decoders"]["refined"]["us_per_shot"] = 150.
            report["cells"].append(cell)
        report["by_code"][code] = summary(*(np.concatenate(a) for a in zip(*group)))
        cases.extend(group)
    report["pooled"] = summary(*(np.concatenate(a) for a in zip(*cases)))
    report["cells"].reverse()
    report["scaling"] = analyze(report)
    return report


def test_refined_tables_pool_by_shot_and_keep_single_rate_control():
    report = _report({"bb_72": [3], "bb_36": [1, 4]})
    rows = list(_performance_rows(report))
    assert [row[0] for row in rows] == ["BB-36", "", "", "BB-72", "Overall"]
    assert [rows[i][1]["p"] for i in (1, 2)] == [.002, .003]
    np.testing.assert_allclose(rows[0][2], [500 / 3, 150.])
    np.testing.assert_allclose(rows[-1][2], [150., 150.])
    report["pooled"]["shots"] += 1
    with pytest.raises(ValueError, match="shot count"):
        list(_performance_rows(report))


@pytest.mark.parametrize("series", [
    {"bb_144": [0]},
    {"bb_36": [15, 60, 170, 390], "bb_90": [0, 15, 220, 650], "bb_144": [0, 0, 3, 400]},
])
def test_render_sparse_and_fitted_scaling_with_paired_timings(tmp_path, series):
    report = _report(series)
    for plot in (plot_report, plot_performance, plot_crossings):
        path = tmp_path / f"{plot.__name__}.png"
        plot(report, path)
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
