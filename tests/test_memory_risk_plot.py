"""The BB-144 risk plot compares predictions on the same initial OSD solutions."""

from matplotlib.figure import Figure
import numpy as np
import pytest

from getqldpc.memory_risk_plot import plot_risk


def test_matched_risk_plot_includes_zero_errors_and_separates_rounds(monkeypatch, tmp_path):
    fixed = dict(code="bb_144", arm="fixed", rounds=3, p=.002, solved=100, wrong=0,
                 wilson95=[0., .037], transfer={"mean": .15}, memory={"mean": .025})
    scaled = dict(fixed, arm="scaled", rounds=12, wrong=5, memory={"mean": 1e-7}, wilson95=[.022, .112])
    empty = dict(fixed, p=.003, solved=0, transfer=None, memory=None)
    cells = [scaled, dict(code="bb_36"), empty, fixed]
    fig = Figure()
    monkeypatch.setattr("getqldpc.memory_risk_plot.Figure", lambda **kwargs: fig)
    path = tmp_path / "risk.png"
    plot_risk(dict(cells=cells), path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    short, long = fig.axes
    labels = [t.get_text() for t in fig.texts]
    assert "0 / 100" in labels and "No solved lists" in labels
    assert "0.000%" in labels and "5.000%" in labels and "<0.001%" in labels
    np.testing.assert_allclose(short.collections[0].get_segments()[0][:, 0], fixed["wilson95"])
    np.testing.assert_allclose(long.collections[0].get_segments()[0][:, 0], scaled["wilson95"])
    np.testing.assert_allclose([bar.get_width() for bar in short.patches], [.15, .025])
    assert short.get_xlim() == long.get_xlim()
    assert short.get_xlim()[0] < 0 < .15 < short.get_xlim()[1]


def test_risk_plot_requires_bb144(tmp_path):
    with pytest.raises(ValueError, match="BB-144"):
        plot_risk(dict(cells=[dict(code="bb_90")]), tmp_path / "risk.png")
