"""The memory figure pools observations within each round policy only."""

import numpy as np
import pytest

from getqldpc.ablation_stats import paired_effect
from getqldpc.memory_plot import _rows, plot_report


def test_arm_timing_weighting_and_zero_failures(tmp_path):
    cells, arms = [], {}
    for arm, rounds in (("fixed", 3), ("scaled", 12)):
        for shots, p, time in ((50, .002, 100.), (150, .003, 500.)):
            times = {"transfer": {"us_per_shot": time}, "memory": {"us_per_shot": time / 2}}
            cells.append(dict(arm=arm, rounds=rounds, code="bb_144", shots=shots, p=p, decoders=times))
        ok = np.zeros(200, dtype=bool)
        stats = dict(shots=len(ok), decoders=dict.fromkeys(times, {"failures": 0}),
                     effects={"transfer": paired_effect(ok, ok)})
        arms[arm] = dict(by_code={"bb_144": stats}, pooled=stats)
    report = dict(cells=cells, arms=arms)
    fixed, scaled = _rows(report)
    assert fixed[2][0][0] == "BB-144  ·  3r"
    assert scaled[2][0][0] == "BB-144  ·  12r"
    np.testing.assert_allclose(scaled[2][-1][2], [400., 200.])
    path = tmp_path / "comparison.png"
    plot_report(report, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    cells[0]["shots"] += 1
    with pytest.raises(ValueError, match="Shot counts"):
        plot_report(report, path)
