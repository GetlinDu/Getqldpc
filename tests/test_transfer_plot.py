"""Render sparse log-scale data, including a zero count and untimed points."""

import numpy as np

from getqldpc.ablation_stats import paired_effect
from getqldpc.benchmark import wilson_ci95
from getqldpc.scaling import analyze
from getqldpc.transfer_plot import plot_diagnostics, plot_report


def test_transfer_plot_sparse_rates(tmp_path):
    methods = ["calibrated", "transfer"]
    cells, groups = [], {}
    for code in ("bb_36", "bb_90", "bb_144"):
        for failures, p in enumerate((.002, .004)):
            low, high = wilson_ci95(failures, 64)
            point = dict(failures=failures, ler=failures / 64, ci95_low=low, ci95_high=high)
            if failures:
                point["us_per_shot"] = 50.
            cells.append(dict(code=code, p=p, noise="si1000", shots=64, decoders=dict.fromkeys(methods, point)))
        errors = np.arange(128) < 1
        groups[code] = dict(shots=128, decoders=dict.fromkeys(methods, dict(failures=1)),
                            effects={"calibrated": paired_effect(errors, errors)})
    errors = np.arange(384) < 3
    pooled = dict(shots=384, decoders=dict.fromkeys(methods, dict(failures=3)),
                  effects={"calibrated": paired_effect(errors, errors)})
    report = dict(cells=cells, pooled=pooled, by_code=groups, fit_max_p=.004, methods=methods)
    report["scaling"] = analyze(report)
    path = tmp_path / "comparison.png"
    plot_report(report, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_diagnostics_plot_equal_counts_and_missing_estimates(tmp_path):
    stats = dict(solved=9, calibrated=dict(brier=.03, ece=.012), transfer=dict(brier=.02, ece=.01))
    empty = dict(solved=0, calibrated=None, transfer=None)
    group = dict(budget_slots=20, expanded=2,
                 decoders={k: dict(failures=3) for k in ("bp", "balanced", "prior")})
    diagnostics = dict(shots_sha256="test", by_code=dict(bb_36=empty, bb_144=stats), pooled=stats)
    budget = dict(shots_sha256="test", by_code=dict(bb_36=group, bb_144=group), pooled=group)
    path = tmp_path / "diagnostics.png"
    plot_diagnostics(diagnostics, budget, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
