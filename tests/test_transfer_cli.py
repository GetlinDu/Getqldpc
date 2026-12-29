"""Public transfer preset and extra-search budget reporting."""

from dataclasses import replace
import json

import pytest

from getqldpc import ablation, make_calibrated_relay_lsd_config, make_transfer_relay_lsd_config
from getqldpc.benchmark import evaluate_pipeline_curve, save_benchmark_artifacts
from getqldpc.cli import build_parser


def test_transfer_cli_opt_in():
    parser = build_parser()
    assert not parser.parse_args([]).transfer
    args = parser.parse_args(["--calibrated", "--transfer", "--code", "bb_144"])
    assert args.calibrated and args.transfer
    assert make_transfer_relay_lsd_config().transfer_strategy == "balanced"
    assert make_calibrated_relay_lsd_config().transfer_strategy == "off"


@pytest.mark.benchmark
def test_transfer_reports_extra_search_budget_only_for_enabled_preset(tmp_path):
    code = ablation.AVAILABLE_PRESETS["bb_18"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    reports = []
    for name, cfg in [("calibrated", make_calibrated_relay_lsd_config()),
                      ("transfer", make_transfer_relay_lsd_config())]:
        # Force nonzero syndromes through the shortlist and LSD warm-up paths.
        cfg = replace(cfg, bp_max_iter=0, relay_legs=0, shortlist_size=1)
        reports.append(evaluate_pipeline_curve(
            name, code, schedule, cfg, [.008], rounds=2, seed=43,
            max_shots=13, target_errors=20, batch_size=5,
        ))
    old, new = (r.points[0].adaptive_diagnostics for r in reports)
    assert "budget_slots" not in old
    assert isinstance(new["budget_slots"], int) and new["budget_slots"] > 0
    data, table = save_benchmark_artifacts(reports, tmp_path)
    stored = json.loads(data.read_text(encoding="utf-8"))
    assert stored[1]["points"][0]["adaptive_diagnostics"] == new
    markdown = table.read_text(encoding="utf-8")
    assert "Budget slots" in markdown
    assert markdown.rstrip().endswith(f"| {new['budget_slots']} |")
