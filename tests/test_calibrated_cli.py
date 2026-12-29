"""v0.8 opt-in and benchmark telemetry."""

from dataclasses import replace
import json

import pytest

from getqldpc import ablation, make_calibrated_relay_lsd_config
from getqldpc.benchmark import evaluate_pipeline_curve, save_benchmark_artifacts
from getqldpc.cli import build_parser


def test_calibrated_cli_opt_in():
    parser = build_parser()
    assert not parser.parse_args([]).calibrated
    args = parser.parse_args(["--posterior", "--calibrated", "--code", "bb_144", "--noise-model", "uniform"])
    assert args.posterior and args.calibrated


@pytest.mark.benchmark
def test_calibrated_pipeline_warms_lsd_and_reports_expansions(tmp_path):
    code = ablation.AVAILABLE_PRESETS["bb_18"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    # Force nonzero syndromes through a short first list in several batches.
    cfg = replace(make_calibrated_relay_lsd_config(), bp_max_iter=0, relay_legs=0, shortlist_size=1)
    report = evaluate_pipeline_curve(
        "calibrated", code, schedule, cfg, [.008], rounds=2, seed=43,
        max_shots=13, target_errors=20, batch_size=5,
    )
    point = report.points[0]
    stats = point.adaptive_diagnostics
    assert point.shots == 13 and 5 < stats["candidate_expansions"] <= point.shots
    data, table = save_benchmark_artifacts([report], tmp_path)
    assert json.loads(data.read_text(encoding="utf-8"))[0]["points"][0]["adaptive_diagnostics"] == stats
    markdown = table.read_text(encoding="utf-8")
    assert "Candidate expansions" in markdown
    assert markdown.rstrip().endswith(f"| {stats['candidate_expansions']} |")
