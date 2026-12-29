"""v1.0 Memory Relay-LSD opt-in and retry diagnostics."""

from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from getqldpc import ablation, cli
from getqldpc.benchmark import evaluate_pipeline_curve, save_benchmark_artifacts
from getqldpc.decoder import make_memory_relay_lsd_config, make_transfer_relay_lsd_config


def test_memory_cli_opt_in():
    parser = cli.build_parser()
    assert not parser.parse_args([]).memory


def test_memory_cli_uses_nominal_distance_without_changing_rounds(monkeypatch, tmp_path):
    result = Mock(stage1_history=[], stage2_history=[])
    result.optimized_schedule.params = {}
    result.summary_dict.return_value = {}
    monkeypatch.setattr(cli.JointCircuitDecoderOptimizer, "run", lambda self: result)
    evaluate = Mock(return_value=Mock(fitted_effective_distance=None))
    monkeypatch.setattr(cli, "evaluate_pipeline_curve", evaluate)
    monkeypatch.setattr(cli, "save_benchmark_artifacts", Mock(return_value=("data", "table")))
    monkeypatch.setattr(cli, "plot_codesign_comparison", Mock())
    assert cli.main(["--code", "bb_144", "--memory", "--transfer", "--rounds", "3",
                     "--output-dir", str(tmp_path)]) == 0
    transfer, memory = (call.kwargs for call in evaluate.call_args_list[-2:])
    assert transfer["decoder_config"].memory_distance == 0
    assert memory["decoder_config"].memory_distance == 12
    assert transfer["rounds"] == memory["rounds"] == 3
    assert transfer["schedule"] is memory["schedule"] is result.optimized_schedule


@pytest.mark.parametrize("code", ["bb_18", "hgp_58", "hgp_98"])
def test_memory_rejects_unsupported_codes_before_optimization(code, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--code", code, "--memory"])
    assert error.value.code == 2
    assert "--memory requires" in capsys.readouterr().err


@pytest.mark.benchmark
def test_memory_warms_lsd_and_reports_retries_only_for_enabled_preset(tmp_path):
    code = ablation.AVAILABLE_PRESETS["bb_36"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    reports = []
    for label, cfg in [("transfer", make_transfer_relay_lsd_config()),
                       ("memory", make_memory_relay_lsd_config(distance=code.nominal_distance))]:
        cfg = replace(cfg, bp_max_iter=0, relay_legs=0, shortlist_size=1)
        reports.append(evaluate_pipeline_curve(
            label, code, schedule, cfg, [.008], rounds=2, seed=43,
            max_shots=3, target_errors=4, batch_size=2,
        ))
    old, new = (r.points[0].adaptive_diagnostics for r in reports)
    assert "memory_retries" not in old
    assert isinstance(new["memory_retries"], int) and new["memory_retries"] > 0
    data, table = save_benchmark_artifacts(reports, tmp_path)
    stored = json.loads(data.read_text(encoding="utf-8"))
    assert stored[1]["points"][0]["adaptive_diagnostics"] == new
    markdown = table.read_text(encoding="utf-8")
    assert "Budget slots | OSD rank retries" in markdown
    assert f"| {old['budget_slots']} | — |" in markdown
    assert markdown.rstrip().endswith(f"| {new['budget_slots']} | {new['memory_retries']} |")
