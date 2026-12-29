"""Regression tests for decoder trial budgets and coherent baseline reuse."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from getqldpc import cli
from getqldpc.codes import build_generalized_bicycle_code
from getqldpc.codesign import CoDesignConfig, JointCircuitDecoderOptimizer
from getqldpc.decoder import CoDesignedQLDPCDecoder


@pytest.mark.parametrize("trials,second_budget", [(1, 1), (2, 2), (6, 3)])
def test_decoder_trial_budget_for_multiple_circuits(trials: int, second_budget: int) -> None:
    code = build_generalized_bicycle_code(5, [0, 1], [0, 2])
    config = CoDesignConfig(
        rounds=1,
        stage1_budget=4,
        top_k_circuits=2,
        stage2_decoder_trials=trials,
        validation_shots=4,
    )
    result = JointCircuitDecoderOptimizer(code, config).run()
    assert result.baseline_coherent_encoder is None
    assert [(row["circuit_rank"], row["decoder_idx"]) for row in result.stage2_history] == [
        (rank, idx) for rank, budget in enumerate((trials, second_budget)) for idx in range(budget)
    ]
    if trials == 1:
        assert result.optimized_decoder_config.cycle4_damping == 0.08
    else:
        for rank in (0, 1):
            rows = [r for r in result.stage2_history if r["circuit_rank"] == rank]
            assert [r["cycle4_damping"] for r in rows[:2]] == [0.12, 0.0]
            for key in ("nms_alpha", "bp_damping", "relay_legs", "decoder_seed"):
                assert rows[0][key] == rows[1][key]


def test_damping_comparison_reuses_syndromes_and_relay_weights(monkeypatch) -> None:
    seen = []
    decode = CoDesignedQLDPCDecoder.decode_batch

    def record_batch(self, syndromes, *, workers):
        assert workers == 2
        seen.append((self.config, syndromes.copy(), self.relay_gammas.copy()))
        return decode(self, syndromes, workers=workers)

    monkeypatch.setattr(CoDesignedQLDPCDecoder, "decode_batch", record_batch)
    code = build_generalized_bicycle_code(5, [0, 1], [0, 2])
    config = CoDesignConfig(
        rounds=1, stage1_budget=4, top_k_circuits=1, stage2_decoder_trials=2,
        validation_shots=96, workers=2,
    )
    result = JointCircuitDecoderOptimizer(code, config).run()
    (damped, syn_a, weights_a), (plain, syn_b, weights_b) = seen
    assert plain == replace(damped, cycle4_damping=0.0)
    np.testing.assert_array_equal(syn_a, syn_b)
    np.testing.assert_array_equal(weights_a, weights_b)
    winner = min(result.stage2_history, key=lambda row: row["joint_loss"])
    assert result.optimized_decoder_config == seen[winner["decoder_idx"]][0]


@pytest.mark.benchmark
def test_cli_reuses_coherent_baseline_and_reference_p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use a small code to exercise real optimization and benchmark compilation.
    monkeypatch.setitem(
        cli.AVAILABLE_PRESETS, "mini", lambda: build_generalized_bicycle_code(5, [0, 1], [0, 2])
    )
    monkeypatch.setattr(
        cli, "plot_codesign_comparison", lambda reports, output_path, **kw: output_path
    )
    results = []
    run = JointCircuitDecoderOptimizer.run

    def capture_result(optimizer):
        result = run(optimizer)
        results.append(result)
        return result

    monkeypatch.setattr(JointCircuitDecoderOptimizer, "run", capture_result)
    with patch.object(cli, "evaluate_pipeline_curve", wraps=cli.evaluate_pipeline_curve) as evaluate:
        assert cli.main([
            "--code", "mini", "--encoding-mode", "coherent_verified",
            "--rounds", "1", "--stage1-budget", "4", "--stage2-trials", "2",
            "--val-shots", "4", "--max-shots", "4", "--p-values", "0.003", "0.001",
            "--workers", "2", "--output-dir", str(tmp_path),
        ]) == 0

    (result,) = results
    first, second, optimized = evaluate.call_args_list
    assert result.baseline_coherent_encoder is not None
    assert first.kwargs["coherent_encoder"] is result.baseline_coherent_encoder
    assert second.kwargs["coherent_encoder"] is result.baseline_coherent_encoder
    assert optimized.kwargs["coherent_encoder"] is result.optimized_coherent_encoder

    stem = "mini_coherent_verified_si1000"
    trace = json.loads((tmp_path / f"{stem}_optimization_trace.json").read_text(encoding="utf-8"))
    reports = json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8"))
    summary = trace["summary"]
    assert summary["reference_p"] == pytest.approx(0.002)
    for label, report in zip(("baseline", "baseline", "optimized"), reports, strict=True):
        topology = report["topology_at_ref_p"]
        assert report["workers"] == 2
        for point in report["points"]:
            assert 0 < point["decode_us_per_shot"] <= point["us_per_shot"]
            assert 0 <= point["shot_max_cluster_p99"] <= point["cluster_max_size"]
        assert summary["reference_p"] == report["reference_p"]
        assert summary[f"{label}_w4_hazards"] == topology["w4_logical_count"]
        assert not topology["w4_truncated"]
        assert summary[f"{label}_depth"] == report["schedule_depth"] == topology["circuit_depth"]
        assert summary[f"{label}_4cycles"] == topology["total_4cycles"]
        expected = result.baseline_topology if label == "baseline" else result.optimized_topology
        assert topology["weighted_4cycle_score"] == pytest.approx(expected.weighted_4cycle_score)
