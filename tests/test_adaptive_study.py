"""Check adaptive diagnostics, archived comparisons and replay integrity."""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from getqldpc import CoDesignedQLDPCDecoder, ablation, make_adaptive_relay_lsd_config
from getqldpc.ablation_stats import paired_effect
from getqldpc.archive import summaries_match
from getqldpc.benchmark import bp_risk_metrics, evaluate_pipeline_curve, save_benchmark_artifacts
from getqldpc.cli import build_parser

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "adaptive_v040"


def test_screening_excludes_postprocessing_and_handles_empty_denominators():
    result = bp_risk_metrics([0, 1, 0, 1, 2, 2], [1, 0, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0])
    assert result == dict(tp=1, fn=1, fp=1, tn=1, precision=.5, recall=.5)
    empty = bp_risk_metrics([0, 2], [0, 1], [0, 1])
    assert empty["precision"] is None and empty["recall"] is None
    with pytest.raises(ValueError, match="per shot"):
        bp_risk_metrics([0, 1], [True], [0, 1])


@pytest.mark.benchmark
def test_cli_opt_in_and_multibatch_diagnostics(tmp_path):
    assert not build_parser().parse_args([]).adaptive
    assert build_parser().parse_args(["--adaptive"]).adaptive
    code = ablation.AVAILABLE_PRESETS["bb_18"]()
    params = dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1])
    schedule = ablation.build_bb_algebraic_schedule(code, **params)
    cfg = make_adaptive_relay_lsd_config()
    pipeline = evaluate_pipeline_curve(
        "adaptive", code, schedule, cfg, [.008], rounds=2, seed=43, workers=2,
        max_shots=145, target_errors=200, batch_size=70,
    )
    point = pipeline.points[0]
    circuit, graph = ablation._circuit(
        dict(code="bb_18", basis="Z", rounds=2, noise="si1000"), dict(params=params, p=.008)
    )
    sampler = circuit.compile_detector_sampler(seed=1043)
    # Preserve the sampler call sizes, but decode the concatenation with one worker.
    batches = [sampler.sample(shots=n, separate_observables=True) for n in (70, 70, 5)]
    syn, truth = map(np.concatenate, zip(*batches))
    pred, stats = CoDesignedQLDPCDecoder(graph, cfg, seed=43).decode_batch(syn, trace=True)
    errors = (pred != truth).any(axis=1)
    assert point.shots == 145 and point.logical_failures == errors.sum()
    metrics = point.adaptive_diagnostics
    assert metrics["risk"] == bp_risk_metrics(stats.shot_stages, stats.shot_bp_risk, errors)
    for field in ("damped_sweeps", "shortened_legs", "local_eliminations",
                  "local_elimination_columns", "local_solves_skipped", "global_fallbacks"):
        assert metrics[field] == getattr(stats, field)
    data, table = save_benchmark_artifacts([pipeline], tmp_path)
    assert json.loads(data.read_text(encoding="utf-8"))[0]["points"][0]["adaptive_diagnostics"] == metrics
    assert "BP recall" in table.read_text(encoding="utf-8")


@pytest.mark.archive
def test_archived_adaptive_effects_and_elimination_budget():
    report = ablation._load_report(ARCHIVE)
    cal = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    assert cal["selected"] == report["configs"]["adaptive"]
    seeds = set(cal["sampler_seeds"])
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            assert seeds.isdisjoint(cell["sampler_seeds"])
            seeds.update(cell["sampler_seeds"])
            d = cell["decoders"]
            a = d["adaptive"]
            assert a["local_eliminations"] + a["local_solves_skipped"] == d["full_lsd"]["local_eliminations"]
            assert a["global_fallbacks"] == d["full_lsd"]["global_fallbacks"]
            for field in ("pred", "stage", "iterations", "max_cluster", "damped"):
                np.testing.assert_array_equal(data[f"{i}_adaptive_{field}"], data[f"{i}_full_lsd_{field}"])
            errors = {m: (data[f"{i}_{m}_pred"] != data[f"{i}_obs"]).any(axis=1) for m in d}
            for key, ref in (("effect", "off"), ("pulse_effect", "handoff")):
                effect = cell[key]
                assert summaries_match(effect, dict(paired_effect(errors["adaptive"], errors[ref]), p_holm=effect["p_holm"]))
            stage = data[f"{i}_adaptive_stage"]
            assert a["risk"] == bp_risk_metrics(stage, data[f"{i}_adaptive_risk"], errors["adaptive"])
            assert a["damped_sweeps"] == data[f"{i}_adaptive_damped"].sum()
            assert not data[f"{i}_handoff_damped"].any()


@pytest.mark.archive
def test_failure_transitions_reproduce_archived_discordant_counts():
    analyze = run_path(str(ARCHIVE.parents[1] / "benchmarks" / "analyze_adaptive.py"))["analyze"]
    summary = analyze(ARCHIVE)
    assert json.loads(json.dumps(summary)) == json.loads((ARCHIVE / "failures.json").read_text())
    cells = ablation._load_report(ARCHIVE)["cells"]
    for ref, effect in (("off", "effect"), ("handoff", "pulse_effect")):
        matrix = summary["transitions"][ref]
        assert np.sum(matrix["rescued"]) == sum(c[effect]["control_only"] for c in cells)
        assert np.sum(matrix["introduced"]) == sum(c[effect]["treatment_only"] for c in cells)
    exits = summary["exits"]
    assert sum(s["shots"] for s in exits.values()) == summary["shots"]
    assert exits["post"]["flagged"] == 0
    assert exits["bp"]["failures"] + exits["relay"]["failures"] == sum(
        summary["risk"][k] for k in ("tp", "fn")
    )


@pytest.mark.archive
def test_replay_rejects_missing_or_truncated_flags(monkeypatch):
    decode = ablation._decode
    for malformed in ("fields", "shape"):
        def changed(*args):
            trace = decode(*args)
            if malformed == "fields":
                del trace["risk"]
            else:
                trace["risk"] = trace["risk"][:1]
            return trace

        monkeypatch.setattr(ablation, "_decode", changed)
        with pytest.raises(ValueError, match=f"trace {malformed}"):
            ablation.replay(ARCHIVE, cell_index=0, method="adaptive")
