"""Audit the paired controls, guard decisions and replay from the v0.6 archive."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import DecoderConfig, ablation, make_guarded_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.benchmark import evaluate_pipeline_curve, save_benchmark_artifacts
from getqldpc.cli import build_parser

ROOT = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = ROOT / "guarded_v060"


@pytest.mark.archive
def test_guard_opt_in_and_isolated_controls():
    assert not build_parser().parse_args([]).guarded
    args = build_parser().parse_args(["--guarded", "--accuracy"])
    assert args.guarded and args.accuracy
    report = ablation._load_report(ARCHIVE)
    cfg = make_guarded_relay_lsd_config()
    methods = {k: DecoderConfig(**v) for k, v in report["configs"].items()}
    assert methods["guarded"] == methods["mean"] == cfg
    assert methods["accuracy"] == replace(cfg, fast_review_ratio=1.)
    assert methods["no_pulse"] == replace(cfg, cycle4_damping=0.)
    assert methods["unreviewed"] == replace(methods["accuracy"], review_candidates=False)
    _, graph = ablation._circuit(report, report["cells"][0])
    dec = {m: ablation._decoder(report, graph, m) for m in methods}
    for d in dec.values():
        np.testing.assert_array_equal(d.relay_gammas, dec["guarded"].relay_gammas)
        np.testing.assert_array_equal(d._plain_alphas, dec["guarded"]._plain_alphas)
    np.testing.assert_allclose(dec["mean"].var_alphas, dec["guarded"].var_alphas.mean())
    np.testing.assert_allclose(dec["no_pulse"].var_alphas, cfg.nms_alpha)


@pytest.mark.benchmark
def test_guarded_pipeline_warms_lsd_and_reports_withheld_changes(tmp_path):
    code = ablation.AVAILABLE_PRESETS["bb_18"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    cfg = make_guarded_relay_lsd_config()
    report = evaluate_pipeline_curve(
        "guarded", code, schedule, cfg, [.008], rounds=2, seed=43,
        max_shots=145, target_errors=200, batch_size=70, workers=2,
    )
    point = report.points[0]
    assert point.shots == 145 and cfg == make_guarded_relay_lsd_config()
    stats = point.adaptive_diagnostics
    assert 0 <= stats["review_withheld"] <= stats["review_ambiguous"] - stats["review_changed"]
    data, table = save_benchmark_artifacts([report], tmp_path)
    assert json.loads(data.read_text(encoding="utf-8"))[0]["points"][0]["adaptive_diagnostics"] == stats
    assert "Fast changes withheld" in table.read_text(encoding="utf-8")


@pytest.mark.archive
def test_calibration_only_scores_the_old_proposals():
    cal = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    old = json.loads((ROOT / "accuracy_v050" / "fast_bp.json").read_text(encoding="utf-8"))
    for i, cell in enumerate(old["cells"]):
        rows = [p for p in cal["proposals"] if p["cell"] == i]
        assert len(rows) == cell["changed"]
        assert all(p["seed"] in cell["sampler_seeds"] for p in rows)
        assert sum(p["before"] and not p["after"] for p in rows) == cell["effect"]["control_only"]
        assert sum(p["after"] and not p["before"] for p in rows) == cell["effect"]["treatment_only"]
    for trial in cal["trials"]:
        selected = [p for p in cal["proposals"] if p[trial["score"]] > trial["threshold"]]
        assert len(selected) == trial["changed"]
        assert sum(p["before"] and not p["after"] for p in selected) == trial["rescued"]
        assert sum(p["after"] and not p["before"] for p in selected) == trial["introduced"]


@pytest.mark.archive
def test_paired_effects_and_rejected_proposals():
    report = ablation._load_report(ARCHIVE)
    review = json.loads((ARCHIVE / "review.json").read_text(encoding="utf-8"))
    assert review["shots_sha256"] == report["shots_sha256"]
    cutoff = report["configs"]["guarded"]["fast_review_ratio"]
    dev = json.loads((ROOT / "accuracy_v050" / "fast_bp.json").read_text(encoding="utf-8"))
    seeds = {s for cell in dev["cells"] for s in cell["sampler_seeds"]}
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            assert seeds.isdisjoint(cell["sampler_seeds"])
            seeds.update(cell["sampler_seeds"])
            assert len(set(cell["decoder_seeds"])) == 4
            truth = data[f"{i}_obs"]
            pred = {m: data[f"{i}_{m}_pred"] for m in report["methods"]}
            errors = {m: np.any(p != truth, axis=1) for m, p in pred.items()}
            for m, effect in cell["effects"].items():
                expected = paired_effect(errors["guarded"], errors[m])
                assert summaries_match(effect, dict(expected, p_holm=effect["p_holm"]))
            assert not data[f"{i}_no_pulse_damped"].any()
            assert sum(e["treatment_only"] for e in cell["damping_by_seed"]) == cell["effects"]["no_pulse"]["treatment_only"]
            fast = (data[f"{i}_guarded_stage"] == 0) & (data[f"{i}_guarded_iterations"] < 10)
            ratio = data[f"{i}_guarded_fast_ratio"]
            np.testing.assert_array_equal(ratio > 0, fast & data[f"{i}_accuracy_changed"])
            np.testing.assert_array_equal(ratio > cutoff, fast & data[f"{i}_guarded_changed"])
            veto = (ratio > 0) & (ratio <= cutoff)
            np.testing.assert_array_equal(pred["guarded"][veto], pred["unreviewed"][veto])
            np.testing.assert_array_equal(pred["guarded"][~veto], pred["accuracy"][~veto])
            for m in ("accuracy", "guarded"):
                counts = review["fast_by_cell"][i][m]
                assert all(cell["fast"][m][k] == counts[k] for k in (
                    "shots", "errors_before", "errors_after", "introduced", "rescued", "changed", "wrong_to_wrong"
                ))
                assert counts["errors_after"] == errors[m][fast].sum()
                assert counts["introduced"] == (fast & ~errors["unreviewed"] & errors[m]).sum()
                if counts["changed"] == 0:
                    assert counts["harmful_share"] is None
    for family in (("accuracy",), ("no_pulse", "mean")):
        rows = [c["effects"][m] for c in report["cells"] for m in family]
        assert [e["p_holm"] for e in rows] == holm_adjust([e["p_value"] for e in rows])


@pytest.mark.archive
def test_guarded_decisions_cross_batch_boundaries_and_replay():
    report = ablation._load_report(ARCHIVE)
    cutoff = report["configs"]["guarded"]["fast_review_ratio"]
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, c in enumerate(report["cells"]):
            ratio = data[f"{i}_guarded_fast_ratio"]
            kept = np.flatnonzero(ratio > cutoff)
            vetoed = np.flatnonzero((ratio > 0) & (ratio <= cutoff))
            if len(kept) and len(vetoed):
                break
        else:
            pytest.fail("Expected both accepted and withheld changes")
        graph, syn, _ = ablation._recorded_inputs(report, c, data)
        ids = np.resize([kept[0], vetoed[-1]], 131)
        expected = data[f"{i}_guarded_pred"][ids]
    dec = ablation._decoder(report, graph, "guarded")
    try:
        out, t = dec.decode_batch(syn[ids], workers=3, trace=True)
        plain, totals = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(plain, out)
        np.testing.assert_array_equal(np.packbits(out, axis=1), expected)
        np.testing.assert_allclose(t.shot_fast_review_ratio, ratio[ids], rtol=1e-12)
        assert totals.shot_fast_review_ratio == []
        assert t.review_withheld == totals.review_withheld == 65
        assert t.review_changed == totals.review_changed == 66
        for j in (0, 1):
            pred, hard, stage, iters, _ = dec.decode_detailed(syn[ids[j]])
            np.testing.assert_array_equal(pred, out[j])
            np.testing.assert_array_equal((graph.h_dem @ hard) & 1, syn[ids[j]])
            assert stage == 0 and iters < 10
    finally:
        dec.close()
    shot = ablation.replay(ARCHIVE, cell_index=i, shot=int(vetoed[-1]), method="guarded")
    assert shot["decoders"]["guarded"]["review_withheld"]
    assert not shot["decoders"]["guarded"]["review_changed"]
