"""Audit the fixed design and figures from held-out paired shots."""

from dataclasses import asdict
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from getqldpc import ablation, make_transfer_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.scaling import analyze

pytestmark = pytest.mark.archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/transfer_v090"
diagnostics = run_path(str(ROOT / "benchmarks/analyze_transfer.py"))


def test_frozen_setup_and_disjoint_training_seeds():
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    report = ablation._load_report(ARCHIVE)
    assert report["methods"] == ["calibrated", "transfer"]
    assert report["versions"]["calibrated"] == "0.8.0" and report["getqldpc"] == "0.9.0"
    source = ablation._load_report(ROOT / "results/calibrated_v080")
    assert report["configs"]["calibrated"] == source["configs"]["calibrated"]
    assert dict(report["configs"]["transfer"], memory_distance=0, refine_recovery=False) == asdict(make_transfer_relay_lsd_config())
    assert (report["basis"], report["rounds"], report["noise"]) == ("Z", 3, "si1000")
    assert report["fit_max_p"] == .004
    assert len(fit["cells"]) == 15 and fit["shots_per_cell"] == 4096
    assert sum(c["solved"] for c in fit["cells"]) == fit["solved"]
    assert sum(c["wrong"] for c in fit["cells"]) == fit["wrong"]
    assert report["shots_per_seed"] == 512
    used = {c[k] for c in fit["cells"] for k in ("sampler_seed", "decoder_seed")}
    assert len(used) == 30
    relay = report["cells"][0]["decoder_seeds"]
    assert len(set(relay)) == 2 and used.isdisjoint(relay)
    used.update(relay)
    rates = [.002, .0028, .0034, .004, .005, .0065, .008, .01]
    assert [(c["code"], c["p"]) for c in report["cells"]] == [
        (code, p) for code in ("bb_36", "bb_90", "bb_144") for p in rates
    ] + [("bb_72", .003)]
    for c in report["cells"]:
        assert c["decoder_seeds"] == relay and c["shots"] == 4096
        assert len(set(c["sampler_seeds"])) == 8 and used.isdisjoint(c["sampler_seeds"])
        used.update(c["sampler_seeds"])


def test_archive_reproduces_scaling_paired_effects_and_timings():
    report = ablation._load_report(ARCHIVE)
    rows = []
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            for key in ("stage", "iterations", "damped", "probe_label", "probe_raw_risk"):
                np.testing.assert_array_equal(data[f"{i}_calibrated_{key}"], data[f"{i}_transfer_{key}"])
            errors = []
            for m in report["methods"]:
                failure = (data[f"{i}_{m}_pred"] != data[f"{i}_obs"]).any(axis=1)
                summary = cell["decoders"][m]
                assert summary["failures_per_seed"] == failure.reshape(-1, 512).sum(1).tolist()
                assert summary["failures"] == failure.sum() and summary["ler"] == failure.mean()
                times = np.asarray(summary["timings_us_per_shot"])
                assert times.shape == (4,) and (times > 0).all() and np.isfinite(times).all()
                assert np.median(times) == summary["us_per_shot"]
                errors.append(failure)
            rows.append(errors)
            assert cell["budget_slots"] == data[f"{i}_transfer_budget_slots"].sum()
            effect = paired_effect(errors[1], errors[0])
            assert summaries_match({k: v for k, v in cell["effects"]["calibrated"].items() if k != "p_holm"}, effect)
    effects = [c["effects"]["calibrated"] for c in report["cells"]]
    assert [e["p_holm"] for e in effects] == holm_adjust([e["p_value"] for e in effects])
    for code, summary in [*report["by_code"].items(), (None, report["pooled"])]:
        parts = [row for row, c in zip(rows, report["cells"]) if not code or c["code"] == code]
        old, new = map(np.concatenate, zip(*parts))
        assert summaries_match(summary["effects"]["calibrated"], paired_effect(new, old))
    actual = analyze(report)
    for method, summary in actual.items():
        saved = report["scaling"][method]
        for code, fit in summary["fits"].items():
            assert fit == pytest.approx(saved["fits"][code], abs=1e-8)
        for pair, expected in zip(summary["crossings"], saved["crossings"], strict=True):
            assert pair["codes"] == expected["codes"] and pair["status"] == expected["status"]
            assert pair["p"] == pytest.approx(expected["p"])


def test_reliability_uses_only_original_solved_labels_and_handles_exact_one():
    score = diagnostics["reliability"](np.array([0., .4, 1.]), np.array([False, True, False]))
    assert score["brier"] == pytest.approx((.36 + 1.) / 3)
    assert score["ece"] == pytest.approx(1.6 / 3)
    held = diagnostics["analyze"](ARCHIVE)
    saved = json.loads((ARCHIVE / "diagnostics.json").read_text(encoding="utf-8"))
    assert held["shots_sha256"] == saved["shots_sha256"]
    for a, b in zip(held["cells"] + [held["pooled"]], saved["cells"] + [saved["pooled"]], strict=True):
        assert (a["solved"], a["wrong"], a["unreachable"]) == (b["solved"], b["wrong"], b["unreachable"])
        for method in ("calibrated", "transfer"):
            assert a[method] == pytest.approx(b[method])
