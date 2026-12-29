"""Audit the v0.8 held-out comparison directly from the paired shot archive."""

import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import DecoderConfig, ablation, make_calibrated_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match

pytestmark = pytest.mark.archive

ROOT = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = ROOT / "calibrated_v080"


def test_calibrated_uses_frozen_configs_and_held_out_seeds():
    report = ablation._load_report(ARCHIVE)
    source = ablation._load_report(ROOT / "posterior_v070")
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    assert fit["source"] == "results/posterior_v070"
    assert fit["shots_sha256"] == source["shots_sha256"] != report["shots_sha256"]
    assert report["study"] == "calibrated" and report["getqldpc"] == "0.8.0"
    assert report["versions"] == {"posterior": "0.7.0"}
    assert len(bytes.fromhex(report["wheels_sha256"]["posterior"])) == 32
    assert report["methods"] == ["posterior", "calibrated"]
    assert report["configs"]["posterior"] == source["configs"]["posterior"]
    assert DecoderConfig(**report["configs"]["calibrated"]) == make_calibrated_relay_lsd_config()
    assert (report["basis"], report["rounds"], report["shots_per_seed"]) == ("Z", 3, 1024)
    assert [(c["code"], c["noise"], c["p"]) for c in report["cells"]] == [
        ("bb_36", "si1000", .003), ("bb_72", "si1000", .003),
        ("bb_90", "si1000", .004), ("bb_144", "si1000", .004),
        ("bb_72", "uniform", .003), ("bb_144", "uniform", .004),
        ("bb_144", "phenomenological", .04), ("bb_144", "code_capacity", .09),
    ]
    # Both sampler and Relay streams must be independent of calibration data.
    used = {s for c in source["cells"] for k in ("sampler_seeds", "decoder_seeds") for s in c[k]}
    relay = report["cells"][0]["decoder_seeds"]
    assert used.isdisjoint(relay) and len(set(relay)) == len(relay) == 4
    used.update(relay)
    for i, cell in enumerate(report["cells"]):
        assert cell["index"] == i and cell["decoder_seeds"] == relay
        assert cell["params"] == dict(zip(("tx", "tz"), map(list, ablation.ARCHIVED)))
        seeds = cell["sampler_seeds"]
        assert len(set(seeds)) == len(seeds) == (32 if i == 0 else 16)
        assert used.isdisjoint(seeds) and cell["shots"] == 1024 * len(seeds)
        used.update(seeds)


def _check_results(summary, rows, *, adjusted=False):
    before, after, fast, post, expanded = map(np.concatenate, zip(*rows))
    assert summary["shots"] == len(before)
    assert summary["expanded"] == expanded.sum()
    for method, failures in (("posterior", before), ("calibrated", after)):
        assert summary["decoders"][method]["failures"] == failures.sum()
        assert summary["decoders"][method]["ler"] == failures.mean()
    expected = paired_effect(after, before)
    if adjusted:
        expected["p_holm"] = summary["effects"]["posterior"]["p_holm"]
    assert summaries_match(summary["effects"], {"posterior": expected})
    for name, mask in (("fast", fast), ("post", post)):
        effect = {"posterior": paired_effect(after[mask], before[mask])} if mask.any() else None
        assert summaries_match(summary["stage_effects"][name], effect)


def test_calibrated_paired_effects_expansions_and_timing():
    report = ablation._load_report(ARCHIVE)
    rows, by_code = [], {}
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            truth = data[f"{i}_obs"]
            errors = []
            for m in report["methods"]:
                pred = data[f"{i}_{m}_pred"]
                assert pred.shape == truth.shape
                failed = (pred != truth).any(axis=1)
                errors.append(failed)
                d = cell["decoders"][m]
                assert d["failures_per_seed"] == failed.reshape(-1, report["shots_per_seed"]).sum(1).tolist()
                times = np.asarray(d["timings_us_per_shot"])
                assert times.shape == (8,) and np.isfinite(times).all() and (times > 0).all()
                assert d["us_per_shot"] == np.median(times)
            for key in ("stage", "iterations", "damped"):
                np.testing.assert_array_equal(data[f"{i}_posterior_{key}"], data[f"{i}_calibrated_{key}"])
            stage = data[f"{i}_posterior_stage"]
            fast = (stage == 0) & (data[f"{i}_posterior_iterations"] < 10)
            expanded = data[f"{i}_calibrated_expanded"]
            assert expanded.dtype == np.bool_ and expanded.shape == (cell["shots"],)
            row = (*errors, fast, stage == 2, expanded)
            _check_results(cell, [row], adjusted=True)
            rows.append(row)
            by_code.setdefault(cell["code"], []).append(row)
    effects = [c["effects"]["posterior"] for c in report["cells"]]
    assert [e["p_holm"] for e in effects] == holm_adjust([e["p_value"] for e in effects])
    _check_results(report["pooled"], rows)
    assert report["by_code"].keys() == by_code.keys()
    for code, parts in by_code.items():
        _check_results(report["by_code"][code], parts)
