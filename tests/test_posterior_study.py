"""Audit the matched wheel comparison and separate fast BP from post-processing changes."""

import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import DecoderConfig, ablation, make_posterior_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.benchmark import wilson_ci95

pytestmark = pytest.mark.archive

ROOT = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = ROOT / "posterior_v070"
BASELINES = ("accuracy", "guarded")
TIMED = (*BASELINES, "posterior")


def test_posterior_versions_controls_and_fresh_seeds():
    report = ablation._load_report(ARCHIVE)
    assert report["study"] == "posterior"
    assert report["versions"] == {"accuracy": "0.5.0", "guarded": "0.6.0"}
    assert all(len(bytes.fromhex(report["wheels_sha256"][m])) == 32 for m in BASELINES)
    cfg = DecoderConfig(**report["configs"]["posterior"])
    assert cfg == make_posterior_relay_lsd_config()
    assert cfg.posterior_osd and cfg.fast_posterior_threshold > 0
    old = ablation._load_report(ROOT / "guarded_v060")
    used = {s for c in old["cells"] for s in c["sampler_seeds"]}
    assert len(report["cells"]) == len(old["cells"]) == 5
    for c, prev in zip(report["cells"], old["cells"]):
        assert all(c[k] == prev[k] for k in ("code", "p", "params"))
        seeds = c["sampler_seeds"]
        assert len(set(seeds)) == len(seeds) == 16 and used.isdisjoint(seeds)
        used.update(seeds)
        assert len(set(c["decoder_seeds"])) == 4


def _check_fast(row, before, after, flags, changed):
    errors, revisions, flagged = int(before.sum()), int(changed.sum()), int(flags.sum())
    rescued, harmed = int((before & ~after).sum()), int((~before & after).sum())
    hits = int((flags & before).sum())
    assert row == dict(
        shots=len(before), errors_before=errors, errors_after=int(after.sum()),
        flagged=flagged, flagged_errors=hits, changed=revisions, rescued=rescued,
        introduced=harmed, wrong_to_wrong=int((before & after & changed).sum()),
        harmful_share=harmed / revisions if revisions else None,
        harmful_share_ci95=list(wilson_ci95(harmed, revisions)) if revisions else None,
        harm_per_correct=harmed / (len(before) - errors) if len(before) > errors else None,
        precision=rescued / revisions if revisions else None,
        recall=rescued / errors if errors else None,
        flag_precision=hits / flagged if flagged else None,
        flag_recall=hits / errors if errors else None,
    )


def test_fast_posterior_decisions_and_pooled_rates():
    report = ablation._load_report(ARCHIVE)
    cutoff = report["configs"]["posterior"]["fast_posterior_threshold"]
    pooled = {m: [] for m in TIMED}
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            stage = data[f"{i}_unreviewed_stage"]
            fast = (stage == 0) & (data[f"{i}_unreviewed_iterations"] < 10)
            raw, truth = data[f"{i}_unreviewed_pred"], data[f"{i}_obs"]
            before = (raw != truth).any(axis=1)
            for m in TIMED:
                for k in ("stage", "iterations", "damped", "max_cluster"):
                    np.testing.assert_array_equal(data[f"{i}_{m}_{k}"], data[f"{i}_unreviewed_{k}"])
                pred, flags = data[f"{i}_{m}_pred"], data[f"{i}_{m}_ambiguous"]
                comparable = stage != 2 if m == "posterior" else np.ones_like(fast)
                fixed = comparable & ~fast
                np.testing.assert_array_equal(pred[fixed], data[f"{i}_accuracy_pred"][fixed])
                changed = (pred != raw).any(axis=1)
                np.testing.assert_array_equal(changed[comparable], data[f"{i}_{m}_changed"][comparable])
                assert not (comparable & changed & ~flags).any()
                if m == "posterior":
                    prob = data[f"{i}_posterior_alternative"][fast]
                    assert np.all((prob >= 0) & (prob <= 1))
                    np.testing.assert_array_equal(prob > 0, flags[fast])
                    np.testing.assert_array_equal(prob > cutoff, changed[fast])
                args = before[fast], (pred[fast] != truth[fast]).any(axis=1), flags[fast], changed[fast]
                _check_fast(cell["fast"][m], *args)
                pooled[m].append(args)
    for m in TIMED:
        _check_fast(report["pooled"]["fast"][m], *map(np.concatenate, zip(*pooled[m])))


def _check_effects(summary, errors, masks):
    assert summary["shots"] == len(errors["posterior"])
    for m, err in errors.items():
        assert summary["decoders"][m]["failures"] == err.sum()
        assert summary["decoders"][m]["ler"] == err.mean()
    for m in BASELINES:
        a, b = errors["posterior"], errors[m]
        overall = summary["effects"][m]
        assert summaries_match(overall, dict(paired_effect(a, b), p_holm=overall["p_holm"]))
        for name, mask in masks.items():
            assert summaries_match(summary["stage_effects"][name][m], paired_effect(a[mask], b[mask]))
        for k in ("control_only", "treatment_only"):
            assert sum(summary["stage_effects"][name][m][k] for name in masks) == overall[k]


def test_paired_effects_decompose_by_stage_and_holm_family():
    report = ablation._load_report(ARCHIVE)
    failures, partitions = [], []
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            truth = data[f"{i}_obs"]
            errors = {m: (data[f"{i}_{m}_pred"] != truth).any(axis=1) for m in report["methods"]}
            stage, iters = data[f"{i}_posterior_stage"], data[f"{i}_posterior_iterations"]
            masks = {"fast": (stage == 0) & (iters < 10), "post": stage == 2}
            _check_effects(cell, errors, masks)
            failures.append(errors)
            partitions.append(masks)
            for m in TIMED:
                d = cell["decoders"][m]
                assert len(d["timings_us_per_shot"]) == 8
                assert d["us_per_shot"] == np.median(d["timings_us_per_shot"]) > 0
    _check_effects(
        report["pooled"],
        {m: np.concatenate([e[m] for e in failures]) for m in report["methods"]},
        {k: np.concatenate([p[k] for p in partitions]) for k in ("fast", "post")},
    )
    for family in (report["cells"], [report["pooled"]]):
        rows = [c["effects"][m] for c in family for m in BASELINES]
        assert [e["p_holm"] for e in rows] == holm_adjust([e["p_value"] for e in rows])


def test_reliability_uses_unreviewed_outcomes_only_for_competing_fast_classes():
    report = ablation._load_report(ARCHIVE)
    scores = json.loads((ARCHIVE / "reliability.json").read_text(encoding="utf-8"))
    assert scores["shots_sha256"] == report["shots_sha256"]
    assert sum(b["shots"] for b in scores["bands"]) == scores["pooled"]["shots"]
    assert scores["pooled"]["errors"] == report["pooled"]["fast"]["posterior"]["flagged_errors"]
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, row in enumerate(scores["cells"]):
            flags = data[f"{i}_posterior_alternative"] > 0
            risk = data[f"{i}_posterior_error_probability"]
            errors = (data[f"{i}_unreviewed_pred"] != data[f"{i}_obs"]).any(axis=1)
            assert not risk[~flags].any()
            assert row["shots"] == flags.sum()
            assert row["errors"] == errors[flags].sum()
            if flags.any():
                np.testing.assert_allclose(row["brier"], ((errors[flags] - risk[flags]) ** 2).mean())
