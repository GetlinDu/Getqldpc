"""Recompute the published paired comparisons and BP review counts offline."""

import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import DecoderConfig, ablation, make_accuracy_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.cli import build_parser

pytestmark = pytest.mark.archive

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "accuracy_v050"


def test_accuracy_opt_in_and_independent_calibration():
    assert not build_parser().parse_args([]).accuracy
    args = build_parser().parse_args(["--accuracy", "--adaptive"])
    assert args.accuracy and args.adaptive
    report = ablation._load_report(ARCHIVE)
    cal = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    best = min(cal["trials"], key=lambda row: (sum(row["failures"]), row["iterations"]))
    assert cal["selected"] == best["config"] == report["configs"]["accuracy"]
    assert make_accuracy_relay_lsd_config() == DecoderConfig(**cal["selected"])
    assert report["versions"] == {"off": "0.3.0", "adaptive": "0.4.0"}
    seeds = {c["seed"] for c in cal["cells"]}
    for c in report["cells"]:
        assert seeds.isdisjoint(c["sampler_seeds"])
        seeds.update(c["sampler_seeds"])


def test_held_out_effects_and_fast_bp_counts():
    report = ablation._load_report(ARCHIVE)
    with ablation._open_archive(ARCHIVE, report) as data:
        for i, cell in enumerate(report["cells"]):
            truth = data[f"{i}_obs"]
            predictions = {m: data[f"{i}_{m}_pred"] for m in report["methods"]}
            errors = {m: (p != truth).any(axis=1) for m, p in predictions.items()}
            for m, summary in cell["decoders"].items():
                assert summary["failures"] == errors[m].sum()
                if "us_per_shot" in summary:
                    assert summary["us_per_shot"] == np.median(summary["timings_us_per_shot"]) > 0
            for m, effect in cell["effects"].items():
                computed = paired_effect(errors["accuracy"], errors[m])
                assert summaries_match(effect, dict(computed, p_holm=effect["p_holm"]))

            before, after = errors["unreviewed"], errors["accuracy"]
            changes = (predictions["accuracy"] != predictions["unreviewed"]).any(axis=1)
            flags = data[f"{i}_accuracy_ambiguous"]
            np.testing.assert_array_equal(changes, data[f"{i}_accuracy_changed"])
            assert not (changes & ~flags).any()
            for k in ("stage", "iterations", "max_cluster", "damped"):
                np.testing.assert_array_equal(data[f"{i}_accuracy_{k}"], data[f"{i}_unreviewed_{k}"])
            fast = (data[f"{i}_accuracy_stage"] == 0) & (data[f"{i}_accuracy_iterations"] < 10)
            assert cell["review"]["fast_bp"] == dict(
                shots=fast.sum(), flagged=(flags & fast).sum(), flagged_errors=(flags & fast & before).sum(),
                errors_before=before[fast].sum(), errors_after=after[fast].sum(),
                rescued=(fast & before & ~after).sum(), introduced=(fast & ~before & after).sum(),
            )
            assert sum(r["shots"] for r in cell["review"].values()) == cell["shots"]
            assert not data[f"{i}_no_pulse_damped"].any()
    for family in (("off", "adaptive"), ("unreviewed", "no_pulse", "lsd_only")):
        rows = [c["effects"][m] for c in report["cells"] for m in family]
        assert [r["p_holm"] for r in rows] == holm_adjust([r["p_value"] for r in rows])


def test_accuracy_shot_diagnostics_replay():
    report = ablation._load_report(ARCHIVE)
    with ablation._open_archive(ARCHIVE, report) as data:
        for i in range(len(report["cells"])):
            changed = np.flatnonzero(data[f"{i}_accuracy_changed"])
            if changed.size:
                info = ablation.replay(ARCHIVE, cell_index=i, shot=int(changed[0]))
                reviewed = info["decoders"]["accuracy"]
                assert reviewed["review_ambiguous"] and reviewed["review_changed"]
                assert reviewed["prediction"] != info["decoders"]["unreviewed"]["prediction"]
                return
    raise AssertionError("The archive should include at least one changed decision")


def test_independent_fast_bp_confirmation():
    main = ablation._load_report(ARCHIVE)
    cal = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    extra = json.loads((ARCHIVE / "fast_bp.json").read_text(encoding="utf-8"))
    assert extra["config"] == main["configs"]["accuracy"]
    used = {s for c in main["cells"] for s in c["sampler_seeds"]}
    used.update(c["seed"] for c in cal["cells"])
    for c in extra["cells"]:
        assert used.isdisjoint(c["sampler_seeds"])
        used.update(c["sampler_seeds"])
        e = c["effect"]
        assert 0 < e["shots"] == c["fast_shots"] <= c["shots"]
        assert e["both_failed"] + e["control_only"] == c["errors_before"]
        assert e["both_failed"] + e["treatment_only"] == c["errors_after"]
        assert e["control_only"] + e["treatment_only"] <= c["changed"] <= c["flagged"]
        assert e["control_only"] <= c["flagged_errors"] <= c["errors_before"]
