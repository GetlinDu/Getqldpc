"""Audit every recorded count separately from the replay scripts."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import getqldpc as q
from getqldpc import ablation
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.finite_size import analyze_finite_size

pytestmark = pytest.mark.archive


ROOT = Path(__file__).resolve().parents[1] / "results/continuous_v120"


def test_archive_has_disjoint_experiments():
    used = set()
    for root in (ROOT, ROOT / "bb288", ROOT / "long", ROOT / "scaling", ROOT / "scaling/followup"):
        r = ablation._load_report(root)
        assert r["getqldpc"] == "1.2.0" and r["noise"] == "si1000" and r["basis"] == "Z"
        samples, decoders = [], set()
        for i, c in enumerate(r["cells"]):
            assert i == c["index"]
            samples.extend(c["sampler_seeds"] if "sampler_seeds" in c else [c["sampler_seed"]])
            decoders.update(c["decoder_seeds"] if "decoder_seeds" in c else [c["decoder_seed"]])
        assert len(samples) == len(set(samples)) and decoders.isdisjoint(samples)
        assert used.isdisjoint(samples) and used.isdisjoint(decoders)
        used.update(samples)
        used.update(decoders)


@pytest.mark.parametrize("followup", [False, True])
def test_independent_scaling_curves_and_joint_diagnostics(followup):
    directory = ROOT / "scaling"
    if followup:
        directory /= "followup"
    report = ablation._load_report(directory)
    assert report["rounds"] == 3 and report["followup"] == followup
    rates = [.0065, .006875, .00725, .007625, .008] if followup else [
        .0025, .003, .0035, .004, .00425, .0045, .005, .0055, .006, .0065, .007,
    ]
    assert [(c["code"], c["p"]) for c in report["cells"]] == [
        (code, p) for code in ("bb_72", "bb_144", "bb_288") for p in rates
    ]
    with ablation._open_archive(directory, report) as archive:
        for i, c in enumerate(report["cells"]):
            assert c["shots"] == 4096 and c["observables"] == 12
            assert c["config"] == asdict(q.make_refined_relay_lsd_config(distance=c["distance"]))
            pred, obs = archive[f"{i}_pred"], archive[f"{i}_obs"]
            assert pred.shape == obs.shape == (4096, 2)
            assert np.count_nonzero(np.any(pred != obs, axis=1)) == c["failures"]
    saved = report["scaling"]
    new = analyze_finite_size(report["cells"], crossing_range=report["crossing_range"])
    for k, row in new["fits"].items():
        assert saved["fits"][k] == pytest.approx(row, abs=1e-7)
    for a, b in zip(saved["crossings"], new["crossings"], strict=True):
        assert a["codes"] == b["codes"] and a["status"] == b["status"] and a["p"] == pytest.approx(b["p"])
    for a, b in zip([saved["joint"], *saved["sensitivity"].values()],
                    [new["joint"], *new["sensitivity"].values()], strict=True):
        assert a["status"] == b["status"] and a["deviance"] == pytest.approx(b["deviance"])
        assert a["pc"] is None and a["nu"] is None
    if followup:
        assert saved["joint"]["status"] == "rejected" and saved["joint"]["gof_p"] < .05
    else:
        assert saved["joint"]["status"] == "unbracketed"
        extended = analyze_finite_size(report["cells"], fit_max_p=.0045)
        for code, fit in report["extended_fits"].items():
            assert fit == pytest.approx(extended["fits"][code], abs=1e-7)


def test_paired_controls_match_cost_and_width_traces():
    r = ablation._load_report(ROOT)
    assert r["control"] == "1.1.0" and r["rounds"] == 12
    assert len(r["cells"]) == 8
    assert r["methods"] == ["fixed", "width_only", "retry_only", "adaptive"]
    pooled = {m: [] for m in r["methods"]}

    def check(stats, errors):
        assert stats["failures"] == {k: int(v.sum()) for k, v in errors.items()}
        assert summaries_match(stats["effect"], paired_effect(errors["adaptive"], errors["fixed"]))
        for arm in ("width_only", "retry_only"):
            assert summaries_match(stats["vs_" + arm], paired_effect(errors["adaptive"], errors[arm]))

    with ablation._open_archive(ROOT, r) as archive:
        for i, c in enumerate(r["cells"]):
            expected = c["configs"]["adaptive"]
            assert c["configs"]["fixed"] == dict(expected, memory_distance=min(12, c["distance"]))
            errors = {}
            for name in r["methods"]:
                pred = archive[f"{i}_{name}_pred"]
                errors[name] = np.any(pred != archive[f"{i}_obs"], axis=1)
                pooled[name].append(errors[name])
                if name != "fixed":
                    w = archive[f"{i}_{name}_widths"]
                    tried, revised = archive[f"{i}_{name}_retries"].T
                    assert np.all((revised >= 0) & (revised <= tried) & (tried <= (w > 0).sum(axis=1)))
                    if name == "retry_only":
                        assert set(np.unique(w)) == {0, 5, 6}
                    elif name == "width_only":
                        assert not tried.any()
                    else:
                        assert c["widths"] == Counter(map(str, w[w > 0]))
                        assert c["retries"] == [tried.sum(), revised.sum()]
                        assert {6, 8} <= set(np.unique(w))
            for m in ("fixed", "adaptive"):
                times = c["timings_us_per_shot"][m]
                assert len(times) == 4 and min(times) > 0 and c["us_per_shot"][m] == np.median(times)
            check(c, errors)
    check(r["pooled"], {k: np.concatenate(v) for k, v in pooled.items()})
    assert holm_adjust([c["effect"]["p_value"] for c in r["cells"]]) == [c["p_holm"] for c in r["cells"]]


def test_long_study_commits_cover_each_history_once():
    directory = ROOT / "long"
    r = ablation._load_report(directory)
    assert [c["rounds"] for c in r["cells"]] == [1024, 1024, 1024, 512]
    with ablation._open_archive(directory, r) as z:
        for i, c in enumerate(r["cells"]):
            assert c["shots"] == 8 and c["reference_rounds"] == 11 and c["retry"]
            assert c["buffer_detectors"] == 8 * int(c["code"].split("_")[1])
            assert c["failures"] == np.any(z[f"{i}_pred"] != z[f"{i}_obs"], axis=1).sum()
            widths = Counter()
            tails = Counter()
            for shot in range(c["shots"]):
                prefix = f"{i}_{shot}_"
                first, end, seen, width, count = z[prefix + "events"].T
                assert np.all(end > first) and np.all((width <= seen - first) & (seen - first <= 8))
                assert first[0] == 0 and end[-1] == c["rounds"] + 1
                np.testing.assert_array_equal(first[1:], end[:-1])
                np.testing.assert_array_equal(z[prefix + "frames"][-1], z[f"{i}_pred"][shot])
                ids = z[prefix + "faults"]
                assert len(ids) == count.sum() and np.all(np.diff(ids) > 0)
                widths.update(map(str, width[:-1]))
                tails.update([str(width[-1])])
            assert c["widths"] == widths and c["terminal_widths"] == tails
            assert c["commits"] == sum(widths.values()) + sum(tails.values())


def test_bb288_independent_check():
    directory = ROOT / "bb288"
    r = ablation._load_report(directory)
    assert r["wheel_sha256"] == ablation._load_report(ROOT)["wheel_sha256"]
    assert len(r["cells"]) == len(set(c["decoder_seed"] for c in r["cells"])) == 2
    errors = []
    with ablation._open_archive(directory, r) as z:
        for i, c in enumerate(r["cells"]):
            assert c["code"] == "bb_288" and c["shots"] == 512 and c["rounds"] == 12 and c["p"] == .005
            assert "us_per_shot" not in c
            assert c["configs"]["fixed"] == dict(c["configs"]["adaptive"], memory_distance=12)
            old, new = (np.any(z[f"{i}_{m}_pred"] != z[f"{i}_obs"], axis=1) for m in ("fixed", "adaptive"))
            assert summaries_match(c["effect"], paired_effect(new, old))
            errors.append((old, new))
    before, after = (np.concatenate(parts) for parts in zip(*errors))
    assert summaries_match(r["pooled"]["effect"], paired_effect(after, before))
