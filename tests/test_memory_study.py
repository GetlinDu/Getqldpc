"""Check the low-noise archive, training split, paired tests and risk diagnostics."""

from dataclasses import asdict
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from getqldpc import ablation, make_memory_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match

pytestmark = pytest.mark.archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/memory_v100"


def test_separate_training_and_evaluation_across_round_counts():
    report = ablation._load_report(ARCHIVE)
    fit = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    old = ablation._load_report(ROOT / fit["source"])
    assert fit["shots_sha256"] == old["shots_sha256"]
    assert report["methods"] == ["transfer", "memory"]
    assert report["getqldpc"] == "1.0.0" and report["versions"]["transfer"] == "0.9.0"
    assert report["configs"]["transfer"] == old["configs"]["transfer"]
    assert report["noise"] == "si1000" and report["basis"] == "Z"
    assert len(fit["added"]) == 10 and sum(c["shots"] for c in fit["added"]) == 20480
    seeds = {s for c in old["cells"] for s in c["sampler_seeds"] + c["decoder_seeds"]}
    extra = {c[key] for c in fit["added"] for key in ("sampler_seed", "decoder_seed")}
    assert len(extra) == 20 and seeds.isdisjoint(extra)
    seeds.update(extra)
    relay = report["cells"][0]["decoder_seeds"]
    assert len(set(relay)) == 2 and seeds.isdisjoint(relay)
    seeds.update(relay)
    codes = {"bb_36": 6, "bb_72": 6, "bb_90": 10, "bb_144": 12}
    assert [(c["arm"], c["code"], c["p"]) for c in report["cells"]] == [
        (arm, code, p) for arm, rates in [("fixed", [.002, .003, .004]), ("scaled", [.002, .003])]
        for code in codes for p in rates
    ]
    for c in report["cells"]:
        d = codes[c["code"]]
        assert c["rounds"] == (3 if c["arm"] == "fixed" else d)
        assert c["detectors"] == c["rounds"] * int(c["code"].split("_")[1])
        assert c["distance"] == d and dict(c["configs"]["memory"], refine_recovery=False) == asdict(
            make_memory_relay_lsd_config(distance=d))
        assert c["configs"]["transfer"] == old["configs"]["transfer"]
        count = 16 if c["arm"] == "fixed" else 8
        assert c["shots"] == 512 * count and c["decoder_seeds"] == relay
        assert len(set(c["sampler_seeds"])) == count and seeds.isdisjoint(c["sampler_seeds"])
        seeds.update(c["sampler_seeds"])


def test_replication_changes_seeds_and_sample_counts_only():
    report = ablation._load_report(ARCHIVE)
    low = ablation._load_report(ARCHIVE / "low")
    for key in ("configs", "versions", "wheels_sha256", "basis", "noise", "rounds", "shots_per_seed"):
        assert low[key] == report[key]
    original = [c for c in report["cells"] if c["arm"] == "fixed" and c["p"] == .002]
    used = {s for c in report["cells"] for s in c["sampler_seeds"] + c["decoder_seeds"]}
    train = json.loads((ARCHIVE / "calibration.json").read_text(encoding="utf-8"))
    used.update(c[k] for c in train["added"] for k in ("sampler_seed", "decoder_seed"))
    source = ablation._load_report(ROOT / train["source"])
    used.update(s for c in source["cells"] for s in c["sampler_seeds"] + c["decoder_seeds"])
    relay = low["cells"][0]["decoder_seeds"]
    assert len(set(relay)) == 8 and used.isdisjoint(relay)
    used.update(relay)
    for c, ref in zip(low["cells"], original, strict=True):
        for key in ("code", "rounds", "p", "arm", "params", "configs", "detectors", "faults", "observables"):
            assert c[key] == ref[key]
        assert c["shots"] == 65536 and c["decoder_seeds"] == relay
        assert len(set(c["sampler_seeds"])) == 128 and used.isdisjoint(c["sampler_seeds"])
        used.update(c["sampler_seeds"])


@pytest.mark.parametrize("archive", [ARCHIVE, ARCHIVE / "low"])
def test_outcomes_costs_and_timings_recomputed_from_archive(archive):
    report = ablation._load_report(archive)
    rows = []
    with ablation._open_archive(archive, report) as data:
        for i, c in enumerate(report["cells"]):
            for k in ("stage", "iterations", "damped", "probe_raw_risk", "probe_label",
                      "alternative", "error_probability"):
                np.testing.assert_array_equal(data[f"{i}_transfer_{k}"], data[f"{i}_memory_{k}"])
            errors = []
            for name in report["methods"]:
                failures = np.any(data[f"{i}_{name}_pred"] != data[f"{i}_obs"], axis=1)
                errors.append(failures)
                stats = c["decoders"][name]
                assert stats["failures"] == failures.sum() and stats["ler"] == failures.mean()
                assert stats["failures_per_seed"] == failures.reshape(-1, 512).sum(axis=1).tolist()
                times = np.array(stats["timings_us_per_shot"])
                assert len(times) == 2 * len(c["decoder_seeds"]) and np.all(np.isfinite(times) & (times > 0))
                assert stats["us_per_shot"] == np.median(times)
                assert c["budget_slots"][name] == data[f"{i}_{name}_budget_slots"].sum()
            retries = data[f"{i}_memory_memory_retries"]
            assert c["memory_retries"] == retries.sum() and retries.max() <= 2
            assert np.all(retries[~data[f"{i}_memory_expanded"]] == 0)
            assert summaries_match({k: v for k, v in c["effects"]["transfer"].items() if k != "p_holm"}, paired_effect(errors[1], errors[0]))
            rows.append(errors)
    effects = [c["effects"]["transfer"] for c in report["cells"]]
    assert [e["p_holm"] for e in effects] == holm_adjust([e["p_value"] for e in effects])
    for arm, group in report["arms"].items():
        for code, stats in [*group["by_code"].items(), (None, group["pooled"])]:
            selected = [row for row, c in zip(rows, report["cells"])
                        if c["arm"] == arm and (not code or c["code"] == code)]
            before, after = map(np.concatenate, zip(*selected))
            assert summaries_match(stats["effects"]["transfer"], paired_effect(after, before))
    before, after = map(np.concatenate, zip(*rows))
    assert summaries_match(report["pooled"]["effects"]["transfer"], paired_effect(after, before))


def test_diagnostics_match_probes_and_bound_zero_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    module = run_path(str(ROOT / "benchmarks/analyze_memory.py"))
    actual = module["analyze"](ARCHIVE)
    stored = json.loads((ARCHIVE / "diagnostics.json").read_text(encoding="utf-8"))
    assert actual["shots_sha256"] == stored["shots_sha256"]
    assert actual["changes"] == stored["changes"]
    for key in ("shots", "treatment_only", "control_only"):
        assert sum(group[key] for group in actual["changes"].values() if group) == actual["pooled"]["paired"][key]
    for c, expected in zip(actual["cells"], stored["cells"], strict=True):
        assert (c["solved"], c["wrong"]) == (expected["solved"], expected["wrong"])
        assert c["wilson95"] == pytest.approx(expected["wilson95"])
        for method in ("transfer", "memory"):
            assert c[method] == pytest.approx(expected[method])
    # The final decisions may both be wrong even when the original probe was correct.
    yes = np.ones(4, dtype=bool)
    no = ~yes
    risk = np.array([.05, -1., .06, .01])
    sample = module["summarize"]([(risk, risk, no, yes, yes, no.astype(int))])
    assert sample["wrong"] == 0 and sample["solved"] == 3
    assert sample["wilson95"][1] > 0 and sample["memory"]["mean"] == pytest.approx(.04)
    missing = module["summarize"]([(-np.ones(4), -np.ones(4), yes, no, no, no.astype(int))])
    assert missing["solved"] == 0 and missing["memory"] is None
