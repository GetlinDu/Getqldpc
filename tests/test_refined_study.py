"""Audit paired shots, timing order, finite-size fits and committed frames."""

from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import ablation, make_refined_relay_lsd_config
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.archive import summaries_match
from getqldpc.scaling import analyze, crossing_resamples

pytestmark = pytest.mark.archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/refined_v110"


def test_fresh_shots_and_matching_configurations():
    report = ablation._load_report(ARCHIVE)
    assert report["methods"] == ["memory", "refined"] and report["getqldpc"] == "1.1.0"
    assert report["versions"] == {"memory": "1.0.0"} and report["rounds"] == 3
    rates = [.002, .003, .0035, .004, .005, .0065, .008, .010]
    assert [(c["code"], c["p"]) for c in report["cells"]] == [
        (code, p) for code in ("bb_36", "bb_90", "bb_144") for p in rates
    ] + [("bb_72", .003)]
    used = set()
    for source in ("memory_v100", "memory_v100/low", "transfer_v090"):
        for c in ablation._load_report(ROOT / "results" / source)["cells"]:
            used.update(c["sampler_seeds"] + c["decoder_seeds"])
    relay = report["cells"][0]["decoder_seeds"]
    assert len(set(relay)) == 2 and used.isdisjoint(relay)
    used.update(relay)
    for c in report["cells"]:
        assert c["decoder_seeds"] == relay and used.isdisjoint(c["sampler_seeds"])
        used.update(c["sampler_seeds"])
        assert c["shots"] == len(set(c["sampler_seeds"])) * 512
        cfg = c["configs"]
        assert cfg["refined"] == asdict(make_refined_relay_lsd_config(distance=c["distance"]))
        assert cfg["refined"] == dict(cfg["memory"], refine_recovery=True)
    followup = ablation._load_report(ARCHIVE / "crossings")
    assert followup["wheels_sha256"] == report["wheels_sha256"]
    assert [(c["code"], c["p"]) for c in followup["cells"]] == [
        (code, p) for code in ("bb_36", "bb_90", "bb_144") for p in (.005, .0055, .006, .0065, .007)
    ]
    for c in followup["cells"]:
        assert c["shots"] == 2048 and used.isdisjoint(c["sampler_seeds"] + c["decoder_seeds"])
        used.update(c["sampler_seeds"])
    used.update(followup["cells"][0]["decoder_seeds"])
    windows = ablation._load_report(ARCHIVE / "windows")
    assert windows["wheel_sha256"] == report["wheels_sha256"]["memory"]
    for c in windows["cells"]:
        seeds = c["sampler_seeds"] + [c["decoder_seed"]]
        assert used.isdisjoint(seeds)
        used.update(seeds)


@pytest.mark.parametrize("root", [ARCHIVE, ARCHIVE / "crossings"])
def test_paired_decisions_match_unchanged_probes_and_sweep_budget(root):
    report = ablation._load_report(root)
    rows = []
    with ablation._open_archive(root, report) as data:
        for i, cell in enumerate(report["cells"]):
            for key in ("stage", "iterations", "damped", "probe_label", "probe_raw_risk", "probe_risk",
                        "expanded", "memory_retries"):
                np.testing.assert_array_equal(data[f"{i}_memory_{key}"], data[f"{i}_refined_{key}"])
            sweeps = data[f"{i}_refined_refinement_sweeps"]
            extra = sweeps > 0
            assert cell["refinements"] == extra.sum() and cell["reverse_sweeps"] == sweeps.sum()
            assert sweeps.max() <= 6
            assert np.all(data[f"{i}_memory_expanded"][extra])
            assert np.all(data[f"{i}_memory_probe_risk"][extra] < 0)
            assert np.all(data[f"{i}_memory_stage"][extra] == 2)
            np.testing.assert_array_equal(data[f"{i}_memory_pred"][~extra], data[f"{i}_refined_pred"][~extra])
            budget = data[f"{i}_refined_budget_slots"] - data[f"{i}_memory_budget_slots"]
            np.testing.assert_array_equal(budget > 0, extra)
            errors = []
            for method in report["methods"]:
                fail = np.any(data[f"{i}_{method}_pred"] != data[f"{i}_obs"], axis=1)
                stats = cell["decoders"][method]
                assert int(fail.sum()) == stats["failures"] and stats["ler"] == fail.mean()
                times = np.array(stats["timings_us_per_shot"])
                assert np.all(times > 0) and times.shape == (4,) and np.median(times) == stats["us_per_shot"]
                errors.append(fail)
            rows.append(errors)
            assert summaries_match({k: v for k, v in cell["effects"]["memory"].items() if k != "p_holm"}, paired_effect(errors[1], errors[0]))
    effects = [c["effects"]["memory"] for c in report["cells"]]
    assert holm_adjust([e["p_value"] for e in effects]) == [e["p_holm"] for e in effects]
    groups = {"pooled": rows}
    if root == ARCHIVE:
        groups["bb144_low"] = [row for row, c in zip(rows, report["cells"])
                               if c["code"] == "bb_144" and c["p"] <= .003]
    for key, part in groups.items():
        before, after = map(np.concatenate, zip(*part))
        assert summaries_match(report[key]["effects"]["memory"], paired_effect(after, before))


def _bootstrap_reference(report):
    """Reconstruct each crossing independently using this NumPy's multinomial stream."""
    saved = report["crossing_bootstrap"]
    rng = np.random.default_rng(saved["seed"])
    samples = {}
    for c in report["cells"]:
        if c["noise"] != "si1000":
            continue
        # Derive the four categories from marginal totals and the overlap.
        n = c["shots"]
        old, new = (c["decoders"][m]["failures"] for m in report["methods"])
        both = c["effects"][report["methods"][0]]["both_failed"]
        probs = np.array([both, old - both, new - both, n - old - new + both]) / n
        shared, a, b, _ = rng.multinomial(n, probs, size=saved["draws"]).T
        samples[c["code"], c["p"]] = ((shared + a) / n, (shared + b) / n)

    for pair in saved["pairs"]:
        a, b = pair["codes"]
        low, high = pair["bracket"]
        crossings = []
        for method in (0, 1):
            left = samples[a, low][method] - samples[b, low][method]
            right = samples[a, high][method] - samples[b, high][method]
            valid = left * right < 0
            x = np.full(saved["draws"], np.nan)
            t = left[valid] / (left[valid] - right[valid])
            x[valid] = np.exp((1 - t) * np.log(low) + t * np.log(high))
            crossings.append(x)
        delta = crossings[1] - crossings[0]
        delta = delta[np.isfinite(delta)]
        yield len(delta), np.quantile(delta, [.025, .975])


@pytest.mark.parametrize("root", [ARCHIVE, ARCHIVE / "crossings"])
def test_crossings_and_profile_fits_are_reproducible(root):
    report = ablation._load_report(root)
    fits = [("scaling", .004)]
    if root == ARCHIVE:
        fits.append(("fit_sensitivity", .0035))
    for key, limit in fits:
        for name, recomputed in analyze(dict(report, fit_max_p=limit)).items():
            stored = report[key][name]
            for code, fit in recomputed["fits"].items():
                assert fit == pytest.approx(stored["fits"][code], abs=1e-8)
            for x, y in zip(recomputed["crossings"], stored["crossings"], strict=True):
                assert x["codes"] == y["codes"] and x["status"] == y["status"]
                assert x["p"] == pytest.approx(y["p"])
    saved = report["crossing_bootstrap"]
    repeated = crossing_resamples(report, draws=saved["draws"], seed=saved["seed"])
    # NumPy 2.4 and 2.5 generate different draws from these same seeds.
    # Always require exact retained counts for the local stream. Additionally
    # reproduce the original draw-by-draw result with the archival NumPy.
    for x, y, (count, bounds) in zip(repeated["pairs"], saved["pairs"], _bootstrap_reference(report), strict=True):
        assert x["codes"] == y["codes"] and x["bracket"] == y["bracket"]
        assert x["retained"] == count
        np.testing.assert_allclose(x["delta_quantiles"], bounds, rtol=1e-12, atol=1e-16)
        if np.__version__ == report["numpy"]:
            assert x["retained"] == y["retained"]
            assert x["delta_quantiles"] == pytest.approx(y["delta_quantiles"])


def test_three_way_speed_check_covers_all_orders():
    speed = json.loads((ARCHIVE / "bb36.json").read_text(encoding="utf-8"))
    assert speed["versions"] == {"transfer": "0.9.0", "memory": "1.0.0", "refined": "1.1.0"}
    assert len(speed["cells"]) == 5
    for start in [0, 6]:
        assert {tuple(z) for z in speed["timing_orders"][start:start+6]} == set(permutations(speed["methods"]))
    for c in speed["cells"]:
        for stats in c["decoders"].values():
            times = np.array(stats["timings_us_per_shot"])
            assert times.shape == (12,) and np.all(times > 0)
            assert np.median(times) == stats["us_per_shot"]
    for rounds, summary in speed["by_rounds"].items():
        sel = [c for c in speed["cells"] if str(c["rounds"]) == rounds]
        for method in speed["methods"]:
            value = np.average([c["decoders"][method]["us_per_shot"] for c in sel],
                               weights=[c["shots"] for c in sel])
            assert summary["us_per_shot"][method] == value


def test_archived_streams_use_multiple_windows_and_match_global_observables():
    root = ARCHIVE / "windows"
    report = ablation._load_report(root)
    assert report["methods"] == ["memory", "refined", "w4", "w6"]
    assert len(report["cells"]) == 8
    pooled = {m: [] for m in report["methods"]}

    def check_summary(summary, errors):
        assert summary["shots"] == len(errors["refined"])
        assert summary["failures"] == {m: int(flags.sum()) for m, flags in errors.items()}
        assert summaries_match(summary["vs_refined"], {
            m: paired_effect(flags, errors["refined"]) for m, flags in errors.items() if m != "refined"
        })

    with ablation._open_archive(root, report) as data:
        for i, c in enumerate(report["cells"]):
            assert c["rounds"] == c["configs"]["refined"]["memory_distance"]
            for key, plan in c["plans"].items():
                assert plan["windows"] > 1 and plan["max_rows"] < c["detectors"]
                assert data[f"{i}_{key}_hard"].shape == (c["shots"], (c["faults"] + 7) // 8)
            errors = {}
            for method in report["methods"]:
                errors[method] = np.any(data[f"{i}_{method}_pred"] != data[f"{i}_obs"], axis=1)
                pooled[method].append(errors[method])
            check_summary(c, errors)
        check_summary(report["pooled"], {m: np.concatenate(v) for m, v in pooled.items()})
        # Rebuild a real circuit and verify committed corrections independently.
        c = report["cells"][0]
        graph, syn, _ = ablation._recorded_inputs(report, c, data)
        for key in ("w4", "w6"):
            hard = np.unpackbits(data[f"0_{key}_hard"][:8], axis=1, count=graph.num_faults)
            pred = np.unpackbits(data[f"0_{key}_pred"][:8], axis=1, count=graph.num_observables)
            np.testing.assert_array_equal((hard @ graph.h_dem.T) % 2, syn[:8])
            np.testing.assert_array_equal((hard @ graph.obs_matrix.T) % 2, pred)
