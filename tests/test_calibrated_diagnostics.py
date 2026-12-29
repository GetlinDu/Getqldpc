"""Check held-out risk scoring and the two distinct reasons for OSD expansion."""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from getqldpc import ablation, archive

ROOT = Path(__file__).resolve().parents[1]
analyze = run_path(str(ROOT / "benchmarks" / "analyze_calibrated.py"))["analyze"]


def test_predecision_labels_and_expansion_reasons(tmp_path):
    # The probe is wrong on rows 1 and 2, unlike either decoder's final output.
    bits = np.zeros((6, 64), dtype=np.uint8)
    bits[:, [0, 9, 63]] = 1
    obs = np.packbits(bits, axis=1)
    label = (1 << 63) + (1 << 9) + 1
    before, after = obs.copy(), obs.copy()
    before[4, 0] ^= 1
    after[3, 0] ^= 1
    cell = dict(index=0, code="toy", noise="uniform", p=.01, observables=64)
    report = dict(study="calibrated", cells=[cell])
    ablation._save_report(tmp_path, report, {
        "0_obs": obs, "0_posterior_pred": before, "0_calibrated_pred": after,
        "0_calibrated_probe_label": np.array([label, 0, 1, label, 0, 0], dtype=np.uint64),
        "0_posterior_alternative": [.1, .2, 0., 0., 0., 0.],
        "0_posterior_error_probability": [.2, .5, 0., 0., 0., 0.],
        "0_calibrated_error_probability": [.1, .8, 0., 0., 0., 0.],
        "0_calibrated_probe_raw_risk": [-1., -1., 0., .5, -1., -1.],
        "0_calibrated_probe_risk": [-1., -1., .25, .2, -1., -1.],
        "0_calibrated_stage": [0, 0, 2, 2, 2, 1],
        "0_calibrated_expanded": [False, False, False, True, True, False],
    })
    row = analyze(tmp_path)["pooled"]
    fast, post = row["fast"], row["post"]
    assert fast["shots"] == post["shots"] == 2 and fast["errors"] == post["errors"] == 1
    np.testing.assert_allclose(fast["raw_brier"], (.2**2 + .5**2) / 2)
    np.testing.assert_allclose(fast["calibrated_logloss"], -np.log([.9, .8]).mean())
    np.testing.assert_allclose(post["raw_logloss"], -np.log([1e-15, .5]).mean())
    np.testing.assert_allclose(post["calibrated_brier"], (.75**2 + .2**2) / 2)
    assert row["expanded"]["unreachable"] == dict(shots=1, rescued=1, introduced=0)
    assert row["expanded"]["solved"] == dict(shots=1, rescued=0, introduced=1)


@pytest.mark.archive
def test_diagnostics_reproduce_held_out_archive():
    directory = ROOT / "results" / "calibrated_v080"
    result = analyze(directory)
    saved = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
    assert result["shots_sha256"] == saved["shots_sha256"]
    for actual, stored in zip(result["cells"] + [result["pooled"]], saved["cells"] + [saved["pooled"]], strict=True):
        assert actual["expanded"] == stored["expanded"]
        for stage in ("fast", "post"):
            for name, value in actual[stage].items():
                if value is None:
                    assert stored[stage][name] is None
                else:
                    np.testing.assert_allclose(value, stored[stage][name], rtol=1e-12)
    report = ablation._load_report(directory)
    for summary, stats in zip(report["cells"] + [report["pooled"]],
                              result["cells"] + [result["pooled"]], strict=True):
        assert sum(r["shots"] for r in stats["expanded"].values()) == summary["expanded"]
    for stage in ("fast", "post"):
        cells = [r[stage] for r in result["cells"] if r[stage]["shots"]]
        pooled = result["pooled"][stage]
        weights = [r["shots"] for r in cells]
        assert pooled["shots"] == sum(weights) > 0
        for metric in ("raw_brier", "calibrated_brier", "raw_logloss", "calibrated_logloss"):
            np.testing.assert_allclose(pooled[metric], np.average([r[metric] for r in cells], weights=weights))


@pytest.mark.archive
def test_risk_only_expansion_control_matches_paired_replay(monkeypatch):
    directory = ROOT / "results" / "calibrated_v080"
    study = json.loads((directory / "expansion.json").read_text(encoding="utf-8"))
    report = ablation._load_report(directory)
    assert study["shots_sha256"] == report["shots_sha256"]
    assert study["threshold"] == report["configs"]["calibrated"]["expansion_threshold"]
    assert study["control_threshold"] == 1.
    for k, count in study["pooled"].items():
        assert count == sum(row[k] for row in study["cells"])
    # Replay one whole control cell where calibration triggered additional searches.
    i = 6
    cell = report["cells"][i]
    report["cells"] = [cell]
    ablate = run_path(str(ROOT / "benchmarks" / "ablate_expansion.py"))["analyze"]
    monkeypatch.setattr(archive, "load_report", lambda _: report)
    result = ablate(directory, workers=2)
    assert result["cells"] == [study["cells"][i]]
