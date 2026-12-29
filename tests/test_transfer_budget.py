"""Audit equal OSD assignment counts and paired strategy outcomes."""

from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect
from getqldpc.archive import summaries_match

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/transfer_v090"
compare = run_path(str(ROOT / "benchmarks/compare_budget.py"))["compare"]


def test_budget_replays_only_expanded_ids_and_checks_each_count(tmp_path, monkeypatch):
    cell = dict(index=0, code="bb_36", noise="si1000", p=.003)
    report = dict(study="transfer", configs={"transfer": {"transfer_strategy": "prior"}}, cells=[cell])
    trace = dict(
        pred=np.zeros((4, 1), np.uint8), stage=np.array([0, 2, 1, 2]), iterations=np.arange(4),
        expanded=np.array([False, True, False, True]), budget_slots=np.array([0, 30, 0, 70]),
        probe_label=np.arange(4), probe_raw_risk=np.array([-1., .1, -1., -1.]),
        probe_risk=np.array([-1., .3, -1., -1.]),
    )
    ablation._save_report(tmp_path, report, {"0_transfer_" + k: v for k, v in trace.items()})
    monkeypatch.setattr(ablation, "_recorded_inputs", lambda *a: (None, None, trace["pred"]))
    seen = []

    def replay(report, cell, graph, method, syn, ids, workers):
        np.testing.assert_array_equal(ids, [1, 3])
        seen.append(report["configs"][method]["transfer_strategy"])
        actual = {k: v[ids] for k, v in trace.items()}
        actual["pred"][1, 0] = 1
        if len(seen) > 2:
            # Same total budget, different per-shot allocations.
            actual["budget_slots"] = actual["budget_slots"][::-1]
        return actual

    monkeypatch.setattr(ablation, "_replay_trace", replay)
    pooled = compare(tmp_path, 2)["pooled"]
    assert seen == ["bp", "balanced"]
    assert pooled["expanded"] == 2 and pooled["budget_slots"] == 100
    assert pooled["effects"]["bp"]["treatment_only"] == 1
    with pytest.raises(AssertionError):
        compare(tmp_path, 2)


def _check(summary, rows, default):
    failures = {k: np.concatenate([row[k] for row in rows]) for k in ("bp", "balanced", "prior")}
    assert summary["shots"] == len(failures[default])
    assert summary["budget_slots"] == sum(row["slots"].sum() for row in rows)
    assert summary["expanded"] == sum(np.count_nonzero(row["slots"]) for row in rows)
    assert summary["decoders"] == {
        name: dict(failures=e.sum(), ler=e.mean()) for name, e in failures.items()
    }
    assert summaries_match(summary["effects"], {
        name: paired_effect(e, failures[default]) for name, e in failures.items() if name != default
    })


@pytest.mark.archive
def test_published_budget_comparison_matches_packed_predictions():
    report = ablation._load_report(ARCHIVE)
    result = json.loads((ARCHIVE / "budget.json").read_text(encoding="utf-8"))
    default = result["default"]
    assert default == report["configs"]["transfer"]["transfer_strategy"]
    assert result["strategies"] == ["bp", "balanced", "prior"]
    assert result["shots_sha256"] == report["shots_sha256"]
    archive = ARCHIVE / "budget.npz"
    assert result["budget_sha256"] == sha256(archive.read_bytes()).hexdigest()
    rows, by_code = [], {}
    with ablation._open_archive(ARCHIVE, report) as data, np.load(archive, allow_pickle=False) as extra:
        for cell, summary in zip(report["cells"], result["cells"], strict=True):
            for field in ("index", "code", "p", "noise"):
                assert summary[field] == cell[field]
            i = cell["index"]
            truth, base = data[f"{i}_obs"], data[f"{i}_transfer_pred"]
            slots = data[f"{i}_transfer_budget_slots"]
            expanded = data[f"{i}_transfer_expanded"]
            assert slots.shape == (cell["shots"],) and np.all(slots >= 0)
            np.testing.assert_array_equal(expanded, slots > 0)
            assert np.all(data[f"{i}_transfer_stage"][expanded] == 2)
            row, predictions = dict(slots=slots), {}
            for name in result["strategies"]:
                pred = base if name == default else extra[f"{i}_{name}_pred"]
                assert pred.shape == truth.shape
                np.testing.assert_array_equal(pred[~expanded], base[~expanded])
                predictions[name] = pred
                row[name] = (pred != truth).any(axis=1)
            # The balanced rule chooses BP on a solved initial list and the
            # prior-heavy ranking on an unreachable one, before seeing truth.
            solved = data[f"{i}_transfer_probe_raw_risk"] >= 0.
            expected = np.where(solved[:, None], predictions["bp"], predictions["prior"])
            np.testing.assert_array_equal(predictions["balanced"], expected)
            assert row[default].sum() == cell["decoders"]["transfer"]["failures"]
            _check(summary, [row], default)
            rows.append(row)
            by_code.setdefault(cell["code"], []).append(row)
    _check(result["pooled"], rows, default)
    assert result["by_code"].keys() == by_code.keys()
    for code, group in by_code.items():
        _check(result["by_code"][code], group, default)
