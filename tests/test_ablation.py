"""End-to-end checks of the fixed-budget experiment and archived shot replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    path = tmp_path_factory.mktemp("crossed")
    ablation.run_ablation(
        path, code="bb_18", basis="X", rounds=2, noise="uniform", p_values=[0.006, 0.009],
        extra_d7=1, shots_per_seed=37, seeds=2, workers=2, seed=821,
    )
    return path, json.loads((path / "report.json").read_text(encoding="utf-8"))


def test_complete_matrix_and_paired_counts(experiment):
    path, report = experiment
    cells = report["cells"]
    assert len(cells) == 8
    assert [c["params"] for c in cells[:4]] == [c["params"] for c in cells[4:]]
    assert len({json.dumps(c["params"]) for c in cells}) == 4
    assert len({s for c in cells for s in c["sampler_seeds"]}) == 16
    assert report["methods"] == ["bp_osd", "bp_lsd", "off", "c4", "mean", "shuffle"]
    with np.load(path / "shots.npz", allow_pickle=False) as saved:
        for i, cell in enumerate(cells):
            assert cell["shots"] == 74 and cell["index"] == i
            assert list(cell["decoders"]) == report["methods"]
            truth = saved[f"{i}_obs"]
            failed = {}
            for name, summary in cell["decoders"].items():
                mask = np.any(saved[f"{i}_{name}_pred"] != truth, axis=1)
                failed[name] = mask
                assert summary["failures"] == mask.sum() == sum(summary["failed_exits"].values())
                assert summary["failures_per_seed"] == [mask[:37].sum(), mask[37:].sum()]
                assert sum(summary["exits"].values()) == 74
                assert summary["ci95_low"] <= summary["ler"] <= summary["ci95_high"]
                assert summary["mean_iterations"] == saved[f"{i}_{name}_iterations"].mean()
            for name in ("off", "mean", "shuffle"):
                ref = paired_effect(failed["c4"], failed[name])
                effect = cell["effects"][name]
                assert effect == dict(ref, p_holm=effect["p_holm"])
                assert effect["p_value"] <= effect["p_holm"] <= 1
    assert ablation.main(["plot", "--output-dir", str(path)]) == 0
    assert (path / "comparison.png").read_bytes().startswith(b"\x89PNG")


def test_gain_controls_and_shared_relay_weights(experiment):
    _, report = experiment
    cell = report["cells"][1]
    circuit, graph = ablation._circuit(report, cell)
    dec = {name: ablation._decoder(report, graph, name) for name in ("c4", "off", "mean", "shuffle")}
    for model in dec.values():
        np.testing.assert_array_equal(model.relay_gammas, dec["off"].relay_gammas)
    actual = dec["c4"].var_alphas
    np.testing.assert_allclose(actual, 0.85 / (1 + 0.12 * np.log1p(graph.edge_cycle4_counts)))
    np.testing.assert_allclose(dec["off"].var_alphas, 0.85)
    np.testing.assert_allclose(dec["mean"].var_alphas, actual.mean())
    shuffled = dec["shuffle"].var_alphas
    assert np.any(shuffled != actual)
    bins = np.searchsorted(np.quantile(graph.prior_llrs, [0.25, 0.5, 0.75]), graph.prior_llrs)
    for degree, group in set(zip(np.diff(graph.var_ptr), bins)):
        idx = (np.diff(graph.var_ptr) == degree) & (bins == group)
        np.testing.assert_array_equal(np.sort(shuffled[idx]), np.sort(actual[idx]))

    # Regenerate a single batch and compare every method to independent serial decoding.
    syn, truth = circuit.compile_detector_sampler(seed=cell["sampler_seeds"][0]).sample(
        shots=37, separate_observables=True
    )
    with np.load(experiment[0] / "shots.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(np.packbits(syn, axis=1), data["1_dets"][:37])
        np.testing.assert_array_equal(np.packbits(truth, axis=1), data["1_obs"][:37])
        for name in report["methods"]:
            pred, _ = ablation._decoder(report, graph, name).decode_batch(syn)
            np.testing.assert_array_equal(np.packbits(pred, axis=1), data[f"1_{name}_pred"][:37])


def test_offline_replay_all_failures_and_one_shot(experiment, monkeypatch):
    path, report = experiment
    expected = sum(d["failures"] for c in report["cells"] for d in c["decoders"].values())
    assert expected > 0
    build = ablation._circuit
    # No Stim sampler is available to replay. The stored input must suffice.
    monkeypatch.setattr(ablation, "_circuit", lambda r, c: (None, build(r, c)[1]))
    result = ablation.replay(path, workers=1)
    assert result["checked"] == result["failures"] == sum(result["failed_exits"].values()) == expected
    first = result["first_failure"]
    one = ablation.replay(path, cell_index=first["cell"], method=first["method"], shot=first["shot"])
    assert one["checked"] == one["failures"] == 1
    full = ablation.replay(path, cell_index=0, method="c4", all_shots=True)
    assert full["checked"] == 74
    with np.load(path / "shots.npz") as data:
        fail = np.any(data["0_bp_osd_pred"] != data["0_obs"], axis=1)
        shot = int(np.flatnonzero(fail)[0])
        info = ablation.replay(path, cell_index=0, shot=shot)
        assert info["checked"] == 6
        assert info["decoders"]["bp_osd"]["failure"]
        assert info["decoders"]["bp_osd"]["iterations"] == data["0_bp_osd_iterations"][shot]
        assert info["truth"] == np.unpackbits(data["0_obs"][shot], count=4).tolist()


def test_replay_detects_mixed_archives_and_changed_results(experiment, tmp_path: Path, monkeypatch):
    path, _ = experiment
    (tmp_path / "report.json").write_bytes((path / "report.json").read_bytes())
    (tmp_path / "shots.npz").write_bytes(b"other experiment")
    with pytest.raises(ValueError, match="checksum"):
        ablation.replay(tmp_path)
    metadata = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    metadata["cells"][0]["detectors"] += 1
    (tmp_path / "report.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "shots.npz").write_bytes((path / "shots.npz").read_bytes())
    with pytest.raises(ValueError, match="dimensions"):
        ablation.replay(tmp_path)
    decode = ablation._decode

    def changed(*args):
        trace = decode(*args)
        trace["iterations"][0] += 1
        return trace

    monkeypatch.setattr(ablation, "_decode", changed)
    with pytest.raises(ValueError, match="cell 0, c4, shot 0, iterations"):
        ablation.replay(path, cell_index=0, method="c4", shot=0)


def test_primary_holm_family_spans_rates_but_excludes_gain_controls():
    # Exactly one D7 per p is insufficient for heterogeneity testing.
    report = {"p_values": [0.001, 0.002], "cells": [
        {"p": p, "depth": 7, "effects": {
            "off": {"p_value": test}, "mean": {"p_value": 0.001}, "shuffle": {"p_value": 1},
        }}
        for p, test in [(0.001, 0.01), (0.002, 0.04)]
    ]}
    ablation._analyze(report)
    assert [c["effects"]["off"]["p_holm"] for c in report["cells"]] == [0.02, 0.04]
    assert report["cells"][0]["effects"]["mean"]["p_holm"] == 0.004
    assert all(r["test"] is None for r in report["depth7_heterogeneity"])


@pytest.mark.parametrize("args", [
    ["run", "--shots-per-seed", "0"], ["run", "--p-values", ".02", ".02"],
    ["run", "--beta", "nan"], ["run", "--workers", "0"], ["run", "--extra-d7", "-1"],
    ["replay", "--cell", "-1"], ["replay", "--shot", "0"], ["replay", "--cell", "0", "--shot", "74"],
])
def test_invalid_inputs(args, experiment):
    with pytest.raises(SystemExit) as error:
        ablation.main([*args, "--output-dir", str(experiment[0])])
    assert error.value.code == 2
