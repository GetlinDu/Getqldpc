"""Independent ranking, incumbent safety, telemetry and scalar/batch equivalence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import stim

from getqldpc import CoDesignedQLDPCDecoder, DEMHypergraph, ablation, cli, make_refined_relay_lsd_config
from getqldpc.benchmark import evaluate_pipeline_curve
from getqldpc.refinement import refine_recovery

ARCHIVE = Path(__file__).resolve().parents[1] / "results/refined_v110"


def test_refinement_is_opt_in_and_requires_a_memory_distance():
    assert not cli.build_parser().parse_args([]).refined
    assert cli.build_parser().parse_args(["--memory", "--refined"]).refined
    with pytest.raises(SystemExit):
        cli.main(["--code", "bb_18", "--refined"])
    with pytest.raises(ValueError, match="distance"):
        make_refined_relay_lsd_config(distance=4)
    graph = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("detector D0"))
    cfg = make_refined_relay_lsd_config(distance=12)
    with pytest.raises(ValueError, match="memory"):
        CoDesignedQLDPCDecoder(graph, replace(cfg, memory_distance=0))
    dec = CoDesignedQLDPCDecoder(graph, cfg)
    try:
        _, stats = dec.decode_batch(np.zeros((3, 1)), trace=True)
        assert stats.shot_refinement_sweeps == [0, 0, 0] and stats.refinement_sweeps == 0
    finally:
        dec.close()


@pytest.mark.parametrize("prior,cutoff,expected,sweeps", [
    ([1., 5.], 5., [0, 1], False),  # exact boundary is cheap enough
    ([1., 5.], 4., [1, 0], True),
    ([2., 2.], 0., [0, 1], True),  # keep incumbent on ties
    ([5., 1.], 0., [0, 1], True),
])
def test_safe_rerank_never_loses_the_syndrome_or_ties(prior, cutoff, expected, sweeps):
    # Two columns satisfy the same check and disagree on the observable.
    candidate = np.array([0, 1], np.uint8)
    y = np.ones(1, np.uint8)
    count, slots = refine_recovery(
        candidate, y, np.asarray(prior), np.array([[0, 1]], np.uint8),
        np.arange(3), np.zeros(2, np.int64), np.array([0, 2]), np.arange(2),
        np.arange(1), np.full(2, .6), 35., 2, cutoff, np.array([0]), 2, 4,
    )
    assert bool(count) == sweeps and 0 <= count <= 6 and slots == (4 if sweeps else 0)
    np.testing.assert_array_equal(candidate, expected)
    assert candidate.sum() == 1


@pytest.mark.archive
def test_trace_and_replay_include_independent_sweeps_and_global_parity():
    report = ablation._load_report(ARCHIVE)
    c = next(c for c in report["cells"] if c["code"] == "bb_144" and c["p"] == .003)
    i = c["index"]
    with ablation._open_archive(ARCHIVE, report) as data:
        graph, syn, _ = ablation._recorded_inputs(report, c, data)
        sweeps = data[f"{i}_refined_refinement_sweeps"]
        size = len(syn) // 2
        first = [int(np.flatnonzero(mask[:size])[0]) for mask in (sweeps > 0, sweeps == 0)]
        second = size + int(np.flatnonzero(sweeps[size:] > 0)[0])
        ids = np.resize(first, 65)
        pred = data[f"{i}_refined_pred"][ids]
        slots = data[f"{i}_refined_budget_slots"][ids]
    cfg = make_refined_relay_lsd_config(distance=12)
    dec = CoDesignedQLDPCDecoder(graph, cfg, seed=c["decoder_seeds"][0])
    try:
        traced, stats = dec.decode_batch(syn[ids], workers=2, trace=True)
        plain, total = dec.decode_batch(syn[ids])
        np.testing.assert_array_equal(traced, plain)
        np.testing.assert_array_equal(np.packbits(traced, axis=1), pred)
        np.testing.assert_array_equal(stats.shot_refinement_sweeps, sweeps[ids])
        assert stats.refinement_sweeps == total.refinement_sweeps == sweeps[ids].sum()
        assert total.shot_refinement_sweeps == []
        assert total.budget_slots == slots.sum()
        for pos, idx in enumerate(first):
            obs, hard, *_ = dec.decode_detailed(syn[idx])
            np.testing.assert_array_equal(obs, plain[pos])
            np.testing.assert_array_equal(graph.h_dem @ hard % 2, syn[idx])
    finally:
        dec.close()
    result = ablation.replay(ARCHIVE, cell_index=i, method="refined", shot=second)
    assert result["decoders"]["refined"]["refinement_sweeps"] == sweeps[second]


@pytest.mark.benchmark
def test_benchmark_warms_reverse_path_and_counts_it():
    code = ablation.AVAILABLE_PRESETS["bb_36"]()
    schedule = ablation.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    cfg = replace(make_refined_relay_lsd_config(distance=6), bp_max_iter=0, relay_legs=0, shortlist_size=1)
    report = evaluate_pipeline_curve("refined", code, schedule, cfg, [.008], rounds=2, seed=43,
                                     max_shots=8, target_errors=9, batch_size=4)
    stats = report.points[0].adaptive_diagnostics
    assert 0 <= stats["refinement_sweeps"] <= stats["candidate_expansions"] * 6
