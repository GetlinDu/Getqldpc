"""Regression tests for v0.2.0 numerical fixes, algorithmic speedups, and CLI validation."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import stim

from getqldpc import AVAILABLE_PRESETS, cli
from getqldpc.benchmark import PointEvaluationResult, fit_effective_distance, plot_codesign_comparison
from getqldpc.codes import preset_bb_18_4_4, preset_bb_72_12_6
from getqldpc.codesign import CoDesignConfig, JointCircuitDecoderOptimizer
from getqldpc.decoder import (
    CoDesignedQLDPCDecoder,
    DecoderConfig,
    _bp_serial_nms_leg,
    _count_unsatisfied_checks,
    _run_relay_bp_single_shot,
)
from getqldpc.dem_analysis import DEMHypergraph, analyze_dem_topology
from getqldpc.encoding import (
    NoiseModelConfig,
    build_bb_algebraic_schedule,
    compile_coherent_verified_circuit,
    compile_projective_encoding_circuit,
    get_universal_bb_depth7_schedules,
    synthesize_coherent_encoder,
)
from getqldpc.gf2 import pack_bits_uint64, unpack_bits_uint64, _local_coset_descent_packed


def test_serial_bp_preserves_exact_extrinsic_accumulator_invariant() -> None:
    """_bp_serial_nms_leg must keep posterior[j] == prior_llrs[j] + sum_{d in N(j)} c2v[d->j]."""
    code = preset_bb_72_12_6()
    sched = build_bb_algebraic_schedule(code, *get_universal_bb_depth7_schedules()[0])
    cir = compile_projective_encoding_circuit(
        code, sched, rounds=3, noise=NoiseModelConfig(p=0.0025, model="si1000")
    )
    g = DEMHypergraph.from_stim_dem(
        cir.detector_error_model(approximate_disjoint_errors=True)
    )
    dets, _ = cir.compile_detector_sampler(seed=17).sample(
        shots=64, separate_observables=True
    )
    dets_u8 = dets.astype(np.uint8)
    chk_degs = g.chk_ptr[1:] - g.chk_ptr[:-1]
    chk_order = np.argsort(chk_degs, kind="stable").astype(np.int64)
    max_deg = int(chk_degs.max())
    var_alphas = np.full(g.num_faults, 0.85, dtype=np.float64)

    for s in range(dets_u8.shape[0]):
        if not dets_u8[s].any():
            continue
        c2v = np.zeros(g.chk_edges.shape[0], dtype=np.float64)
        v2c = np.empty(max_deg, dtype=np.float64)
        post = g.prior_llrs.copy()
        hard = np.zeros(g.num_faults, dtype=np.uint8)
        _bp_serial_nms_leg(
            g.num_detectors,
            g.num_faults,
            g.chk_ptr,
            g.chk_edges,
            chk_order,
            var_alphas,
            dets_u8[s],
            24,
            0.20,
            35.0,
            c2v,
            v2c,
            post,
            hard,
        )
        expected_post = g.prior_llrs.copy()
        np.add.at(expected_post, g.chk_edges, c2v)
        np.testing.assert_allclose(post, expected_post, rtol=1e-11, atol=1e-10)


def test_relay_bp_retains_leg0_when_relay_legs_degrade_syndrome() -> None:
    """Unconverged Relay-BP must not overwrite a better Leg-0 estimate with worse relay legs."""
    # Symmetric 2-check trap: Leg-0 leaves 1 unsatisfied check, whereas extreme negative
    # relay gammas flip extra variables and leave 2 unsatisfied checks.
    g = DEMHypergraph.from_stim_dem(
        stim.DetectorErrorModel(
            """
            error(0.02) D0 D1 L0
            error(0.02) D1 D2
            error(0.02) D0 D2
            """
        )
    )
    syndrome = np.array([1, 0, 0], dtype=np.uint8)  # Unreachable odd parity sum -> never converges
    chk_degs = g.chk_ptr[1:] - g.chk_ptr[:-1]
    chk_order = np.argsort(chk_degs, kind="stable").astype(np.int64)
    var_alphas = np.full(g.num_faults, 0.80, dtype=np.float64)

    # Leg-0 with 0 iterations gives hard_est = [0, 0, 0] -> unsat = 1 (only D0 unsatisfied).
    # Relay leg with extreme negative gamma forces negative anchors so hard_est = [1, 0, 0] or worse.
    bad_gammas = np.full((2, g.num_faults), -10.0, dtype=np.float64)
    hard, post, conv, stage, _ = _run_relay_bp_single_shot(
        g.num_detectors,
        g.num_faults,
        g.chk_ptr,
        g.chk_edges,
        g.chk_msg_idx,
        g.var_ptr,
        g.var_msg_idx,
        chk_order,
        int(chk_degs.max()),
        g.prior_llrs,
        var_alphas,
        syndrome,
        True,
        0,  # Leg-0 keeps prior_llrs > 0 -> hard = [0, 0, 0], unsat = 1
        0.0,
        35.0,
        2,
        0,  # Relay sets posterior = negative anchor -> hard = [1, 1, 1], if degraded must not win
        bad_gammas,
    )
    assert not conv and stage == 2
    unsat = _count_unsatisfied_checks(g.num_detectors, g.chk_ptr, g.chk_edges, hard, syndrome)
    assert unsat == 1
    np.testing.assert_array_equal(hard, np.zeros(g.num_faults, dtype=np.uint8))
    np.testing.assert_allclose(post, g.prior_llrs)


def test_two_generator_packed_coset_descent_escapes_one_generator_local_minimum() -> None:
    """2-generator local search reduces weight-3 vector to weight 1 where 1-generator stalls."""
    stabs = np.array(
        [
            [1, 1, 0, 0, 1, 1],  # wt 4
            [0, 0, 1, 1, 1, 1],  # wt 4; s0 ^ s1 = [1, 1, 1, 1, 0, 0]
        ],
        dtype=np.uint8,
    )
    vec = np.array([[1, 1, 1, 0, 0, 0]], dtype=np.uint8)  # wt 3; vec^s0 wt 3, vec^s1 wt 5, vec^s0^s1 wt 1
    packed_stabs = pack_bits_uint64(stabs)
    cand = pack_bits_uint64(vec)[0]
    w_out = _local_coset_descent_packed(cand, packed_stabs, 3, enable_pair_search=True)
    assert w_out == 1
    reduced = unpack_bits_uint64(cand[None, :], 6)[0]
    np.testing.assert_array_equal(reduced, np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8))


def test_w3_w4_census_handles_empty_columns_both_subcases_and_prior_mutation() -> None:
    """Fast bit-packed W3/W4 census matches brute force across Case A, Case B, and empty columns."""
    # Construct DEM covering Case A (first[c] == first[d]) and Case B (first[c] < first[d])
    faults = [
        "D0 D1 L0",
        "D0 D2",
        "D1 D3",
        "D2 D3",      # Case B quartet with (0, 1, 2, 3): first = [0, 0, 1, 2]
        "D4 D5 L1",
        "D4 D5",      # Case A pair with another same-first pair
        "D1 D2",      # W3 triple with (0, 1, 6): D0 D1 ^ D0 D2 ^ D1 D2 = 0, flips L0
    ]
    g = DEMHypergraph.from_stim_dem(
        stim.DetectorErrorModel("\n".join(f"error(0.01) {f}" for f in faults))
    )
    # Append an artificial empty-detector fault column to test manual graph resilience
    n_old = g.num_faults
    g.num_faults = n_old + 1
    g.h_dem = np.hstack([g.h_dem, np.zeros((g.num_detectors, 1), dtype=np.uint8)])
    g.obs_matrix = np.hstack([g.obs_matrix, np.ones((g.num_observables, 1), dtype=np.uint8)])
    g.priors = np.append(np.linspace(0.002, 0.015, n_old), 0.005)
    g.prior_llrs = np.log((1.0 - g.priors) / g.priors)
    g.var_ptr = np.append(g.var_ptr, g.var_ptr[-1])
    g.edge_cycle4_counts = np.append(g.edge_cycle4_counts, 0)

    rep = analyze_dem_topology(g)
    for weight in (3, 4):
        expected = [
            float(np.prod(g.priors[list(cols)]))
            for cols in combinations(range(g.num_faults), weight)
            if not np.any(np.bitwise_xor.reduce(g.h_dem[:, cols], axis=1))
            and np.any(np.bitwise_xor.reduce(g.obs_matrix[:, cols], axis=1))
        ]
        assert getattr(rep, f"w{weight}_logical_count") == len(expected)
        assert getattr(rep, f"w{weight}_logical_prob") == pytest.approx(sum(expected))

    # Mutating priors in-place must invalidate cached weighted_4cycle_score
    old_w_c4 = rep.weighted_4cycle_score
    g.priors *= 2.0
    rep2 = analyze_dem_topology(g)
    assert rep2.weighted_4cycle_score == pytest.approx(old_w_c4 * 4.0)


def test_hook_residuals_and_coherent_repeat_block_equivalence() -> None:
    code = preset_bb_18_4_4()
    d7 = get_universal_bb_depth7_schedules()
    assert len(d7) == 8496
    assert d7[0] == ((0, 1, 2, 3, 4, 5), (3, 4, 5, 6, 0, 1)) or len(d7[0][0]) == 6

    sched = build_bb_algebraic_schedule(code, *d7[10])
    x_hooks, z_hooks = sched.compute_hook_residuals(code)
    assert len(x_hooks) > 0 and len(z_hooks) > 0
    assert all(2 <= int(v.sum()) <= 3 for v in x_hooks)
    assert all(2 <= int(v.sum()) <= 3 for v in z_hooks)

    enc = synthesize_coherent_encoder(code, basis="Z", n_pivot_trials=24, seed=13)
    assert enc.max_hook_logical_spread >= 0
    cir = compile_coherent_verified_circuit(
        code, enc, sched, verification_rounds=3, noise=NoiseModelConfig(p=0.001, model="si1000")
    )
    assert "REPEAT 2" in str(cir)
    dem_g = DEMHypergraph.from_stim_dem(
        cir.detector_error_model(approximate_disjoint_errors=True)
    )
    assert dem_g.num_detectors == 3 * (code.mx + code.mz) + code.mz


def test_odd_vs_even_effective_distance_and_matplotlib_backend_isolation(tmp_path: Path) -> None:
    # Synthetic p^2 scaling points: for d=4 (even) -> d_eff=4.0; for d=3 (odd) -> d_eff=3.0
    pts = [
        PointEvaluationResult(
            p=p,
            shots=10000,
            logical_failures=int(round(10000 * (100.0 * p * p))),
            block_ler=100.0 * p * p,
            ler_ci95_low=50.0 * p * p,
            ler_ci95_high=150.0 * p * p,
            per_round_ler=33.0 * p * p,
            pure_bp_conv_rate=0.99,
            leg0_conv_rate=0.95,
            relay_conv_rate=0.04,
            mean_bp_iters=3.0,
            cluster_mean_size=8.0,
            cluster_p95_size=16.0,
            cluster_p99_size=24.0,
            cluster_max_size=30.0,
            dem_num_faults=200,
            wall_time_sec=0.1,
            us_per_shot=10.0,
        )
        for p in (0.001, 0.002, 0.003)
    ]
    slope_even, d_even = fit_effective_distance(pts, nominal_distance=4)
    slope_odd, d_odd = fit_effective_distance(pts, nominal_distance=3)
    assert slope_even == pytest.approx(2.0, rel=1e-2)
    assert d_even == pytest.approx(4.0, rel=1e-2)
    assert slope_odd == pytest.approx(2.0, rel=1e-2)
    assert d_odd == pytest.approx(3.0, rel=1e-2)

    backend_before = matplotlib.get_backend()
    code = AVAILABLE_PRESETS["hgp_58"]()
    opt = JointCircuitDecoderOptimizer(
        code,
        CoDesignConfig(rounds=1, stage1_budget=4, top_k_circuits=2, stage2_decoder_trials=1, validation_shots=20),
    ).run()
    from getqldpc.benchmark import PipelineBenchmarkReport

    rep = PipelineBenchmarkReport(
        label="Test",
        code_name=code.name,
        encoding_mode="projective",
        rounds=1,
        noise_model="si1000",
        schedule_depth=opt.optimized_schedule.depth,
        topology_at_ref_p=opt.optimized_topology,
        points=pts,
        fitted_power_law_slope=slope_odd,
        fitted_effective_distance=d_odd,
    )
    out_png = plot_codesign_comparison([rep], tmp_path / "isolated_fig.png", title="Test")
    assert out_png.exists()
    assert matplotlib.get_backend() == backend_before


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--rounds", "0"],
        ["--stage1-budget", "0"],
        ["--stage2-trials", "0"],
        ["--val-shots", "0"],
        ["--max-shots", "0"],
        ["--target-errors", "0"],
        ["--p-values", "0.0"],
        ["--p-values", "0.5"],
        ["--p-values", "-0.01"],
    ],
)
def test_cli_rejects_invalid_numeric_arguments(bad_args: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(bad_args)


def test_decoder_pool_reuse_and_explicit_close() -> None:
    g = DEMHypergraph.from_stim_dem(stim.DetectorErrorModel("error(0.02) D0 L0"))
    dec = CoDesignedQLDPCDecoder(g, DecoderConfig(bp_max_iter=1, relay_legs=0))
    syndromes = np.ones((130, 1), dtype=np.uint8)
    p1, _ = dec.decode_batch(syndromes, workers=2)
    pool_first = dec._pool
    assert pool_first is not None
    p2, _ = dec.decode_batch(syndromes, workers=2)
    assert dec._pool is pool_first
    np.testing.assert_array_equal(p1, p2)
    dec.close()
    assert dec._pool is None
