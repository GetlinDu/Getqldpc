"""Command-Line Interface for QLDPC Encoding Circuit & Decoder Co-Design Suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .benchmark import (
    evaluate_pipeline_curve,
    plot_codesign_comparison,
    save_benchmark_artifacts,
)
from .codes import AVAILABLE_PRESETS
from .codesign import CoDesignConfig, JointCircuitDecoderOptimizer
from .decoder import (
    make_accuracy_relay_lsd_config, make_adaptive_relay_lsd_config,
    make_baseline_bplsd_config, make_baseline_bposd_config, make_calibrated_relay_lsd_config,
    make_guarded_relay_lsd_config, make_memory_relay_lsd_config, make_posterior_relay_lsd_config,
    make_refined_relay_lsd_config, make_transfer_relay_lsd_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="getqldpc",
        description=(
            "Getqldpc: Fault-Tolerant QLDPC Encoding/Syndrome-Extraction Circuit & "
            "Low-Complexity Degeneracy-Breaking Decoder Joint Co-Design Suite"
        ),
    )
    parser.add_argument(
        "--code",
        choices=sorted(AVAILABLE_PRESETS.keys()),
        default="bb_36",
        help="Target QLDPC code preset (default: bb_36; options include bb_18, bb_36, bb_72, bb_90, bb_144, hgp_58, hgp_98).",
    )
    parser.add_argument(
        "--encoding-mode",
        choices=["projective", "coherent_verified"],
        default="projective",
        help="Fault-tolerant state preparation paradigm (default: projective).",
    )
    parser.add_argument(
        "--basis",
        choices=["Z", "X"],
        default="Z",
        help="Logical state preparation basis |0>_L (Z) or |+>_L (X).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of fault-tolerant syndrome extraction rounds (default: 3).",
    )
    parser.add_argument(
        "--noise-model",
        choices=["si1000", "uniform", "phenomenological", "code_capacity"],
        default="si1000",
        help="Noise model (default: si1000 circuit-level superconducting noise).",
    )
    parser.add_argument(
        "--p-values",
        type=float,
        nargs="+",
        default=[0.001, 0.0015, 0.002, 0.003, 0.004],
        help="Physical gate error rates for Monte Carlo LER & effective-distance sweep.",
    )
    parser.add_argument(
        "--stage1-budget",
        type=int,
        default=48,
        help="Number of Stage-1 topological schedule SA evaluations (default: 48).",
    )
    parser.add_argument(
        "--stage2-trials",
        type=int,
        default=6,
        help="Number of Stage-2 decoder hyperparameter trials (default: 6).",
    )
    parser.add_argument(
        "--refined", action="store_true",
        help="Add v1.1 Refined Relay-LSD with reverse BP on costly recoveries.",
    )
    parser.add_argument(
        "--memory", action="store_true",
        help="Also evaluate v1.0 Memory Relay-LSD using the code distance (bb_36, bb_72, bb_90, bb_144).",
    )
    parser.add_argument(
        "--transfer", action="store_true",
        help="Also evaluate v0.9 Relay-LSD with cross-length calibration and balanced candidate search.",
    )
    parser.add_argument(
        "--calibrated", action="store_true",
        help="Also evaluate v0.8 Relay-LSD with calibrated posteriors and adaptive candidate expansion.",
    )
    parser.add_argument(
        "--posterior", action="store_true",
        help="Also evaluate v0.7 Relay-LSD with logical-class posteriors on fast BP and OSD lists.",
    )
    parser.add_argument(
        "--guarded", action="store_true",
        help="Also evaluate v0.6 Relay-LSD with a stronger evidence requirement for fast BP changes.",
    )
    parser.add_argument(
        "--accuracy", action="store_true",
        help="Also evaluate v0.5 Relay-LSD with logical-class review and bounded OSD.",
    )
    parser.add_argument(
        "--adaptive", action="store_true",
        help="Also evaluate adaptive Relay-LSD on the selected schedule and record diagnostics.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="CPU workers for batch decoding in validation and benchmarking (default: 1).",
    )
    parser.add_argument(
        "--val-shots",
        type=int,
        default=1000,
        help="Validation shots per Stage-2 candidate evaluation (default: 1000).",
    )
    parser.add_argument(
        "--max-shots",
        type=int,
        default=4000,
        help="Maximum Monte Carlo shots per noise point in final benchmark (default: 4000).",
    )
    parser.add_argument(
        "--target-errors",
        type=int,
        default=100,
        help="Adaptive early-stopping logical error count per point (default: 100).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for JSON, Markdown table, and comparison figure.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Master random seed for reproducibility.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.stage1_budget < 1:
        parser.error("--stage1-budget must be at least 1")
    if args.stage2_trials < 1:
        parser.error("--stage2-trials must be at least 1")
    if args.val_shots < 1:
        parser.error("--val-shots must be at least 1")
    if args.max_shots < 1:
        parser.error("--max-shots must be at least 1")
    if args.target_errors < 1:
        parser.error("--target-errors must be at least 1")
    if any(not (0.0 < p < 0.5) for p in args.p_values):
        parser.error("--p-values entries must lie strictly in (0, 0.5)")
    code = AVAILABLE_PRESETS[args.code]()
    for option in ("memory", "refined"):
        if getattr(args, option) and code.nominal_distance not in (6, 10, 12):
            parser.error(f"--{option} requires bb_36, bb_72, bb_90 or bb_144")
    print("=" * 78)
    print(f"[1/3] Loaded QLDPC Code: {code.summary()}")
    print(
        f"      Mode={args.encoding_mode}, Basis={args.basis}, Rounds={args.rounds}, Noise={args.noise_model}",
        flush=True,
    )
    print("=" * 78, flush=True)

    ref_p = float(np.median(args.p_values))
    cd_cfg = CoDesignConfig(
        encoding_mode=args.encoding_mode,
        basis=args.basis,
        rounds=args.rounds,
        noise_model=args.noise_model,
        reference_p=ref_p,
        stage1_budget=args.stage1_budget,
        stage2_decoder_trials=args.stage2_trials,
        validation_shots=args.val_shots,
        workers=args.workers,
        seed=args.seed,
    )

    print(
        f"[2/3] Running Two-Stage Circuit-Decoder Co-Design (Stage1={args.stage1_budget} schedules, ref p={ref_p})..."
    )
    optimizer = JointCircuitDecoderOptimizer(code, cd_cfg)
    cd_res = optimizer.run()
    print("      Co-Design Optimization Summary:")
    print(json.dumps(cd_res.summary_dict(), indent=2))

    pipelines = [
        (
            "Baseline Circuit + Flooding BP-OSD",
            cd_res.baseline_schedule,
            cd_res.baseline_coherent_encoder,
            make_baseline_bposd_config(),
        ),
        (
            "Baseline Circuit + Flooding BP-LSD",
            cd_res.baseline_schedule,
            cd_res.baseline_coherent_encoder,
            make_baseline_bplsd_config(),
        ),
        (
            "Co-Designed Circuit + Cycle-Relay-LSD",
            cd_res.optimized_schedule,
            cd_res.optimized_coherent_encoder,
            cd_res.optimized_decoder_config,
        ),
    ]

    if args.adaptive:
        pipelines.append(("Co-Designed Circuit + Adaptive Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_adaptive_relay_lsd_config()))
    if args.accuracy:
        pipelines.append(("Co-Designed Circuit + Accuracy Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_accuracy_relay_lsd_config()))
    if args.guarded:
        pipelines.append(("Co-Designed Circuit + Guarded Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_guarded_relay_lsd_config()))
    if args.posterior:
        pipelines.append(("Co-Designed Circuit + Posterior Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_posterior_relay_lsd_config()))
    if args.calibrated:
        pipelines.append(("Co-Designed Circuit + Calibrated Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_calibrated_relay_lsd_config()))
    if args.transfer:
        pipelines.append(("Co-Designed Circuit + Transfer Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder, make_transfer_relay_lsd_config()))
    if args.memory:
        pipelines.append(("Co-Designed Circuit + Memory Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder,
                          make_memory_relay_lsd_config(distance=code.nominal_distance)))
    if args.refined:
        pipelines.append(("Co-Designed Circuit + Refined Relay-LSD", cd_res.optimized_schedule,
                          cd_res.optimized_coherent_encoder,
                          make_refined_relay_lsd_config(distance=code.nominal_distance)))
    print(f"[3/3] Benchmarking {len(pipelines)} Pipelines across p = {args.p_values} (max_shots={args.max_shots})...")
    reports = []
    for label, sched, coh_enc, dec_cfg in pipelines:
        print(f"  -> Evaluating: {label} ...", flush=True)
        rep = evaluate_pipeline_curve(
            label=label,
            code=code,
            schedule=sched,
            decoder_config=dec_cfg,
            p_values=list(args.p_values),
            rounds=args.rounds,
            basis=args.basis,
            noise_model=args.noise_model,
            encoding_mode=args.encoding_mode,
            coherent_encoder=coh_enc,
            max_shots=args.max_shots,
            target_errors=args.target_errors,
            workers=args.workers,
            seed=args.seed,
        )
        reports.append(rep)
        d_str = (
            f"{rep.fitted_effective_distance:.2f}"
            if rep.fitted_effective_distance is not None
            else "N/A"
        )
        print(f"     Fitted effective distance d_eff = {d_str}")

    out_dir = Path(args.output_dir)
    stem = f"{args.code}_{args.encoding_mode}_{args.noise_model}"
    json_p, md_p = save_benchmark_artifacts(reports, out_dir, stem=stem)
    fig_p = plot_codesign_comparison(
        reports,
        out_dir / f"{stem}.png",
        title=f"QLDPC Circuit-Decoder Co-Design: {code.name} ({args.encoding_mode}, {args.noise_model.upper()})",
    )

    # Save co-design optimization trace alongside benchmark artifacts
    trace_p = out_dir / f"{stem}_optimization_trace.json"
    trace_p.write_text(
        json.dumps(
            {
                "summary": cd_res.summary_dict(),
                "optimized_schedule_params": cd_res.optimized_schedule.params,
                "stage1_history": cd_res.stage1_history,
                "stage2_history": cd_res.stage2_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 78)
    print(f"Artifacts saved to {out_dir.resolve()}:")
    print(f"  - Markdown Report : {md_p}")
    print(f"  - Benchmark JSON  : {json_p}")
    print(f"  - Co-Design Trace : {trace_p}")
    print(f"  - Figure (PNG)    : {fig_p}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
