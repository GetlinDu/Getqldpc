"""Reproduce the BB-36 calibration sweep on a separate set of shots."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from getqldpc import CoDesignedQLDPCDecoder, make_adaptive_relay_lsd_config
from getqldpc.ablation import ARCHIVED, _circuit
from getqldpc.benchmark import bp_risk_metrics


def calibrate(workers):
    report = dict(code="bb_36", basis="Z", noise="si1000", rounds=3, p=.003,
                  params=dict(tx=ARCHIVED[0], tz=ARCHIVED[1]), decoder_seed=402000,
                  sampler_seeds=[402101, 402102], shots_per_seed=2048, trials=[])
    circuit, graph = _circuit(report, report)
    batches = [
        circuit.compile_detector_sampler(seed=s).sample(
            shots=report["shots_per_seed"], separate_observables=True
        )
        for s in report["sampler_seeds"]
    ]
    syn, truth = map(np.concatenate, zip(*batches))
    for window, beta in ((0, 0.), (0, .12), (3, .06), (4, .06), (2, .06),
                         (3, .12), (4, .12), (3, 0.), (2, .12), (2, 0.)):
        cfg = make_adaptive_relay_lsd_config(cycle4_window=window, cycle4_damping=beta)
        dec = CoDesignedQLDPCDecoder(graph, cfg, seed=report["decoder_seed"])
        try:
            pred, stats = dec.decode_batch(syn, workers=workers, trace=True)
        finally:
            dec.close()
        errors = np.any(pred != truth, axis=1)
        report["trials"].append(dict(
            config=asdict(cfg), failures=int(errors.sum()), mean_iterations=stats.mean_iterations,
            post_invocations=stats.post_invocations, damped_sweeps=stats.damped_sweeps,
            shortened_legs=stats.shortened_legs, local_eliminations=stats.local_eliminations,
            local_solves_skipped=stats.local_solves_skipped,
            risk=bp_risk_metrics(stats.shot_stages, stats.shot_bp_risk, errors),
        ))
    report["selected"] = min(report["trials"], key=lambda t: t["failures"])["config"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_adaptive"))
    args = parser.parse_args()
    calibration = calibrate(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Selected", calibration["selected"])
