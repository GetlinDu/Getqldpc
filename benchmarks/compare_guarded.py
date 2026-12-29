"""Compare v0.5 review with guarded review and isolate the effect of four-cycle pulses."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

import numba
import numpy as np
import scipy
import stim

from getqldpc import archive as archive_io
import getqldpc as current
from getqldpc.ablation import (
    ARCHIVED, PILOT, _circuit, _correct, _decoder, _summarize, _trace_arrays,
)
from getqldpc.ablation_stats import paired_effect
from getqldpc.encoding import get_universal_bb_depth7_schedules
from getqldpc.guarded_plot import plot_report
from study_tools import load_baseline
from compare_accuracy import review_counts

TIMED = ("accuracy", "guarded", "no_pulse")


def run_block(report, graph, syn, seed, baseline, index):
    """Use independent shot blocks for different Relay weights. Warm all paths before timing."""
    workers = report["workers"]
    arrays, decoders = {}, {}
    times = {k: [] for k in TIMED}
    try:
        for name in report["methods"]:
            if name == "accuracy":
                cfg = baseline.DecoderConfig(**report["configs"][name])
                dec = baseline.CoDesignedQLDPCDecoder(graph, cfg, seed=seed)
            else:
                dec = _decoder(dict(report, decoder_seed=seed), graph, name)
            decoders[name] = dec
            pred, t = dec.decode_batch(syn, workers=workers, trace=True)
            for key, values in _trace_arrays(pred, t).items():
                arrays[name + "_" + key] = values

        batch = syn[:report["shots_per_seed"]]
        shift = index % len(TIMED)
        order = TIMED[shift:] + TIMED[:shift]
        for sequence in (order, order[::-1]):
            for name in sequence:
                t0 = perf_counter_ns()
                pred, _ = decoders[name].decode_batch(batch, workers=workers)
                times[name].append((perf_counter_ns() - t0) / 1000 / len(batch))
                np.testing.assert_array_equal(np.packbits(pred, axis=1),
                                              arrays[name + "_pred"][:len(batch)])
    finally:
        for dec in decoders.values():
            dec.close()
    return arrays, times


def measure(report, cell, baseline):
    circuit, graph = _circuit(report, cell)
    size = report["shots_per_seed"]
    per_block = len(cell["sampler_seeds"]) // len(cell["decoder_seeds"])
    blocks = []
    times = {k: [] for k in TIMED}
    for i, seed in enumerate(cell["decoder_seeds"]):
        batches = [
            circuit.compile_detector_sampler(seed=s).sample(shots=size, separate_observables=True)
            for s in cell["sampler_seeds"][i * per_block:(i + 1) * per_block]
        ]
        syn, truth = (np.concatenate(x).astype(np.uint8) for x in zip(*batches))
        block, samples = run_block(report, graph, syn, seed, baseline, i)
        block.update(dets=np.packbits(syn, axis=1), obs=np.packbits(truth, axis=1))
        blocks.append(block)
        for k in TIMED:
            times[k].extend(samples[k])
        print(cell["label"], cell["p"], "Relay seed", seed, flush=True)
    arrays = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    cell.update(faults=graph.num_faults, detectors=graph.num_detectors,
                observables=graph.num_observables, shots=len(arrays["obs"]), depth=7, decoders={})
    errors = {}
    for name in report["methods"]:
        trace = {k.removeprefix(name + "_"): v for k, v in arrays.items() if k.startswith(name + "_")}
        errors[name] = np.any(trace["pred"] != arrays["obs"], axis=1)
        summary = _summarize(trace, errors[name], size)
        summary["damped_sweeps"] = int(trace["damped"].sum())
        if name in times:
            summary.update(us_per_shot=float(np.median(times[name])), timings_us_per_shot=times[name])
        cell["decoders"][name] = summary

    # A guard may veto a proposed fast change, never propose a new one.
    for key in ("stage", "iterations", "damped", "max_cluster"):
        for method in ("accuracy", "unreviewed"):
            np.testing.assert_array_equal(arrays["guarded_" + key], arrays[method + "_" + key])
    fast = (arrays["guarded_stage"] == 0) & (arrays["guarded_iterations"] < 10)
    ratio = arrays["guarded_fast_ratio"]
    np.testing.assert_array_equal(ratio > 0, fast & arrays["accuracy_changed"])
    np.testing.assert_array_equal(arrays["accuracy_ambiguous"], arrays["guarded_ambiguous"])
    veto = (ratio > 0) & (ratio <= report["configs"]["guarded"]["fast_review_ratio"])
    expected = np.where(veto[:, None], arrays["unreviewed_pred"], arrays["accuracy_pred"])
    np.testing.assert_array_equal(expected, arrays["guarded_pred"])
    cell["fast"] = {}
    before = errors["unreviewed"]
    for name in ("accuracy", "guarded"):
        changed = np.any(arrays[name + "_pred"] != arrays["unreviewed_pred"], axis=1)
        np.testing.assert_array_equal(changed, arrays[name + "_changed"])
        counts = review_counts(before, errors[name], arrays[name + "_ambiguous"], fast)
        counts["changed"] = int((fast & changed).sum())
        counts["wrong_to_wrong"] = int((fast & changed & before & errors[name]).sum())
        cell["fast"][name] = counts
    cell["effects"] = {key: paired_effect(errors["guarded"], errors[key])
                       for key in ("accuracy", "no_pulse", "mean")}
    cell["damping_by_seed"] = [
        paired_effect(t, c) for t, c in zip(
            np.split(errors["guarded"], len(blocks)), np.split(errors["no_pulse"], len(blocks))
        )
    ]
    return arrays


def compare(baseline, digest, output, workers, size):
    cfg = current.make_guarded_relay_lsd_config()
    controls = {
        "accuracy": baseline.make_accuracy_relay_lsd_config(),
        "guarded": cfg,
        "unreviewed": replace(cfg, review_candidates=False, fast_review_ratio=1.),
        "no_pulse": replace(cfg, cycle4_damping=0.),
        "mean": cfg,  # ablation._decoder applies the mean gain on the same stall trigger
    }
    report = dict(
        study="guarded", getqldpc=current.__version__, baseline=baseline.__version__,
        baseline_sha256=digest, python=platform.python_version(), os=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, scipy=scipy.__version__, stim=stim.__version__,
        workers=workers, shots_per_seed=size, code="mixed", basis="Z", noise="si1000", rounds=3,
        decoder_seed=604000, methods=list(controls), configs={k: asdict(v) for k, v in controls.items()},
        cells=[],
    )
    cases = [
        ("bb_36", "Archived", ARCHIVED, .002),
        ("bb_36", "Archived", ARCHIVED, .003),
        ("bb_36", "Pilot", PILOT, .003),
        ("bb_36", "D7-290", get_universal_bb_depth7_schedules()[290], .003),
        ("bb_72", "Archived", ARCHIVED, .003),
    ]
    arrays = {}
    for i, (code, name, (tx, tz), p) in enumerate(cases):
        label = code.upper().replace("_", "-") + " / " + name
        cell = dict(index=i, code=code, schedule=name, label=label, p=p, params=dict(tx=tx, tz=tz),
                    sampler_seeds=[604100 + 20*i + j for j in range(16)],
                    decoder_seeds=[report["decoder_seed"] + j for j in range(4)])
        for key, value in measure(report, cell, baseline).items():
            arrays[f"{i}_{key}"] = value
        report["cells"].append(cell)
        print({m: d["failures"] for m, d in cell["decoders"].items()}, cell["fast"], flush=True)
    for family in (("accuracy",), ("no_pulse", "mean")):
        _correct([c["effects"][key] for c in report["cells"] for key in family])
    archive_io.save_report(output, report, arrays)
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v050", type=Path, required=True, help="Trusted v0.5.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_guarded"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "0.6.0":
        parser.error("Run the comparison in a v0.6.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        old = load_baseline(args.v050, Path(temp), "0.5.0")
        compare(old, sha256(args.v050.read_bytes()).hexdigest(), args.output_dir,
                args.workers, args.shots_per_seed)
