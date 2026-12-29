"""Compare calibrated decoding with a trusted v0.7.0 wheel on fresh paired BB shots."""

import argparse
from dataclasses import asdict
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
from getqldpc.ablation import ARCHIVED, _circuit, _correct, _decode, _summarize
from getqldpc.ablation_stats import paired_effect
from study_tools import load_baseline

METHODS = ("posterior", "calibrated")
# Code, noise, physical error probability, number of independent sampler batches.
CASES = (
    ("bb_36", "si1000", .003, 32),
    ("bb_72", "si1000", .003, 16),
    ("bb_90", "si1000", .004, 16),
    ("bb_144", "si1000", .004, 16),
    ("bb_72", "uniform", .003, 16),
    ("bb_144", "uniform", .004, 16),
    ("bb_144", "phenomenological", .04, 16),
    ("bb_144", "code_capacity", .09, 16),
)


def run_block(report, graph, syn, seed, baseline, index):
    """Warm both decoders on identical syndromes, then time one batch in both orders."""
    workers = report["workers"]
    methods = report["methods"]
    arrays, decoders = {}, {}
    times = {m: [] for m in methods}
    try:
        for name, package in zip(methods, (baseline, current)):
            config = package.DecoderConfig(**report["configs"][name])
            dec = package.CoDesignedQLDPCDecoder(graph, config, seed=seed)
            decoders[name] = dec
            arrays.update({f"{name}_{k}": v for k, v in _decode(dec, syn, workers).items()})
        batch = syn[:report["shots_per_seed"]]
        order = methods[::-1] if index % 2 else methods
        for sequence in (order, order[::-1]):
            for name in sequence:
                start = perf_counter_ns()
                pred, _ = decoders[name].decode_batch(batch, workers=workers)
                times[name].append((perf_counter_ns() - start) / 1000 / len(batch))
                np.testing.assert_array_equal(np.packbits(pred, axis=1),
                                              arrays[name + "_pred"][:len(batch)])
    finally:
        for dec in decoders.values():
            dec.close()
    return arrays, times


def _results(before, after, fast, post, expanded, methods=METHODS):
    """Paired comparisons on the same exits. Stage and pooled results are descriptive."""
    return dict(
        shots=len(before), expanded=int(expanded.sum()),
        decoders={m: dict(failures=int(e.sum()), ler=float(e.mean()))
                  for m, e in zip(methods, (before, after))},
        effects={methods[0]: paired_effect(after, before)},
        stage_effects={
            name: {methods[0]: paired_effect(after[mask], before[mask])}
            if mask.any() else None for name, mask in (("fast", fast), ("post", post))
        },
    )


def measure(report, cell, baseline):
    circuit, graph = _circuit(report, cell)
    methods = report["methods"]
    control, treatment = methods
    size = report["shots_per_seed"]
    seeds = np.split(np.asarray(cell["sampler_seeds"]), len(cell["decoder_seeds"]))
    blocks = []
    times = {m: [] for m in methods}
    for i, seed in enumerate(cell["decoder_seeds"]):
        batches = [
            circuit.compile_detector_sampler(seed=int(s)).sample(shots=size, separate_observables=True)
            for s in seeds[i]
        ]
        syn, truth = (np.concatenate(x).astype(np.uint8) for x in zip(*batches))
        block, samples = run_block(report, graph, syn, seed, baseline, i)
        block.update(dets=np.packbits(syn, axis=1), obs=np.packbits(truth, axis=1))
        blocks.append(block)
        for m in methods:
            times[m].extend(samples[m])
        print(cell["label"], cell["p"], "Relay seed", seed, flush=True)
    arrays = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    for key in ("stage", "iterations", "damped"):
        np.testing.assert_array_equal(arrays[control + "_" + key], arrays[treatment + "_" + key])
    stage = arrays[control + "_stage"]
    fast = (stage == 0) & (arrays[control + "_iterations"] < 10)
    errors = [np.any(arrays[m + "_pred"] != arrays["obs"], axis=1) for m in methods]
    rows = (*errors, fast, stage == 2, arrays[treatment + "_expanded"])
    cell.update(_results(*rows, methods=methods), faults=graph.num_faults, detectors=graph.num_detectors,
                observables=graph.num_observables, depth=7)
    for m, failed in zip(methods, errors):
        trace = {k.removeprefix(m + "_"): v for k, v in arrays.items() if k.startswith(m + "_")}
        summary = _summarize(trace, failed, size)
        summary.update(damped_sweeps=int(trace["damped"].sum()),
                       us_per_shot=float(np.median(times[m])), timings_us_per_shot=times[m])
        cell["decoders"][m] = summary
    return arrays, rows


def _pool(rows, methods=METHODS):
    return _results(*(np.concatenate(parts) for parts in zip(*rows)), methods=methods)


def compare(baseline, digest, output, workers, size):
    report = dict(
        study="calibrated", getqldpc=current.__version__, wheels_sha256={"posterior": digest},
        versions={"posterior": baseline.__version__},
        python=platform.python_version(), os=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, scipy=scipy.__version__, stim=stim.__version__,
        workers=workers, shots_per_seed=size, code="mixed", basis="Z", noise="mixed", rounds=3,
        decoder_seed=805000, methods=list(METHODS), cells=[],
        configs=dict(posterior=asdict(baseline.make_posterior_relay_lsd_config()),
                     calibrated=asdict(current.make_calibrated_relay_lsd_config())),
    )
    arrays, rows, by_code = {}, [], {}
    for i, (code, noise, p, count) in enumerate(CASES):
        label = code.upper().replace("_", "-") + " / " + noise
        cell = dict(index=i, code=code, schedule="Archived", label=label, noise=noise, p=p,
                    params=dict(tx=ARCHIVED[0], tz=ARCHIVED[1]),
                    sampler_seeds=[805100 + 100*i + j for j in range(count)],
                    decoder_seeds=[report["decoder_seed"] + j for j in range(4)])
        data, outcomes = measure(report, cell, baseline)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        rows.append(outcomes)
        by_code.setdefault(code, []).append(outcomes)
        report["cells"].append(cell)
        print(label, p, *(f"{m} {d['failures']} failures, {d['us_per_shot']:.2f} us/shot"
                          for m, d in cell["decoders"].items()), flush=True)
    _correct([c["effects"]["posterior"] for c in report["cells"]])
    report["pooled"] = _pool(rows)
    report["by_code"] = {code: _pool(parts) for code, parts in by_code.items()}
    archive_io.save_report(output, report, arrays)
    print(report["pooled"], flush=True)
    from getqldpc.calibrated_plot import plot_report
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v070", type=Path, required=True, help="Trusted v0.7.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_calibrated"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "0.8.0":
        parser.error("Run the comparison in a v0.8.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        baseline = load_baseline(args.v070, Path(temp), "0.7.0")
        compare(baseline, sha256(args.v070.read_bytes()).hexdigest(),
                args.output_dir, args.workers, args.shots_per_seed)
