"""Measure three installed decoder revisions on the same held-out syndromes."""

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
    ARCHIVED, PILOT, _circuit, _correct, _summarize, _trace_arrays,
)
from getqldpc.ablation_stats import paired_effect
from getqldpc.accuracy_plot import plot_report
from getqldpc.encoding import get_universal_bb_depth7_schedules
from study_tools import load_baseline

TIMED = ("off", "adaptive", "accuracy")


def review_counts(before, after, flags, selected):
    """Score flags against the unmodified decision, including any harmful changes."""
    return dict(
        shots=int(selected.sum()), flagged=int((selected & flags).sum()),
        flagged_errors=int((selected & flags & before).sum()),
        errors_before=int((selected & before).sum()), errors_after=int((selected & after).sum()),
        rescued=int((selected & before & ~after).sum()),
        introduced=int((selected & ~before & after).sum()),
    )


def measure(report, cell, packages):
    circuit, graph = _circuit(report, cell)
    workers, size = report["workers"], report["shots_per_seed"]
    batches = [
        circuit.compile_detector_sampler(seed=s).sample(shots=size, separate_observables=True)
        for s in cell["sampler_seeds"]
    ]
    syn, truth = (np.concatenate(x).astype(np.uint8) for x in zip(*batches))
    cell.update(faults=graph.num_faults, detectors=graph.num_detectors,
                observables=graph.num_observables, shots=len(syn), depth=7, decoders={})
    arrays = {"dets": np.packbits(syn, axis=1), "obs": np.packbits(truth, axis=1)}
    decoders, errors = {}, {}
    try:
        for name, settings in report["configs"].items():
            package = packages.get(name, current)
            dec = package.CoDesignedQLDPCDecoder(
                graph, package.DecoderConfig(**settings), seed=report["decoder_seed"]
            )
            decoders[name] = dec
            # Exercise the whole dataset before timing. Use actual old wheel implementations.
            pred, stats = dec.decode_batch(syn, workers=workers, trace=True)
            trace = _trace_arrays(pred, stats)
            errors[name] = np.any(pred != truth, axis=1)
            summary = _summarize(trace, errors[name], size)
            for attr in ("damped_sweeps", "shortened_legs", "shortlist_solved",
                         "review_ambiguous", "review_changed", "global_fallbacks"):
                if hasattr(stats, attr):
                    summary[attr] = int(getattr(stats, attr))
            cell["decoders"][name] = summary
            arrays.update({name + "_" + k: v for k, v in trace.items()})

        for key in ("stage", "iterations", "damped", "max_cluster"):
            np.testing.assert_array_equal(arrays["accuracy_" + key], arrays["unreviewed_" + key])
        changed = np.any(arrays["accuracy_pred"] != arrays["unreviewed_pred"], axis=1)
        np.testing.assert_array_equal(changed, arrays["accuracy_changed"])
        if np.any(changed & ~arrays["accuracy_ambiguous"]):
            raise AssertionError("Unflagged prediction changed")

        # Rotate first position, then reverse the order on the same input batch.
        times = {name: [] for name in TIMED}
        for rep in range(2):
            for i, start in enumerate(range(0, len(syn), size)):
                batch = syn[start:start + size]
                shift = i % len(TIMED)
                order = TIMED[shift:] + TIMED[:shift]
                for name in (order if rep == 0 else order[::-1]):
                    t0 = perf_counter_ns()
                    pred, _ = decoders[name].decode_batch(batch, workers=workers)
                    times[name].append((perf_counter_ns() - t0) / 1000 / size)
                    np.testing.assert_array_equal(np.packbits(pred, axis=1),
                                                  arrays[name + "_pred"][start:start + size])
        for name, samples in times.items():
            cell["decoders"][name].update(us_per_shot=float(np.median(samples)),
                                          timings_us_per_shot=samples)
    finally:
        for dec in decoders.values():
            dec.close()

    cell["effects"] = {m: paired_effect(errors["accuracy"], e) for m, e in errors.items()
                       if m != "accuracy"}
    stage, iters = arrays["accuracy_stage"], arrays["accuracy_iterations"]
    partitions = dict(fast_bp=(stage == 0) & (iters < 10), late_bp=(stage == 0) & (iters >= 10),
                      relay=stage == 1, post=stage == 2)
    cell["review"] = {
        k: review_counts(errors["unreviewed"], errors["accuracy"], arrays["accuracy_ambiguous"], mask)
        for k, mask in partitions.items()
    }
    return arrays


def compare(packages, digests, output, workers, size):
    cfg = current.make_accuracy_relay_lsd_config()
    configs = {
        "off": packages["off"].make_codesigned_relay_lsd_config(.85, .20, 0.),
        "adaptive": packages["adaptive"].make_adaptive_relay_lsd_config(),
        "accuracy": cfg,
        "unreviewed": replace(cfg, review_candidates=False),
        "no_pulse": replace(cfg, cycle4_damping=0.),
        "lsd_only": replace(cfg, shortlist_size=0, osd_order=8),
    }
    report = dict(
        study="accuracy", getqldpc=current.__version__, wheels_sha256=digests,
        versions={k: v.__version__ for k, v in packages.items()},
        python=platform.python_version(), os=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, scipy=scipy.__version__, stim=stim.__version__,
        workers=workers, shots_per_seed=size, code="mixed", basis="Z", noise="si1000", rounds=3,
        decoder_seed=503000, methods=list(configs), configs={k: asdict(v) for k, v in configs.items()},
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
                    sampler_seeds=[504100 + 10 * i + j for j in range(4)])
        for key, value in measure(report, cell, packages).items():
            arrays[f"{i}_{key}"] = value
        report["cells"].append(cell)
        print(label, p, {k: v["failures"] for k, v in cell["decoders"].items()},
              [round(cell["decoders"][k]["us_per_shot"], 2) for k in TIMED], flush=True)
    for family in (("off", "adaptive"), ("unreviewed", "no_pulse", "lsd_only")):
        _correct([c["effects"][k] for c in report["cells"] for k in family])
    archive_io.save_report(output, report, arrays)
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v030", type=Path, required=True, help="Trusted v0.3.0 wheel")
    parser.add_argument("--v040", type=Path, required=True, help="Trusted v0.4.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_accuracy"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "0.5.0":
        parser.error("Run the comparison in a v0.5.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        packages, digests = {}, {}
        for name, wheel, version in (("off", args.v030, "0.3.0"), ("adaptive", args.v040, "0.4.0")):
            packages[name] = load_baseline(wheel, Path(temp) / name, version)
            digests[name] = sha256(wheel.read_bytes()).hexdigest()
        compare(packages, digests, args.output_dir, args.workers, args.shots_per_seed)
