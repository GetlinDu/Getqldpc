"""Compare adaptive decoding with a trusted v0.3.0 wheel on fresh matched BB shots."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter_ns
from zipfile import ZipFile

import numba
import numpy as np
import scipy
import stim

import getqldpc as current
from getqldpc.ablation import (
    ARCHIVED, PILOT, _circuit, _correct, _counts, _save_report, _summarize, _trace_arrays,
)
from getqldpc.ablation_stats import paired_effect
from getqldpc.adaptive_plot import plot_report
from getqldpc.benchmark import bp_risk_metrics
from getqldpc.encoding import get_universal_bb_depth7_schedules


def load_baseline(wheel, directory, version="0.3.0"):
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("getqldpc/") and name.endswith(".py"):
                archive.extract(name, directory)
    spec = importlib.util.spec_from_file_location(
        "getqldpc_v" + version.replace(".", ""), directory / "getqldpc" / "__init__.py"
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    if package.__version__ != version:
        raise ValueError(f"Expected a v{version} wheel")
    return package


def _measure(report, cell, baseline):
    circuit, graph = _circuit(report, cell)
    workers = report["workers"]
    size = report["shots_per_seed"]
    cell.update(faults=graph.num_faults, detectors=graph.num_detectors,
                observables=graph.num_observables, depth=7, decoders={})
    batches = [
        circuit.compile_detector_sampler(seed=s).sample(shots=size, separate_observables=True)
        for s in cell["sampler_seeds"]
    ]
    syn, truth = (np.concatenate(x).astype(np.uint8) for x in zip(*batches))
    cell["shots"] = len(truth)
    arrays = {"dets": np.packbits(syn, axis=1), "obs": np.packbits(truth, axis=1)}
    decoders, errors = {}, {}
    try:
        # Traced runs also warm the kernels, post-processing and worker pools.
        for name, settings in report["configs"].items():
            package = baseline if name in ("off", "static") else current
            dec = package.CoDesignedQLDPCDecoder(
                graph, package.DecoderConfig(**settings), seed=report["decoder_seed"]
            )
            decoders[name] = dec
            pred, stats = dec.decode_batch(syn, workers=workers, trace=True)
            trace = _trace_arrays(pred, stats)
            errors[name] = np.any(pred != truth, axis=1)
            summary = _summarize(trace, errors[name], size)
            if package is current:
                for attr in ("damped_sweeps", "shortened_legs", "local_eliminations",
                             "local_elimination_columns", "local_solves_skipped", "global_fallbacks"):
                    summary[attr] = getattr(stats, attr)
            if "risk" in trace:
                summary["risk"] = bp_risk_metrics(trace["stage"], trace["risk"], errors[name])
            cell["decoders"][name] = summary
            for key, values in trace.items():
                arrays[f"{name}_{key}"] = values

        # Removing only screening and peeling must not change any decoded decision.
        for key in ("pred", "stage", "iterations", "max_cluster", "damped"):
            np.testing.assert_array_equal(arrays["adaptive_" + key], arrays["full_lsd_" + key])
        a = cell["decoders"]["adaptive"]
        if a["local_eliminations"] + a["local_solves_skipped"] != cell["decoders"]["full_lsd"]["local_eliminations"]:
            raise AssertionError("Elimination budget does not reconcile")

        # Alternate order on each batch. Sampling and checking stay outside the clock.
        methods = ["off", "adaptive"]
        times = {name: [] for name in methods}
        for rep in range(2):
            for i, start in enumerate(range(0, len(syn), size)):
                batch = syn[start:start + size]
                for name in (methods if (rep + i) % 2 == 0 else methods[::-1]):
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

    cell["effect"] = paired_effect(errors["adaptive"], errors["off"])
    cell["pulse_effect"] = paired_effect(errors["adaptive"], errors["handoff"])
    cell["rescued_by_old_exit"] = _counts(arrays["off_stage"][errors["off"] & ~errors["adaptive"]])
    cell["introduced_by_new_exit"] = _counts(arrays["adaptive_stage"][errors["adaptive"] & ~errors["off"]])
    return arrays


def compare(baseline, digest, output, workers, size):
    if current.__version__ != "0.4.0":
        raise ValueError("Run the v0.4 comparison in a v0.4.0 environment")
    adaptive = current.make_adaptive_relay_lsd_config()
    configs = {
        "off": baseline.make_codesigned_relay_lsd_config(0.85, 0.20, 0.0),
        "static": baseline.make_codesigned_relay_lsd_config(0.85, 0.20, 0.12),
        "handoff": replace(adaptive, cycle4_damping=0.0),
        "full_lsd": replace(adaptive, bp_risk_threshold=0, adaptive_lsd=False),
        "adaptive": adaptive,
    }
    report = {
        "study": "adaptive", "getqldpc": current.__version__, "baseline": baseline.__version__,
        "baseline_sha256": digest, "python": platform.python_version(), "os": platform.platform(),
        "numpy": np.__version__, "numba": numba.__version__, "scipy": scipy.__version__,
        "stim": stim.__version__, "workers": workers, "shots_per_seed": size,
        "code": "mixed", "basis": "Z", "noise": "si1000", "rounds": 3,
        "decoder_seed": 403000, "methods": list(configs),
        "configs": {k: asdict(v) for k, v in configs.items()}, "cells": [],
    }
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
                    sampler_seeds=[403100 + 10 * i + j for j in range(4)])
        for key, value in _measure(report, cell, baseline).items():
            arrays[f"{i}_{key}"] = value
        report["cells"].append(cell)
        print(label, p, {k: v["failures"] for k, v in cell["decoders"].items()}, flush=True)
    for key in ("effect", "pulse_effect"):
        _correct([c[key] for c in report["cells"]])
    _save_report(output, report, arrays)
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted v0.3.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_adaptive"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    with tempfile.TemporaryDirectory() as temp:
        old = load_baseline(args.baseline, Path(temp))
        compare(old, sha256(args.baseline.read_bytes()).hexdigest(), args.output_dir,
                args.workers, args.shots_per_seed)
