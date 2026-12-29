"""Compare two installed decoder implementations on shared, pre-sampled BB-36 shots.

Run in the v0.2.0 environment with --baseline pointing at a trusted v0.1.1 wheel.
The archived circuit and decoder settings are fixed to isolate implementation costs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
import tracemalloc
from zipfile import ZipFile

import numba
import numpy as np
import stim

import getqldpc as current
from getqldpc.encoding import build_bb_algebraic_schedule

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (25221, 34567, 49761)
SHOTS = 1024
REPEATS = 3


def load_baseline(wheel: Path, directory: Path):
    """Load the wheel under a separate name so both decoders share one process."""
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("getqldpc/") and name.endswith(".py"):
                archive.extract(name, directory)
    spec = importlib.util.spec_from_file_location(
        "getqldpc_v011", directory / "getqldpc" / "__init__.py"
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    if package.__version__ != "0.1.1" or current.__version__ != "0.2.0":
        raise ValueError("This benchmark requires the v0.1.1 wheel and the v0.2.0 environment.")
    return package


def compare(baseline, trace: dict) -> dict:
    code = current.AVAILABLE_PRESETS["bb_36"]()
    schedule = build_bb_algebraic_schedule(code, **trace["optimized_schedule_params"])
    config = trace["summary"]["optimized_decoder"].copy()
    assert config.pop("bp_schedule") == "serial"
    results = {
        "python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
        "numpy": np.__version__, "numba": numba.__version__, "stim": stim.__version__,
        "code": "bb_36", "basis": "Z", "rounds": 3, "noise": "si1000",
        "schedule": schedule.params, "decoder": asdict(current.make_codesigned_relay_lsd_config(**config)),
        "sampler_seeds": SEEDS, "decoder_seed_offset": 199, "shots_per_seed": SHOTS,
        "repeats": REPEATS, "points": [],
    }
    rates = (0.001, 0.002, 0.003)
    cases = {}
    for p in rates:
        circuit = current.compile_projective_encoding_circuit(
            code, schedule, rounds=3, basis="Z", noise=current.NoiseModelConfig(p=p)
        )
        graph = current.DEMHypergraph.from_stim_dem(
            circuit.detector_error_model(approximate_disjoint_errors=True)
        )
        point = {"p": p, "faults": graph.num_faults, "trials": []}
        results["points"].append(point)
        cases[p] = circuit, graph, point

    # Rotate noise points as well as versions to distribute CPU load variation.
    for i, seed in enumerate(SEEDS):
        for p in rates[i:] + rates[:i]:
            circuit, graph, point = cases[p]
            dets, obs = circuit.compile_detector_sampler(seed=seed).sample(
                shots=SHOTS, separate_observables=True
            )
            dets = dets.astype(np.uint8)
            runs = {}
            for name, package, workers in (
                ("v0.1.1", baseline, 1), ("v0.2.0", current, 1), ("v0.2.0_x4", current, 4)
            ):
                cfg = package.make_codesigned_relay_lsd_config(**config)
                decoder = package.CoDesignedQLDPCDecoder(graph, cfg, seed=seed + 199)
                kwargs = {"workers": workers} if package is current else {}
                runs[name] = (decoder.decode_batch, kwargs)
            # Warm all paths, including post-processing, before rotating the timing order.
            reference, telemetry = runs["v0.1.1"][0](dets)
            trial = {
                "seed": seed, "failures": int(np.any(reference != obs, axis=1).sum()),
                "post_invocations": telemetry.post_invocations,
                "iterations": telemetry.total_bp_iterations,
                "decode_ms": {name: [] for name in runs},
            }
            for name, (decode, kwargs) in runs.items():
                if name != "v0.1.1":
                    decode(dets, **kwargs)
            names = list(runs)
            for rep in range(REPEATS):
                for name in names[rep:] + names[:rep]:
                    decode, kwargs = runs[name]
                    start = time.perf_counter_ns()
                    pred, stats = decode(dets, **kwargs)
                    trial["decode_ms"][name].append((time.perf_counter_ns() - start) / 1e6)
                    np.testing.assert_array_equal(pred, reference)
                    for key, value in vars(telemetry).items():
                        if getattr(stats, key) != value:
                            raise AssertionError(f"{name}, p={p}, seed={seed}: {key} changed")
            point["trials"].append(trial)
            print(p, seed, trial["failures"], {k: round(float(np.median(v)), 2)
                  for k, v in trial["decode_ms"].items()}, flush=True)
            if p == 0.002 and seed == SEEDS[0]:
                # A separate run measures traced allocations, excluding the graph and input.
                point["peak_traced_bytes"] = {}
                for name, (decode, kwargs) in runs.items():
                    tracemalloc.start()
                    try:
                        decode(dets, **kwargs)
                        point["peak_traced_bytes"][name] = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()

    for point in results["points"]:
        point["median_us_per_shot"] = {
            name: float(np.median([row["decode_ms"][name] for row in point["trials"]])) * 1000 / SHOTS
            for name in runs
        }
        point["prediction_mismatches"] = 0  # Reaching here requires equality on every timed call.
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted v0.1.1 wheel")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_decoder"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "decoder_v020.json"
    if output.exists():
        parser.error(f"{output} already exists. Choose a new directory.")
    trace_path = ROOT / "results" / "bb_36_projective_si1000_optimization_trace.json"
    with tempfile.TemporaryDirectory() as scratch:
        old = load_baseline(args.baseline, Path(scratch))
        data = compare(old, json.loads(trace_path.read_text(encoding="utf-8")))
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(data, indent=2) + "\n")
