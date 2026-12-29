"""Time three decoder releases on unchanged BB-36 inputs from the v1.0 archive."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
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
from getqldpc.ablation import _recorded_inputs
from study_tools import load_baseline


SOURCE = Path(__file__).resolve().parents[1] / "results" / "memory_v100"
METHODS = ("transfer", "memory", "refined")
SIZE = 512
# Each method occupies each position twice. Reverse the order of runs for Relay seed two.
ORDERS = [order[i:] + order[:i] for order in (METHODS, METHODS[::-1]) for i in range(3)]


def _measure(cell, graph, syndromes, data, packages, configs, workers):
    seeds = cell["decoder_seeds"]
    if len(seeds) != 2 or len(syndromes) % 2 or len(syndromes) < 2 * SIZE:
        raise ValueError("Expected two Relay blocks with at least 512 shots each")
    times = {m: [] for m in METHODS}
    recorded = {m: data[f"{cell['index']}_{m}_pred"] for m in ("transfer", "memory")}
    for block, (seed, syn) in enumerate(zip(seeds, np.split(syndromes, 2))):
        start = block * len(syn)
        batch = syn[:SIZE]
        decoders, expected = {}, {}
        try:
            # Exercise all paths and check both archived versions before starting the clock.
            for m in METHODS:
                package = packages[m]
                dec = package.CoDesignedQLDPCDecoder(graph, package.DecoderConfig(**configs[m]), seed=seed)
                decoders[m] = dec
                pred, _ = dec.decode_batch(syn, workers=workers)
                if m in recorded:
                    np.testing.assert_array_equal(np.packbits(pred, axis=1), recorded[m][start:start + len(syn)])
                expected[m] = pred[:SIZE].copy()

            for order in (ORDERS if block == 0 else ORDERS[::-1]):
                for m in order:
                    t0 = perf_counter_ns()
                    pred, _ = decoders[m].decode_batch(batch, workers=workers)
                    times[m].append((perf_counter_ns() - t0) / 1000 / SIZE)
                    np.testing.assert_array_equal(pred, expected[m])
        finally:
            for dec in decoders.values():
                dec.close()
    return {m: dict(timings_us_per_shot=t, us_per_shot=float(np.median(t))) for m, t in times.items()}


def _pool(cells):
    """Use the v1.0 report's shot-weighted mean of per-setting medians."""
    weights = [c["shots"] for c in cells]
    times = {m: float(np.average([c["decoders"][m]["us_per_shot"] for c in cells], weights=weights))
             for m in METHODS}
    return dict(shots=sum(weights), us_per_shot=times)


def compare(packages, digests, output, workers):
    source = archive_io.load_report(SOURCE)
    cells = [c for c in source["cells"] if c["code"] == "bb_36"]
    if source["getqldpc"] != "1.0.0" or source["shots_per_seed"] != SIZE or len(cells) != 5:
        raise ValueError("Expected the original five BB-36 settings in results/memory_v100")
    configs = dict(cells[0]["configs"], refined=asdict(current.make_refined_relay_lsd_config(distance=6)))
    report = dict(
        study="bb36_timing", source="results/memory_v100", shots_sha256=source["shots_sha256"],
        report_sha256=sha256((SOURCE / "report.json").read_bytes()).hexdigest(),
        versions={m: packages[m].__version__ for m in METHODS}, wheels_sha256=digests,
        python=platform.python_version(), os=platform.platform(), numpy=np.__version__,
        numba=numba.__version__, scipy=scipy.__version__, stim=stim.__version__,
        workers=workers, code="bb_36", basis=source["basis"], noise=source["noise"],
        methods=METHODS, configs=configs, batch_size=SIZE, timing_orders=ORDERS + ORDERS[::-1],
        aggregation="Shot-weighted mean of the per-setting medians", cells=[],
    )
    with archive_io.open_archive(SOURCE, source) as data:
        for cell in cells:
            graph, syn, _ = _recorded_inputs(source, cell, data)
            result = {k: cell[k] for k in ("index", "rounds", "p", "shots", "decoder_seeds")}
            result["timed_offsets"] = [0, len(syn) // 2]
            result["decoders"] = _measure(cell, graph, syn, data, packages, configs, workers)
            report["cells"].append(result)
            print(cell["rounds"], cell["p"], *(f"{m} {d['us_per_shot']:.2f} us/shot"
                  for m, d in result["decoders"].items()), flush=True)
    report["by_rounds"] = {str(r): _pool([c for c in report["cells"] if c["rounds"] == r]) for r in (3, 6)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "bb36.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["by_rounds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v090", type=Path, required=True, help="Trusted v0.9.0 wheel")
    parser.add_argument("--v100", type=Path, required=True, help="Trusted v1.0.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_refined"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    if current.__version__ != "1.1.0":
        parser.error("Run the timing comparison in a v1.1.0 environment")
    packages, digests = {"refined": current}, {}
    with tempfile.TemporaryDirectory() as temp:
        for name, wheel, version in (("transfer", args.v090, "0.9.0"), ("memory", args.v100, "1.0.0")):
            packages[name] = load_baseline(wheel, Path(temp) / name, version)
            digests[name] = sha256(wheel.read_bytes()).hexdigest()
        compare(packages, digests, args.output_dir, args.workers)
