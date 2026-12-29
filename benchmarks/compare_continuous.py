"""Paired W6 vs continuous decoding, with isolated width and retry controls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numba
import numpy as np
import stim

from getqldpc import archive as archive_io
import getqldpc as q
from getqldpc import ablation
from getqldpc.ablation_stats import holm_adjust, paired_effect
from getqldpc.continuous_plot import plot_continuous
from study_tools import load_baseline
from study_tools import trace_stream as _trace


METHODS = ("fixed", "width_only", "retry_only", "adaptive")
TIMED = ("fixed", "adaptive")
SIZES = {"bb_36": 1536, "bb_72": 1024, "bb_144": 512, "bb_288": 256}


def _trace_shot(plan, graph, sizes, syn):
    if isinstance(plan, q.ContinuousWindowDecoder):
        trace = _trace(plan, sizes, syn, count_retries=True)
        ids, pred = trace["faults"], trace["frames"][-1]
        widths = trace["events"][:, 3]
        widths = np.pad(widths, (0, len(sizes) - len(widths))).astype(np.uint8)
        retries = trace["retry_counts"]
    else:
        logical, hard = plan.decode_detailed(syn)
        ids, pred = np.flatnonzero(hard), np.packbits(logical)
        widths = retries = None
    if not np.array_equal(np.bitwise_xor.reduce(graph.h_dem[:, ids], axis=1), syn):
        raise ValueError("Global detector parity mismatch")
    frame = np.bitwise_xor.reduce(graph.obs_matrix[:, ids], axis=1)
    if not np.array_equal(np.packbits(frame), pred):
        raise ValueError("Global frame mismatch")
    return pred, widths, retries


def _decode(cell, package, graph, syn, pool, workers, timing, controls=True):
    code = q.AVAILABLE_PRESETS[cell["code"]]()
    schedule = q.build_bb_algebraic_schedule(code, **cell["params"])
    sizes = q.projective_round_sizes(code, cell["rounds"])
    seed = cell["decoder_seed"]
    fixed = package.SlidingWindowDecoder(graph, sizes, package.DecoderConfig(**cell["configs"]["fixed"]),
                                         seed=seed, window_size=6, commit_size=2)
    def continuous(**options):
        return q.ContinuousWindowDecoder(
            code, schedule, q.DecoderConfig(**cell["configs"]["adaptive"]),
            noise=q.NoiseModelConfig(p=cell["p"], model="si1000"), seed=seed, **options,
        )

    current = continuous()
    plans = dict(fixed=fixed)
    if controls:
        plans.update(width_only=continuous(retry=False),
                     retry_only=continuous(min_width=6, max_width=6, retry=True))
    plans["adaptive"] = current
    out = {}
    try:
        for name, plan in plans.items():
            data = pool.map(lambda row: _trace_shot(plan, graph, sizes, row), syn)
            preds, widths, retries = zip(*data)
            out[name + "_pred"] = np.stack(preds)
            if name != "fixed":
                out[name + "_widths"] = np.stack(widths)
                out[name + "_retries"] = np.stack(retries)

        if timing:
            # Trace runs built all local templates. Compare untraced batch
            # throughput on the same two recorded subsets in both orders.
            times = {m: [] for m in TIMED}
            for start in (0, len(syn) // 2):
                block = slice(start, start + min(48, len(syn) // 2))
                chunks = np.array_split(syn[block], min(workers, len(syn[block])))
                for order in (TIMED, TIMED[::-1]):
                    for name in order:
                        t0 = perf_counter()
                        pred = np.vstack(list(pool.map(plans[name].decode_batch, chunks)))
                        times[name].append((perf_counter() - t0) * 1e6 / len(pred))
                        np.testing.assert_array_equal(np.packbits(pred, axis=1), out[name + "_pred"][block])
            cell["timings_us_per_shot"] = times
            cell["us_per_shot"] = {m: float(np.median(v)) for m, v in times.items()}
        return out, current.threshold
    finally:
        for plan in plans.values():
            plan.close()


def _summary(errors):
    stats = dict(shots=len(errors["fixed"]), failures={k: int(v.sum()) for k, v in errors.items()},
                 effect=paired_effect(errors["adaptive"], errors["fixed"]))
    for m in ("width_only", "retry_only"):
        if m in errors:
            stats["vs_" + m] = paired_effect(errors["adaptive"], errors[m])
    return stats


def compare(directory, baseline, digest, workers, shots=None, confirm=False, *, overwrite=False):
    methods = TIMED if confirm else METHODS
    base = 1270000 if confirm else 1250000
    report = dict(study="continuous", getqldpc=q.__version__, control=baseline.__version__, wheel_sha256=digest,
                  stim=stim.__version__, python=platform.python_version(), numpy=np.__version__,
                  numba=numba.__version__, workers=workers, code="mixed", rounds=12, basis="Z", noise="si1000",
                  min_width=6, max_width=8, commit_size=2, methods=list(methods), cells=[])
    arrays, pooled = {}, {m: [] for m in report["methods"]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, count in ({"bb_288": 512} if confirm else SIZES).items():
            distance = q.AVAILABLE_PRESETS[name]().nominal_distance
            size = (shots or count) // 2
            # Two new Relay seeds on independently sampled BB-288 records.
            for p in ((.005, .005) if confirm else (.0035, .005)):
                i = len(report["cells"])
                cfg = baseline.make_refined_relay_lsd_config(distance=min(12, distance))
                new = q.make_refined_relay_lsd_config(distance=distance)
                cell = dict(index=i, code=name, rounds=report["rounds"], p=p, distance=distance, shots=2*size,
                            params=dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1]),
                            sampler_seeds=[base + 2*i, base + 1 + 2*i], decoder_seed=base + 1000 + i,
                            configs=dict(fixed=asdict(cfg), adaptive=asdict(new)))
                circuit, graph = ablation._circuit(report, cell)
                samples = [circuit.compile_detector_sampler(seed=s).sample(size, separate_observables=True)
                           for s in cell["sampler_seeds"]]
                syn, obs = (np.vstack(parts).astype(np.uint8) for parts in zip(*samples))
                out, threshold = _decode(cell, baseline, graph, syn, pool, workers, not confirm, not confirm)
                out.update(dets=np.packbits(syn, axis=1), obs=np.packbits(obs, axis=1))
                errors = {m: np.any(out[m + "_pred"] != out["obs"], axis=1) for m in report["methods"]}
                for m, flags in errors.items():
                    pooled[m].append(flags)
                widths = out["adaptive_widths"]
                cell.update(_summary(errors), threshold=threshold,
                            widths=dict(Counter(map(str, widths[widths > 0]))),
                            retries=out["adaptive_retries"].sum(axis=0).tolist(),
                            detectors=graph.num_detectors, faults=graph.num_faults, observables=graph.num_observables)
                arrays.update({f"{i}_{k}": v for k, v in out.items()})
                report["cells"].append(cell)
                print(name, p, cell["failures"], cell.get("us_per_shot"), cell["retries"], flush=True)
                del graph
    for cell, value in zip(report["cells"], holm_adjust([c["effect"]["p_value"] for c in report["cells"]])):
        cell["p_holm"] = value
    report["pooled"] = _summary({m: np.concatenate(v) for m, v in pooled.items()})
    archive_io.save_report(directory, report, arrays, overwrite=overwrite)
    if not confirm:
        plot_continuous(report, directory / "comparison.png")
    print(report["pooled"])


def replay(directory, workers):
    report = archive_io.load_report(directory)
    if report["study"] != "continuous":
        raise ValueError("Expected a paired window study")
    checked = 0
    pooled = {m: [] for m in report["methods"]}
    with archive_io.open_archive(directory, report) as data, ThreadPoolExecutor(max_workers=workers) as pool:
        for cell in report["cells"]:
            spec = dict(report, shots_per_seed=cell["shots"] // 2)
            graph, syn, truth = ablation._recorded_inputs(spec, cell, data)
            out, threshold = _decode(cell, q, graph, syn, pool, workers, False,
                                     controls="width_only" in report["methods"])
            if threshold != cell["threshold"]:
                raise ValueError("Window threshold mismatch")
            for k, v in out.items():
                np.testing.assert_array_equal(v, data[f"{cell['index']}_{k}"])
            errors = {m: np.any(out[m + "_pred"] != truth, axis=1) for m in report["methods"]}
            for m in report["methods"]:
                pooled[m].append(errors[m])
            widths = out["adaptive_widths"]
            if (any(not archive_io.summaries_match(cell[k], v) for k, v in _summary(errors).items())
                    or cell["widths"] != Counter(map(str, widths[widths > 0]))
                    or cell["retries"] != out["adaptive_retries"].sum(axis=0).tolist()):
                raise ValueError("Cell statistics mismatch")
            checked += len(syn) * len(report["methods"])
            print(cell["code"], cell["p"], checked, "predictions checked", flush=True)
    expected = _summary({k: np.concatenate(v) for k, v in pooled.items()})
    if not archive_io.summaries_match(report["pooled"], expected):
        raise ValueError("Pooled statistics mismatch")


if __name__ == "__main__":
    from study_io import add_paths, destination, source_path, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--v110", type=Path, help="Trusted v1.1.0 wheel")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--plot", action="store_true")
    add_paths(parser)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots", type=int, help="Even record count per cell for smoke tests")
    parser.add_argument("--confirm", action="store_true", help="Independent BB-288 check without timing")
    args = parser.parse_args()
    subdir = "bb288" if args.confirm else None
    if args.workers < 1 or (args.shots is not None and (args.shots < 2 or args.shots % 2)):
        parser.error("Expected positive workers and an even shot count")
    if args.plot:
        if args.confirm:
            parser.error("Use getqldpc-ablation plot --input-dir PATH/bb288 for confirmation counts")
        source, output = analysis_paths(parser, args, ["comparison.png"])
        plot_continuous(archive_io.load_report(source), output / "comparison.png")
    elif args.replay:
        replay(source_path(parser, args, subdir=subdir), args.workers)
    else:
        if args.input_dir:
            parser.error("--input-dir requires --plot or --replay")
        files = ["report.json", "shots.npz"] + ([] if args.confirm else ["comparison.png"])
        output = destination(parser, args, files, subdir=subdir)
        with tempfile.TemporaryDirectory() as tmp:
            base = load_baseline(args.v110, Path(tmp), "1.1.0")
            compare(output, base, sha256(args.v110.read_bytes()).hexdigest(), args.workers,
                    args.shots, args.confirm, overwrite=args.overwrite)
