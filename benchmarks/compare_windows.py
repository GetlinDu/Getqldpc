"""Paired full-history and causal sliding-window BB memory experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import tempfile

import numpy as np
import stim

from getqldpc import archive as archive_io
import getqldpc as current
from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect
from calibrate_memory import DISTANCES
from study_tools import load_baseline

WIDTHS = (4, 6)
METHODS = ("memory", "refined", "w4", "w6")


def _window_batch(plan, syndromes, pool):
    """Keep committed global fault IDs for independent H and observable checks."""
    def decode(syn):
        logical, hard = plan.decode_detailed(syn)
        return np.packbits(logical), np.packbits(hard)

    pred, faults = zip(*pool.map(decode, syndromes))
    return np.stack(pred), np.stack(faults)


def _check_frames(graph, syndromes, pred, faults):
    for syn, frame, packed in zip(syndromes, pred, faults, strict=True):
        ids = np.flatnonzero(np.unpackbits(packed, count=graph.num_faults))
        implied = np.bitwise_xor.reduce(graph.h_dem[:, ids], axis=1)
        obs = np.bitwise_xor.reduce(graph.obs_matrix[:, ids], axis=1)
        if not np.array_equal(implied, syn) or not np.array_equal(np.packbits(obs), frame):
            raise ValueError("Committed faults disagree with detector record or observable frame")


def _decode(cell, graph, syn, baseline, workers):
    out = {}
    seed = cell["decoder_seed"]
    for name, package in (("memory", baseline), ("refined", current)):
        cfg = package.DecoderConfig(**cell["configs"][name])
        dec = package.CoDesignedQLDPCDecoder(graph, cfg, seed=seed)
        try:
            out[name + "_pred"] = np.packbits(dec.decode_batch(syn, workers=workers)[0], axis=1)
        finally:
            dec.close()
    config = current.DecoderConfig(**cell["configs"]["refined"])
    sizes = current.projective_round_sizes(current.AVAILABLE_PRESETS[cell["code"]](), cell["rounds"])
    plans = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for width in WIDTHS:
            key = f"w{width}"
            plan = current.SlidingWindowDecoder(graph, sizes, config, window_size=width,
                                                commit_size=cell["commit_size"], seed=seed)
            try:
                pred, hard = _window_batch(plan, syn, pool)
                _check_frames(graph, syn, pred, hard)
                out[key + "_pred"], out[key + "_hard"] = pred, hard
                plans[key] = dict(width=width, windows=plan.num_windows, max_rows=int(plan.max_window_detectors))
            finally:
                plan.close()
    return out, plans


def _summarize(errors):
    return dict(shots=len(errors["refined"]),
                failures={name: int(flags.sum()) for name, flags in errors.items()},
                vs_refined={name: paired_effect(flags, errors["refined"]) for name, flags in errors.items()
                            if name != "refined"})


def compare(baseline, digest, directory, workers, size, *, overwrite=False):
    report = dict(study="windows", getqldpc=current.__version__, control=baseline.__version__,
                  wheel_sha256=digest, stim=stim.__version__, code="mixed", basis="Z", noise="si1000",
                  rounds="distance", methods=list(METHODS), shots_per_seed=size, cells=[])
    arrays = {}
    pooled = {name: [] for name in METHODS}
    for code, distance in DISTANCES.items():
        for p in (.003, .004):
            i = len(report["cells"])
            cell = dict(index=i, code=code, p=p, rounds=distance, commit_size=2,
                        params=dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1]),
                        sampler_seeds=[1140000 + i], decoder_seed=1141000 + i,
                        configs=dict(memory=asdict(baseline.make_memory_relay_lsd_config(distance=distance)),
                                     refined=asdict(current.make_refined_relay_lsd_config(distance=distance))))
            circuit, graph = ablation._circuit(report, cell)
            syn, obs = circuit.compile_detector_sampler(seed=cell["sampler_seeds"][0]).sample(
                shots=size, separate_observables=True)
            pred, plans = _decode(cell, graph, syn, baseline, workers)
            pred.update(dets=np.packbits(syn, axis=1), obs=np.packbits(obs, axis=1))
            errors = {name: (pred[name + "_pred"] != pred["obs"]).any(axis=1) for name in METHODS}
            for name, values in errors.items():
                pooled[name].append(values)
            cell.update(detectors=graph.num_detectors, observables=graph.num_observables, faults=graph.num_faults,
                        plans=plans, **_summarize(errors))
            report["cells"].append(cell)
            arrays.update({f"{i}_{k}": v for k, v in pred.items()})
            print(code, distance, p, cell["failures"], flush=True)
    report["pooled"] = _summarize({m: np.concatenate(v) for m, v in pooled.items()})
    archive_io.save_report(directory, report, arrays, overwrite=overwrite)


def replay(directory, workers):
    report = archive_io.load_report(directory)
    if report.get("study") != "windows":
        raise ValueError("Expected a window study")
    checked = 0
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            graph, syn, _ = ablation._recorded_inputs(report, cell, data)
            out, plans = _decode(cell, graph, syn, current, workers)
            if cell["plans"] != plans:
                raise ValueError("Window plan mismatch")
            for key, actual in out.items():
                np.testing.assert_array_equal(actual, data[f"{cell['index']}_{key}"])
            checked += len(syn) * len(METHODS)
            print(cell["code"], cell["p"], checked, "predictions verified", flush=True)
    return checked


if __name__ == "__main__":
    from study_io import add_paths, destination, source_path

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--v100", type=Path, help="Trusted v1.0.0 control wheel")
    mode.add_argument("--replay", action="store_true", help="Re-decode archived shots and verify committed faults")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots", type=int, default=1024)
    add_paths(parser)
    args = parser.parse_args()
    if min(args.workers, args.shots) < 1:
        parser.error("Workers and shots must be positive")
    if args.replay:
        replay(source_path(parser, args), args.workers)
    else:
        if args.input_dir:
            parser.error("--input-dir requires --replay")
        output = destination(parser, args, ["report.json", "shots.npz"])
        with tempfile.TemporaryDirectory() as temp:
            package = load_baseline(args.v100, Path(temp), "1.0.0")
            compare(package, sha256(args.v100.read_bytes()).hexdigest(), output, args.workers, args.shots,
                    overwrite=args.overwrite)
