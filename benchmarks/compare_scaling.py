"""Fixed-duration SI1000 scaling on the three k=12 BB codes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import stim

from getqldpc import archive as archive_io
import getqldpc as q
from getqldpc import ablation

RATES = (.0025, .003, .0035, .004, .00425, .0045, .005, .0055, .006, .0065, .007)
CODES = ("bb_72", "bb_144", "bb_288")


def _decode(graph, cell, syn, workers):
    blocks = []
    chunks = np.split(syn, len(cell["decoder_seeds"]))
    for seed, chunk in zip(cell["decoder_seeds"], chunks, strict=True):
        dec = q.CoDesignedQLDPCDecoder(graph, q.DecoderConfig(**cell["config"]), seed=seed)
        try:
            pred, _ = dec.decode_batch(chunk, workers=workers)
            blocks.append(np.packbits(pred, axis=1))
        finally:
            dec.close()
    return np.vstack(blocks)


def measure(directory, size, workers, followup=False, *, overwrite=False):
    rates = (.0065, .006875, .00725, .007625, .008) if followup else RATES
    base = 1230000 if followup else 1210000
    report = dict(study="finite_size", getqldpc=q.__version__, stim=stim.__version__, basis="Z",
                  code="mixed", noise="si1000", rounds=3, fit_max_p=.004, crossing_range=[.005, .007],
                  cells=[], workers=workers, shots_per_seed=size)
    report["followup"] = followup
    if followup:
        report["crossing_range"] = [rates[0], rates[-1]]
    data = {}
    for name in CODES:
        code = q.AVAILABLE_PRESETS[name]()
        config = q.make_refined_relay_lsd_config(distance=code.nominal_distance)
        for p in rates:
            i = len(report["cells"])
            cell = dict(index=i, code=name, distance=code.nominal_distance, shots=4*size, p=p,
                        sampler_seeds=[base + 4*i + k for k in range(4)],
                        decoder_seeds=[base + 10000 + k for k in range(2)], config=asdict(config),
                        params=dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1]))
            circuit, graph = ablation._circuit(report, cell)
            cell.update(detectors=graph.num_detectors, observables=graph.num_observables, faults=graph.num_faults)
            samples = [circuit.compile_detector_sampler(seed=s).sample(size, separate_observables=True)
                       for s in cell["sampler_seeds"]]
            syn, obs = (np.vstack(batch).astype(np.uint8) for batch in zip(*samples))
            obs = np.packbits(obs, axis=1)
            pred = _decode(graph, cell, syn, workers)
            cell["failures"] = int(np.any(pred != obs, axis=1).sum())
            report["cells"].append(cell)
            print(name, p, cell["failures"], "/", cell["shots"], flush=True)
            data.update({f"{i}_dets": np.packbits(syn, axis=1), f"{i}_obs": obs, f"{i}_pred": pred})
    _analyze(report)
    archive_io.save_report(directory, report, data, overwrite=overwrite)
    _plot(report, directory)


def replay(directory, workers):
    report = archive_io.load_report(directory)
    checked = 0
    with archive_io.open_archive(directory, report) as archive:
        for cell in report["cells"]:
            graph, syn, obs = ablation._recorded_inputs(report, cell, archive)
            pred = _decode(graph, cell, syn, workers)
            np.testing.assert_array_equal(pred, archive[f"{cell['index']}_pred"])
            if cell["failures"] != np.any(pred != obs, axis=1).sum():
                raise ValueError("Failure count mismatch")
            checked += len(pred)
    print(checked, "scaling predictions verified")


def _analyze(report):
    from getqldpc.finite_size import analyze_finite_size

    report["scaling"] = analyze_finite_size(report["cells"], fit_max_p=report["fit_max_p"],
                                            crossing_range=tuple(report["crossing_range"]))
    followup = report.setdefault("followup", False)
    if not followup:
        report["extended_max_p"] = .0045
        report["extended_fits"] = analyze_finite_size(report["cells"], fit_max_p=report["extended_max_p"])["fits"]


def _plot(report, directory):
    from getqldpc.continuous_plot import plot_followup, plot_scaling

    plot = plot_followup if report["followup"] else plot_scaling
    plot(report, directory / "scaling.png")


def analyze(directory, output=None, *, overwrite=False):
    """Recompute fits in a new report, preserving the original experiment."""
    from getqldpc.outputs import prepare_output

    output = prepare_output(output, ["report.json", "scaling.png"], overwrite=overwrite)
    report = archive_io.load_report(directory)
    if report.get("study") != "finite_size":
        raise ValueError("Expected a finite-size study")
    _analyze(report)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _plot(report, output)
    return output


if __name__ == "__main__":
    from study_io import add_paths, destination, source_path, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shots-per-seed", type=int, default=1024)
    add_paths(parser)
    parser.add_argument("--followup", action="store_true", help="Use the independent grid in OUTPUT_DIR/followup")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.shots_per_seed) < 1:
        parser.error("Workers and shots per seed must be positive")
    subdir = "followup" if args.followup else None
    if args.replay:
        replay(source_path(parser, args, subdir=subdir), args.workers)
    elif args.analyze:
        source, output = analysis_paths(parser, args, ["report.json", "scaling.png"], subdir=subdir)
        analyze(source, output, overwrite=args.overwrite)
    else:
        if args.input_dir:
            parser.error("--input-dir requires --analyze or --replay")
        output = destination(parser, args, ["report.json", "shots.npz", "scaling.png"], subdir=subdir)
        measure(output, args.shots_per_seed, args.workers, args.followup, overwrite=args.overwrite)
