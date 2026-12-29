"""Recalibrate the v0.9 initial OSD risk by distance on independent SI1000 data."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from getqldpc import archive as archive_io
from getqldpc import CoDesignedQLDPCDecoder, ablation, make_transfer_relay_lsd_config
from calibrate_transfer import fit

DISTANCES = {"bb_36": 6, "bb_72": 6, "bb_90": 10, "bb_144": 12}


def calibrate(workers, shots):
    directory = Path(__file__).resolve().parents[1] / "results/transfer_v090"
    source = archive_io.load_report(directory)
    result = dict(source="results/transfer_v090", shots_sha256=source["shots_sha256"],
                  features=["intercept", "logit_v090", "logit_raw", "log_load", "log_size"],
                  added=[], fits={})
    groups = {d: [] for d in sorted(set(DISTANCES.values()))}

    def collect(code, graph, raw, risk, label, truth):
        valid = risk >= 0.
        n = int(valid.sum())
        m = graph.num_detectors
        bits = np.unpackbits(truth[valid], axis=1, count=graph.num_observables)
        wrong = (bits @ (np.uint64(1) << np.arange(graph.num_observables, dtype=np.uint64))) != label[valid]
        groups[DISTANCES[code]].append(np.column_stack((
            np.ones(n), logit(np.clip(risk[valid], 1e-6, 1. - 1e-6)),
            logit(np.clip(raw[valid], 1e-6, 1. - 1e-6)),
            np.full(n, np.log(graph.priors.sum() / m)), np.full(n, np.log(m / 108.)), wrong,
        )))
        return n, int(wrong.sum())

    with archive_io.open_archive(directory, source) as data:
        for cell in source["cells"]:
            i = cell["index"]
            _, g = ablation._circuit(source, cell)
            collect(cell["code"], g, data[f"{i}_transfer_probe_raw_risk"],
                    data[f"{i}_transfer_probe_risk"], data[f"{i}_transfer_probe_label"], data[f"{i}_obs"])

    for code, rounds in [("bb_72", 3), *DISTANCES.items()]:
        for p in (.0025, .0035):
            i = len(result["added"])
            cell = dict(code=code, rounds=rounds, p=p, shots=shots, sampler_seed=1010000 + i,
                        decoder_seed=1011000 + i, params=dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1]))
            circuit, g = ablation._circuit(source, cell)
            syn, truth = circuit.compile_detector_sampler(seed=cell["sampler_seed"]).sample(
                shots=shots, separate_observables=True)
            dec = CoDesignedQLDPCDecoder(g, make_transfer_relay_lsd_config(), seed=cell["decoder_seed"])
            try:
                trace = ablation._decode(dec, syn, workers)
            finally:
                dec.close()
            cell["solved"], cell["wrong"] = collect(
                code, g, trace["probe_raw_risk"], trace["probe_risk"], trace["probe_label"],
                np.packbits(truth, axis=1))
            result["added"].append(cell)
            print(code, rounds, p, cell["solved"], cell["wrong"], flush=True)
    for distance, parts in groups.items():
        data = np.concatenate(parts)
        x, y = data[:, :-1], data[:, -1]
        w = fit(x, y)
        result["fits"][distance] = dict(solved=len(y), wrong=int(y.sum()), coefficients=w.tolist(),
                                       fitted_brier=float(np.mean((expit(x @ w) - y)**2)))
    return result


if __name__ == "__main__":
    from study_io import add_paths, destination

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots", type=int, default=2048)
    add_paths(parser, reading=False)
    args = parser.parse_args()
    output = destination(parser, args, ["calibration.json"])
    if min(args.shots, args.workers) < 1:
        parser.error("Workers and shots must be positive")
    report = calibrate(args.workers, args.shots)
    (output / "calibration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["fits"])
