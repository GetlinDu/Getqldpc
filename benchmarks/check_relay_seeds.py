"""Repeat the BB-36 pilot's Relay seeds on the fixed v0.3.0 input, without pooling repeats."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc.ablation import _decoder, _recorded_inputs

# The pilot used one decoder seed per batch (Stim seed + 199).
PILOT_SEEDS = {"archived": (711230, 711236, 711240), "pilot": (721230, 721236, 721240)}


def check_seeds(directory: Path, workers: int) -> dict:
    report = archive_io.load_report(directory)
    if report["code"] != "bb_36" or 0.003 not in report["p_values"]:
        raise ValueError("Expected a BB-36 experiment including p = 0.003")
    results = []
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            name = cell["schedule"]
            if name not in PILOT_SEEDS or cell["p"] != 0.003:
                continue
            graph, dets, truth = _recorded_inputs(report, cell, data)
            for seed in PILOT_SEEDS[name]:
                errors = {}
                for method in ("off", "c4"):
                    dec = _decoder(dict(report, decoder_seed=seed), graph, method)
                    try:
                        pred, _ = dec.decode_batch(dets, workers=workers)
                    finally:
                        dec.close()
                    errors[method] = np.any(np.packbits(pred, axis=1) != truth, axis=1)
                off, c4 = errors["off"], errors["c4"]
                row = dict(cell=cell["index"], schedule=name, shots=len(dets), decoder_seed=seed,
                           off=int(off.sum()), c4=int(c4.sum()), off_only=int((off & ~c4).sum()),
                           c4_only=int((c4 & ~off).sum()))
                results.append(row)
                print(row, flush=True)
    return {"shots_sha256": report["shots_sha256"], "p": 0.003, "repeats": results}


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["relay_seeds.json"])
    outcome = check_seeds(source, args.workers)
    (output / "relay_seeds.json").write_text(
        json.dumps(outcome, indent=2) + "\n", encoding="utf-8"
    )
