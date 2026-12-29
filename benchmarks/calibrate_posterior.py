"""Select a fast BP decision threshold on v0.6 shots, before testing on fresh samples."""
import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc import CoDesignedQLDPCDecoder, make_posterior_relay_lsd_config
from getqldpc.ablation import _recorded_inputs


def calibrate(workers):
    source = Path(__file__).resolve().parents[1] / "results/guarded_v060"
    report = archive_io.load_report(source)
    # Initial BP never uses the Relay weights. Evaluate just its recorded fast exits.
    cfg = make_posterior_relay_lsd_config(fast_posterior_threshold=.5)
    rows = []
    with archive_io.open_archive(source, report) as data:
        for i, cell in enumerate(report["cells"]):
            graph, syn, truth = _recorded_inputs(report, cell, data)
            fast = (data[f"{i}_unreviewed_stage"] == 0) & (data[f"{i}_unreviewed_iterations"] < 10)
            raw = data[f"{i}_unreviewed_pred"][fast]
            dec = CoDesignedQLDPCDecoder(graph, cfg, seed=report["decoder_seed"])
            try:
                pred, trace = dec.decode_batch(syn[fast], workers=workers, trace=True)
            finally:
                dec.close()
            np.testing.assert_array_equal(trace.shot_iterations, data[f"{i}_unreviewed_iterations"][fast])
            assert not any(trace.shot_stages)
            prob = np.asarray(trace.shot_fast_alternative)
            old = (raw != truth[fast]).any(axis=1)
            new = (np.packbits(pred, axis=1) != truth[fast]).any(axis=1)
            rows.append((prob, old, new))
            print(cell["label"], cell["p"], len(prob), int((prob > 0).sum()), flush=True)
    prob, old, new = (np.concatenate(x) for x in zip(*rows))
    trials = []
    for threshold in (.50, .52, .53, .54, .55, .60, .65, .70):
        changed = prob > threshold
        harm = int((changed & ~old & new).sum())
        saved = int((changed & old & ~new).sum())
        trials.append(dict(threshold=threshold, changed=int(changed.sum()), rescued=saved,
                           introduced=harm, errors_after=int(old.sum()) + harm - saved))
    return dict(source="results/guarded_v060", shots_sha256=report["shots_sha256"],
                fast=len(prob), errors=int(old.sum()), flagged=int((prob > 0).sum()),
                flagged_errors=int(((prob > 0) & old).sum()), trials=trials)


if __name__ == "__main__":
    from study_io import add_paths, destination

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    add_paths(parser, reading=False)
    args = parser.parse_args()
    output = destination(parser, args, ["calibration.json"])
    results = calibrate(args.workers)
    (output / "calibration.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(results)
