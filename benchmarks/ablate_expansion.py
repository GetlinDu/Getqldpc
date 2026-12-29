"""Replay expanded OSD lists with the calibrated risk cutoff raised to one."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import ablation


def analyze(directory, workers):
    report = ablation._load_report(directory)
    if report.get("study") != "calibrated":
        raise ValueError("Expected a calibrated study")
    # Raising the cutoff can only remove expansions. Only solved, expanded
    # first lists can change. Infeasible and high-cost lists still expand.
    config = report["configs"]["calibrated"]
    cutoff = config["expansion_threshold"]
    config["expansion_threshold"] = 1.
    cells = []
    with ablation._open_archive(directory, report) as data:
        for cell in report["cells"]:
            i = cell["index"]
            graph, syn, truth = ablation._recorded_inputs(report, cell, data)
            risk = data[f"{i}_calibrated_probe_risk"]
            ids = np.flatnonzero(data[f"{i}_calibrated_expanded"] & (risk >= cutoff))
            row = dict(index=i, extra_expansions=0, rescued=0, introduced=0)
            if len(ids):
                trace = ablation._replay_trace(report, cell, graph, "calibrated", syn, ids, workers)
                np.testing.assert_allclose(trace["probe_risk"], risk[ids], rtol=1e-12, atol=0.)
                after = data[f"{i}_calibrated_pred"][ids]
                keep = trace["expanded"]
                np.testing.assert_array_equal(trace["pred"][keep], after[keep])
                wrong = (trace["pred"] != truth[ids]).any(axis=1)
                final = (after != truth[ids]).any(axis=1)
                row.update(extra_expansions=int((~keep).sum()), rescued=int((wrong & ~final).sum()),
                           introduced=int((~wrong & final).sum()))
            cells.append(row)
    pooled = {k: sum(r[k] for r in cells) for k in ("extra_expansions", "rescued", "introduced")}
    return dict(shots_sha256=report["shots_sha256"], threshold=cutoff, control_threshold=1.,
                cells=cells, pooled=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_calibrated"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = analyze(args.output_dir, args.workers)
    (args.output_dir / "expansion.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["pooled"])
