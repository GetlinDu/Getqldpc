"""Compare OSD rankings at identical per-shot pre-pruning assignment counts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect

STRATEGIES = ("bp", "balanced", "prior")


def _summary(rows, default):
    errors = {s: np.concatenate([r[s] for r in rows]) for s in STRATEGIES}
    return dict(
        shots=len(errors[default]),
        expanded=sum(r["expanded"] for r in rows),
        budget_slots=sum(r["budget_slots"] for r in rows),
        decoders={s: dict(failures=int(e.sum()), ler=float(e.mean())) for s, e in errors.items()},
        effects={s: paired_effect(e, errors[default]) for s, e in errors.items() if s != default},
    )


def compare(directory, workers, *, output=None, overwrite=False):
    """Replay only expanded shots. The ranking is never read on any other exit."""
    report = archive_io.load_report(directory)
    if report.get("study") != "transfer" or workers < 1:
        raise ValueError("Expected a transfer study and a positive worker count")
    config = report["configs"]["transfer"]
    default = config["transfer_strategy"]
    if default not in STRATEGIES:
        raise ValueError("Unknown transfer strategy")

    cells, rows, by_code, predictions = [], [], {}, {}
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            i = cell["index"]
            graph, syn, truth = ablation._recorded_inputs(report, cell, data)
            prefix = f"{i}_transfer_"
            base = data[prefix + "pred"]
            expanded = data[prefix + "expanded"]
            slots = data[prefix + "budget_slots"]
            np.testing.assert_array_equal(expanded, slots > 0)
            ids = np.flatnonzero(expanded)
            row = dict(expanded=len(ids), budget_slots=int(slots.sum()))
            row[default] = (base != truth).any(axis=1)
            for strategy in STRATEGIES:
                if strategy == default:
                    continue
                pred = base.copy()
                if len(ids):
                    config["transfer_strategy"] = strategy
                    trace = ablation._replay_trace(report, cell, graph, "transfer", syn, ids, workers)
                    for key in ("stage", "iterations", "expanded", "budget_slots", "probe_label"):
                        np.testing.assert_array_equal(trace[key], data[prefix + key][ids])
                    for key in ("probe_raw_risk", "probe_risk"):
                        np.testing.assert_allclose(trace[key], data[prefix + key][ids], rtol=1e-12, atol=0.)
                    pred[ids] = trace["pred"]
                predictions[f"{i}_{strategy}_pred"] = pred
                row[strategy] = (pred != truth).any(axis=1)
            cells.append(dict(index=i, code=cell["code"], noise=cell["noise"], p=cell["p"],
                              **_summary([row], default)))
            rows.append(row)
            by_code.setdefault(cell["code"], []).append(row)

    from getqldpc.outputs import prepare_output
    output = prepare_output(output or directory, ["budget.json", "budget.npz"], overwrite=overwrite)
    archive = output / "budget.npz"
    np.savez_compressed(archive, **predictions)
    result = dict(
        shots_sha256=report["shots_sha256"], budget_sha256=sha256(archive.read_bytes()).hexdigest(),
        default=default, strategies=list(STRATEGIES), cells=cells, pooled=_summary(rows, default),
        by_code={code: _summary(group, default) for code, group in by_code.items()},
    )
    (output / "budget.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["budget.npz", "budget.json"])
    print(compare(source, args.workers, output=output, overwrite=args.overwrite)["pooled"])
