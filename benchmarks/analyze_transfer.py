"""Compare held-out first-list reliability and isolate originally infeasible lists."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect
from getqldpc.scaling import crossing_resamples


def reliability(p, y):
    """Brier score and count-weighted absolute calibration error in 10 equal bins."""
    if not len(p):
        return None
    if not np.all((0. <= p) & (p <= 1.)):
        raise ValueError("Expected probabilities in [0, 1]")
    bucket = np.minimum(9, (p * 10).astype(int))
    gaps = np.bincount(bucket, weights=p - y)
    return dict(brier=float(np.mean((p - y)**2)), mean=float(p.mean()),
                ece=float(np.abs(gaps).sum() / len(p)))


def _summary(rows):
    old, new, wrong, unreachable, before, after = (np.concatenate(v) for v in zip(*rows))
    solved = old >= 0
    return dict(
        paired=paired_effect(after, before),
        solved=int(solved.sum()), wrong=int(wrong[solved].sum()),
        calibrated=reliability(old[solved], wrong[solved]),
        transfer=reliability(new[solved], wrong[solved]),
        unreachable=dict(shots=int(unreachable.sum()),
                         rescued=int((before & ~after & unreachable).sum()),
                         introduced=int((~before & after & unreachable).sum())),
    )


def analyze(directory):
    report = archive_io.load_report(directory)
    if report.get("study") != "transfer":
        raise ValueError("Expected a transfer study")
    rows, by_code, cases = [], {}, []
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            i, n = cell["index"], cell["observables"]
            if n > 64:
                raise ValueError("Probe labels require at most 64 observables")
            truth = data[f"{i}_obs"]
            labels = np.unpackbits(truth, axis=1, count=n) @ (np.uint64(1) << np.arange(n, dtype=np.uint64))
            old, new = (data[f"{i}_{m}_probe_risk"] for m in report["methods"])
            np.testing.assert_array_equal(old >= 0, new >= 0)
            np.testing.assert_array_equal(data[f"{i}_calibrated_probe_label"], data[f"{i}_transfer_probe_label"])
            wrong = data[f"{i}_transfer_probe_label"] != labels
            unreachable = (data[f"{i}_transfer_stage"] == 2) & (old < 0)
            failures = [(data[f"{i}_{m}_pred"] != truth).any(axis=1) for m in report["methods"]]
            row = (old, new, wrong, unreachable, *failures)
            rows.append(row)
            by_code.setdefault(cell["code"], []).append(row)
            cases.append(dict(index=i, code=cell["code"], p=cell["p"], **_summary([row])))
    windows = {"low": [], "high": []}
    for cell, row in zip(report["cells"], rows):
        if cell["code"] != "bb_72":
            windows["low" if cell["p"] <= report["fit_max_p"] else "high"].append(row)
    return dict(shots_sha256=report["shots_sha256"], cells=cases, pooled=_summary(rows),
                crossing_bootstrap=crossing_resamples(report),
                windows={k: _summary(v) for k, v in windows.items() if v},
                by_code={c: _summary(group) for c, group in by_code.items()})


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["diagnostics.json"])
    result = analyze(source)
    (output / "diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["pooled"])
