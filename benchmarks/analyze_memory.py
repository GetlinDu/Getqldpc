"""Score original OSD probes and compare low-noise outcomes on matched shots."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc import ablation
from getqldpc.ablation_stats import paired_effect
from getqldpc.benchmark import wilson_ci95
from analyze_transfer import reliability


def summarize(rows):
    old, new, wrong, before, after, retries = (np.concatenate(v) for v in zip(*rows))
    solved = old >= 0
    n, k = int(solved.sum()), int(wrong[solved].sum())
    return dict(
        solved=n, wrong=k, wilson95=list(wilson_ci95(k, n)),
        transfer=reliability(old[solved], wrong[solved]),
        memory=reliability(new[solved], wrong[solved]),
        paired=paired_effect(after, before),
        retry_counts=np.bincount(retries, minlength=3).tolist(),
    )


def analyze(directory):
    report = archive_io.load_report(directory)
    if report.get("study") != "memory" or report["methods"] != ["transfer", "memory"]:
        raise ValueError("Expected a paired memory study")
    rows, cases, paths = [], [], []
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            i, n = cell["index"], cell["observables"]
            if n > 64:
                raise ValueError("Probe labels require at most 64 observables")
            truth = data[f"{i}_obs"]
            labels = np.unpackbits(truth, axis=1, count=n) @ (np.uint64(1) << np.arange(n, dtype=np.uint64))
            old, new = (data[f"{i}_{m}_probe_risk"] for m in report["methods"])
            np.testing.assert_array_equal(old >= 0, new >= 0)
            np.testing.assert_array_equal(data[f"{i}_memory_probe_label"], data[f"{i}_transfer_probe_label"])
            wrong = data[f"{i}_transfer_probe_label"] != labels
            failures = [(data[f"{i}_{m}_pred"] != truth).any(axis=1) for m in report["methods"]]
            row = (old, new, wrong, *failures, data[f"{i}_memory_memory_retries"])
            rows.append(row)
            previous, current = (data[f"{i}_{m}_expanded"] for m in report["methods"])
            paths.append((previous, current))
            cases.append(dict(index=i, code=cell["code"], arm=cell["arm"], p=cell["p"],
                              rounds=cell["rounds"], **summarize([row])))

    def grouped(key):
        return {value: summarize([row for c, row in zip(cases, rows) if c[key] == value])
                for value in sorted({c[key] for c in cases})}

    # Matched subgroups distinguish new rankings on the common list from
    # changes in which syndromes trigger an expansion.
    old_gate, gate = map(np.concatenate, zip(*paths))
    before, after, retries = (np.concatenate([row[i] for row in rows]) for i in (3, 4, 5))
    changes = {}
    for name, mask in [("shared_retried", old_gate & gate & (retries > 0)),
                       ("newly_expanded", ~old_gate & gate),
                       ("skipped", old_gate & ~gate),
                       ("unchanged", (old_gate == gate) & (retries == 0))]:
        changes[name] = paired_effect(after[mask], before[mask]) if mask.any() else None
    return dict(shots_sha256=report["shots_sha256"], cells=cases, pooled=summarize(rows), changes=changes,
                by_code=grouped("code"), by_rate=grouped("p"), by_arm=grouped("arm"))


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["diagnostics.json"])
    result = analyze(source)
    (output / "diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["pooled"])
