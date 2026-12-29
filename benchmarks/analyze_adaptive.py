"""Attribute held-out failures to decoder exits using only a recorded adaptive study."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc.ablation import STAGES
from getqldpc.benchmark import bp_risk_metrics


def analyze(directory):
    report = archive_io.load_report(directory)
    if report.get("study") != "adaptive":
        raise ValueError("Expected an adaptive comparison report")
    with archive_io.open_archive(directory, report) as data:
        # The observable width can change between codes. Compare within each cell first.
        rows = []
        for c in report["cells"]:
            prefix = str(c["index"]) + "_"
            truth = data[prefix + "obs"]
            row = {}
            for name in ("off", "handoff", "adaptive"):
                row[name] = np.any(data[prefix + name + "_pred"] != truth, axis=1)
                row[name + "_stage"] = data[prefix + name + "_stage"]
                if int(row[name].sum()) != c["decoders"][name]["failures"]:
                    raise ValueError(f"Inconsistent failures for {c['label']} {name}")
            for field in ("iterations", "risk", "damped"):
                row[field] = data[prefix + "adaptive_" + field]
            rows.append(row)

    d = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    stage, failed, flags = d["adaptive_stage"], d["adaptive"], d["risk"]
    threshold = report["configs"]["adaptive"]["bp_risk_threshold"]
    summary = dict(
        shots=len(stage), shots_with_damping=int((d["damped"] > 0).sum()),
        risk=bp_risk_metrics(stage, flags, failed), bp_risk_threshold=threshold,
        early_bp_misses=int(((stage == 0) & (d["iterations"] < threshold) & failed & ~flags).sum()),
        exits={}, transitions={},
    )
    for i, label in enumerate(STAGES):
        selected = stage == i
        summary["exits"][label] = dict(
            shots=int(selected.sum()), failures=int(failed[selected].sum()),
            flagged=int(flags[selected].sum()), flagged_failures=int((flags & failed & selected).sum()),
        )

    # Each discordant shot belongs to one cell of a 3 x 3 transition matrix.
    # Rows are the reference exit. Columns are the adaptive exit.
    for ref in ("off", "handoff"):
        transition = 3 * d[ref + "_stage"] + stage
        summary["transitions"][ref] = {
            "rows": STAGES, "columns": STAGES,
            "rescued": np.bincount(transition[d[ref] & ~failed], minlength=9).reshape(3, 3).tolist(),
            "introduced": np.bincount(transition[failed & ~d[ref]], minlength=9).reshape(3, 3).tolist(),
        }
    return summary


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["failures.json"])
    summary = analyze(source)
    (output / "failures.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(summary["exits"])
