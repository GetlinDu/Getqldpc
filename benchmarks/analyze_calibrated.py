"""Score held-out pre-decision risks and audit list expansions against v0.7."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io



def _scores(raw, calibrated, wrong):
    result = dict(shots=len(wrong), errors=int(wrong.sum()))
    for name, prob in (("raw", raw), ("calibrated", calibrated)):
        if not np.all((prob >= 0.) & (prob <= 1.)):
            raise ValueError("Expected probabilities in [0, 1]")
        # Cap the natural-log loss for a zero-probability outcome.
        likelihood = np.maximum(np.where(wrong, prob, 1. - prob), 1e-15)
        result[name + "_brier"] = float(np.mean((prob - wrong) ** 2)) if len(prob) else None
        result[name + "_logloss"] = float(-np.log(likelihood).mean()) if len(prob) else None
    return result


def _summary(row):
    fast = row["fast"]
    post = row["post_raw"] >= 0.

    def counts(mask):
        keep = row["expanded"] & mask
        before, after = row["before"][keep], row["after"][keep]
        return dict(shots=int(keep.sum()), rescued=int((before & ~after).sum()),
                    introduced=int((~before & after).sum()))

    return dict(
        fast=_scores(row["fast_raw"][fast], row["fast_risk"][fast], row["wrong"][fast]),
        post=_scores(row["post_raw"][post], row["post_risk"][post], row["wrong"][post]),
        expanded=dict(unreachable=counts(row["post_risk"] < 0.),
                      solved=counts(row["post_risk"] >= 0.)),
    )


def analyze(directory):
    report = archive_io.load_report(directory)
    if report.get("study") != "calibrated":
        raise ValueError("Expected a calibrated study")
    rows, cells = [], []
    with archive_io.open_archive(directory, report) as data:
        for cell in report["cells"]:
            i, n = cell["index"], cell["observables"]
            if n > 64:
                raise ValueError("Probe labels can represent at most 64 observables")
            if n > 64:
                raise ValueError("Probe labels require at most 64 observables")
            truth = data[f"{i}_obs"]
            # np.packbits stores the first observable in the high bit of byte 0.
            # Probe labels instead put observable l in bit l of a uint64.
            bits = np.unpackbits(truth, axis=1, count=n)
            labels = bits @ (np.uint64(1) << np.arange(n, dtype=np.uint64))
            row = dict(
                wrong=data[f"{i}_calibrated_probe_label"] != labels,
                fast=data[f"{i}_posterior_alternative"] > 0.,
                fast_raw=data[f"{i}_posterior_error_probability"],
                fast_risk=data[f"{i}_calibrated_error_probability"],
                post_raw=data[f"{i}_calibrated_probe_raw_risk"],
                post_risk=data[f"{i}_calibrated_probe_risk"],
                expanded=(data[f"{i}_calibrated_stage"] == 2) & data[f"{i}_calibrated_expanded"],
                before=(data[f"{i}_posterior_pred"] != truth).any(axis=1),
                after=(data[f"{i}_calibrated_pred"] != truth).any(axis=1),
            )
            cells.append(dict(index=i, code=cell["code"], noise=cell["noise"], p=cell["p"],
                              **_summary(row)))
            rows.append(row)
    pooled = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    return dict(shots_sha256=report["shots_sha256"], cells=cells, pooled=_summary(pooled))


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
