"""Check the fast BP posterior against observed errors, only where a list exists."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc.ablation import _load_report, _open_archive
from getqldpc.benchmark import wilson_ci95


def summarize(prob, wrong):
    n = len(prob)
    errors = int(wrong.sum())
    return dict(
        shots=n, errors=errors, estimated=float(prob.mean()) if n else None,
        observed=errors / n if n else None, ci95=wilson_ci95(errors, n) if n else None,
        brier=float(np.mean((prob - wrong) ** 2)) if n else None,
    )


def analyze(directory):
    report = _load_report(directory)
    if report.get("study") != "posterior":
        raise ValueError("Expected a posterior study")
    rows, cells = [], []
    with _open_archive(directory, report) as data:
        for i, cell in enumerate(report["cells"]):
            fast = (data[f"{i}_posterior_stage"] == 0) & (data[f"{i}_posterior_iterations"] < 10)
            selected = fast & data[f"{i}_posterior_ambiguous"]
            risk = data[f"{i}_posterior_error_probability"]
            alt = data[f"{i}_posterior_alternative"]
            wrong = np.any(data[f"{i}_unreviewed_pred"] != data[f"{i}_obs"], axis=1)
            if not (np.all((risk >= 0.) & (risk <= 1.)) and np.all(alt <= risk + 1e-12)
                    and not risk[~selected].any()):
                raise ValueError("Posterior scores inconsistent with the review mask")
            sample = risk[selected], wrong[selected]
            cells.append(summarize(*sample))
            rows.append(sample)
    prob, wrong = (np.concatenate(x) for x in zip(*rows))
    bands = []
    for lo, hi in ((0., .25), (.25, .5), (.5, .75), (.75, 1.)):
        keep = (prob > lo) & (prob <= hi)
        if lo == 0:
            keep |= prob == 0
        bands.append(dict(lower=lo, upper=hi, **summarize(prob[keep], wrong[keep])))
    return dict(shots_sha256=report["shots_sha256"], cells=cells, bands=bands,
                pooled=summarize(prob, wrong))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_posterior"))
    args = parser.parse_args()
    result = analyze(args.output_dir)
    (args.output_dir / "reliability.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["pooled"], result["bands"])
