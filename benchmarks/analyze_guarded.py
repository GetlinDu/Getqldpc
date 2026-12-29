"""Score fast BP changes against the same unreviewed decisions in the v0.6 archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from getqldpc import archive as archive_io
from getqldpc.ablation import _decoder, _recorded_inputs
from getqldpc.ablation_stats import paired_effect
from getqldpc.benchmark import wilson_ci95
from getqldpc.bp_review import BPReview


def _rates(before, after, changed):
    rescued = int((before & ~after).sum())
    introduced = int((~before & after).sum())
    n = int(changed.sum())
    correct = int((~before).sum())
    return dict(
        shots=len(before), errors_before=int(before.sum()), errors_after=int(after.sum()),
        changed=n, rescued=rescued, introduced=introduced, wrong_to_wrong=n - introduced - rescued,
        harmful_share=introduced / n if n else None,
        harmful_share_ci95=wilson_ci95(introduced, n) if n else None,
        harm_per_correct=introduced / correct if correct else None,
    )


def analyze(directory):
    report = archive_io.load_report(directory)
    if report.get("study") != "guarded":
        raise ValueError("Expected a guarded study")
    cutoff = report["configs"]["guarded"]["fast_review_ratio"]
    methods = ("accuracy", "threshold_only", "guarded")
    batches, cells = [], []
    with archive_io.open_archive(directory, report) as data:
        for i, cell in enumerate(report["cells"]):
            graph, syn, truth = _recorded_inputs(report, cell, data)
            fast = (data[f"{i}_guarded_stage"] == 0) & (data[f"{i}_guarded_iterations"] < 10)
            pred = {m: data[f"{i}_{m}_pred"] for m in ("unreviewed", "accuracy", "guarded")}
            raw = pred["unreviewed"]
            pred["threshold_only"] = raw.copy()
            # Only a v0.5 proposal could pass the threshold. Reconstruct its
            # unmodified hard decision. Initial BP never uses the Relay seed.
            dec = _decoder(report, graph, "unreviewed")
            review = BPReview(graph)
            try:
                for j in np.flatnonzero(fast & data[f"{i}_accuracy_changed"]):
                    bits, hard, stage, iters, _ = dec.decode_detailed(syn[j])
                    if stage != 0 or iters >= 10 or not np.array_equal(np.packbits(bits), raw[j]):
                        raise ValueError("Initial BP decision differs from the recorded control")
                    _, change, _ = review.review_scored(hard, cutoff)
                    if change:
                        pred["threshold_only"][j] = np.packbits((graph.obs_matrix @ hard) & 1)
            finally:
                dec.close()

            masks = {m: np.any(p[fast] != truth[fast], axis=1) for m, p in pred.items()}
            changes = {m: np.any(pred[m][fast] != raw[fast], axis=1) for m in methods}
            cells.append({m: _rates(masks["unreviewed"], masks[m], changes[m]) for m in methods})
            batches.append((masks, changes))

    errors = {m: np.concatenate([a[m] for a, _ in batches]) for m in masks}
    changed = {m: np.concatenate([b[m] for _, b in batches]) for m in methods}
    pooled = {m: _rates(errors["unreviewed"], errors[m], changed[m]) for m in methods}
    return dict(
        shots_sha256=report["shots_sha256"], cutoff=cutoff, fast_by_cell=cells, fast_pooled=pooled,
        net_fast_effect=paired_effect(errors["guarded"], errors["accuracy"]),
    )


if __name__ == "__main__":
    from study_io import add_paths, analysis_paths

    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    source, output = analysis_paths(parser, args, ["review.json"])
    summary = analyze(source)
    (output / "review.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(summary["fast_pooled"])
