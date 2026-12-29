"""Calibrate fast BP review on the v0.5 development seeds, separate from v0.6 evaluation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from getqldpc import CoDesignedQLDPCDecoder, DecoderConfig
from getqldpc.ablation import _circuit
from getqldpc.bp_review import BPReview


def calibrate(workers):
    path = Path(__file__).resolve().parents[1] / "results/accuracy_v050/fast_bp.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    cfg = replace(DecoderConfig(**old["config"]), bp_max_iter=10, relay_legs=0,
                  post_mode="none", shortlist_size=0, adaptive_lsd=False)
    rows = []
    for index, cell in enumerate(old["cells"]):
        circuit, graph = _circuit(old, cell)
        review = BPReview(graph, pair_context=True)
        baseline = CoDesignedQLDPCDecoder(graph, cfg, seed=old["decoder_seed"])
        raw = CoDesignedQLDPCDecoder(graph, replace(cfg, review_candidates=False), seed=old["decoder_seed"])
        try:
            for seed in cell["sampler_seeds"]:
                syn, truth = circuit.compile_detector_sampler(seed=seed).sample(
                    shots=old["shots_per_seed"], separate_observables=True
                )
                pred, t = baseline.decode_batch(syn, workers=workers, trace=True)
                fast = (np.asarray(t.shot_stages) == 0) & (np.asarray(t.shot_iterations) < 10)
                for i in np.flatnonzero(fast & t.shot_review_changed):
                    original, hard, *_ = raw.decode_detailed(syn[i])
                    _, changed, ratio = review.review_scored(hard.copy())
                    if not changed:
                        raise AssertionError("Missing v0.5 proposal")
                    _, _, adjusted = review.review_scored(hard, 1.10)
                    rows.append(dict(cell=index, seed=seed, shot=int(i), ratio=ratio, adjusted=adjusted,
                                     before=bool(np.any(original != truth[i])),
                                     after=bool(np.any(pred[i] != truth[i]))))
        finally:
            baseline.close()
            raw.close()
        print(cell["code"], cell["schedule"], len(rows), flush=True)

    trials = []
    for score in ("ratio", "adjusted"):
        for threshold in (1.0, 1.02, 1.05, 1.10, 1.15, 1.20):
            if score == "adjusted" and threshold == 1.0:
                continue  # 1.0 explicitly restores the old policy
            keep = [r for r in rows if r[score] > threshold]
            trials.append(dict(score=score, threshold=threshold, changed=len(keep),
                               rescued=sum(r["before"] and not r["after"] for r in keep),
                               introduced=sum(r["after"] and not r["before"] for r in keep)))
    return dict(source="results/accuracy_v050/fast_bp.json", proposals=rows, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_guarded"))
    args = parser.parse_args()
    results = calibrate(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(*results["trials"], sep="\n")
