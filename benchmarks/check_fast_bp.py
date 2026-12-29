"""Validate fast BP review on an independent, enlarged sample at p = 0.003."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import stim

import getqldpc
from getqldpc import CoDesignedQLDPCDecoder, make_accuracy_relay_lsd_config
from getqldpc.ablation import ARCHIVED, PILOT, _circuit, _correct
from getqldpc.ablation_stats import paired_effect
from getqldpc.encoding import get_universal_bb_depth7_schedules


def check(workers):
    cfg = make_accuracy_relay_lsd_config()
    # No later leg can influence acceptance before iteration 10. Use a cutoff
    # of 10 so the original checkpoint on the preceding sweep stays unchanged.
    initial = replace(cfg, bp_max_iter=10, relay_legs=0, post_mode="none",
                      shortlist_size=0, adaptive_lsd=False, review_candidates=False)
    report = dict(
        getqldpc=getqldpc.__version__, stim=stim.__version__, basis="Z", rounds=3, noise="si1000",
        code="mixed", config=asdict(cfg), decoder_seed=505000, shots_per_seed=4096, cells=[],
    )
    cases = [
        ("bb_36", "Archived", ARCHIVED), ("bb_36", "Pilot", PILOT),
        ("bb_36", "D7-290", get_universal_bb_depth7_schedules()[290]), ("bb_72", "Archived", ARCHIVED),
    ]
    for i, (code, name, (tx, tz)) in enumerate(cases):
        cell = dict(code=code, schedule=name, params=dict(tx=tx, tz=tz), p=.003,
                    sampler_seeds=[505100 + 20*i + j for j in range(16)])
        circuit, graph = _circuit(report, cell)
        raw, checked = [CoDesignedQLDPCDecoder(graph, c, seed=report["decoder_seed"])
                        for c in (initial, cfg)]
        batches = []
        try:
            for seed in cell["sampler_seeds"]:
                syn, truth = circuit.compile_detector_sampler(seed=seed).sample(
                    shots=report["shots_per_seed"], separate_observables=True
                )
                before, t = raw.decode_batch(syn, workers=workers, trace=True)
                iters = np.asarray(t.shot_iterations)
                fast = (np.asarray(t.shot_stages) == 0) & (iters < 10)
                after, v = checked.decode_batch(syn[fast], workers=workers, trace=True)
                np.testing.assert_array_equal(iters[fast], v.shot_iterations)
                if any(v.shot_stages):
                    raise AssertionError("Review changed the initial BP cohort")
                change = np.any(before[fast] != after, axis=1)
                np.testing.assert_array_equal(change, v.shot_review_changed)
                batches.append((np.any(before[fast] != truth[fast], axis=1),
                                np.any(after != truth[fast], axis=1),
                                np.asarray(v.shot_review_ambiguous), change))
        finally:
            raw.close()
            checked.close()
        pre, post, flags, changed = map(np.concatenate, zip(*batches))
        cell.update(shots=report["shots_per_seed"] * len(batches), fast_shots=len(pre),
                    errors_before=int(pre.sum()), errors_after=int(post.sum()),
                    flagged=int(flags.sum()), flagged_errors=int((flags & pre).sum()),
                    changed=int(changed.sum()), effect=paired_effect(post, pre))
        report["cells"].append(cell)
        print(code, name, len(pre), int(pre.sum()), int(post.sum()), flush=True)
    _correct([cell["effect"] for cell in report["cells"]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_accuracy"))
    args = parser.parse_args()
    result = check(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fast_bp.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
