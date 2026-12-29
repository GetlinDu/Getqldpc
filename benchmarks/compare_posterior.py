"""Compare the v0.7 logical posterior with trusted v0.5 and v0.6 wheels on fresh paired shots."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

import numba
import numpy as np
import scipy
import stim

from getqldpc import archive as archive_io
import getqldpc as current
from getqldpc.ablation import (
    ARCHIVED, PILOT, _circuit, _correct, _decode, _summarize,
)
from getqldpc.ablation_stats import paired_effect
from getqldpc.benchmark import wilson_ci95
from getqldpc.encoding import get_universal_bb_depth7_schedules
from compare_accuracy import review_counts
from study_tools import load_baseline

BASELINES = ("accuracy", "guarded")
TIMED = (*BASELINES, "posterior")


def run_block(report, graph, syn, seed, packages, index):
    """Warm every method on the same inputs, then rotate and reverse timing order."""
    workers = report["workers"]
    arrays, decoders = {}, {}
    times = {m: [] for m in TIMED}
    try:
        for name, settings in report["configs"].items():
            package = packages.get(name, current)
            dec = package.CoDesignedQLDPCDecoder(graph, package.DecoderConfig(**settings), seed=seed)
            decoders[name] = dec
            trace = _decode(dec, syn, workers)
            arrays.update({name + "_" + k: v for k, v in trace.items()})
        batch = syn[:report["shots_per_seed"]]
        shift = index % len(TIMED)
        order = TIMED[shift:] + TIMED[:shift]
        for sequence in (order, order[::-1]):
            for name in sequence:
                start = perf_counter_ns()
                pred, _ = decoders[name].decode_batch(batch, workers=workers)
                times[name].append((perf_counter_ns() - start) / 1000 / len(batch))
                np.testing.assert_array_equal(np.packbits(pred, axis=1),
                                              arrays[name + "_pred"][:len(batch)])
    finally:
        for dec in decoders.values():
            dec.close()
    return arrays, times


def _rates(counts):
    """Keep flag detection separate from making a successful correction."""
    n, bad, errors = counts["changed"], counts["introduced"], counts["errors_before"]
    correct, flags = counts["shots"] - errors, counts["flagged"]
    return dict(
        counts,
        harmful_share=bad / n if n else None,
        harmful_share_ci95=wilson_ci95(bad, n) if n else None,
        harm_per_correct=bad / correct if correct else None,
        precision=counts["rescued"] / n if n else None,
        recall=counts["rescued"] / errors if errors else None,
        flag_precision=counts["flagged_errors"] / flags if flags else None,
        flag_recall=counts["flagged_errors"] / errors if errors else None,
    )


def _effects(errors):
    return {m: paired_effect(errors["posterior"], errors[m]) for m in BASELINES}


def _stage_effects(errors, masks):
    """Descriptive paired results on each intervention's exits. P-values are unadjusted."""
    return {
        stage: _effects({m: e[mask] for m, e in errors.items()}) if mask.any() else None
        for stage, mask in masks.items()
    }


def measure(report, cell, packages):
    circuit, graph = _circuit(report, cell)
    size = report["shots_per_seed"]
    seeds = np.split(np.asarray(cell["sampler_seeds"]), len(cell["decoder_seeds"]))
    blocks = []
    times = {m: [] for m in TIMED}
    for i, seed in enumerate(cell["decoder_seeds"]):
        batches = [
            circuit.compile_detector_sampler(seed=int(s)).sample(shots=size, separate_observables=True)
            for s in seeds[i]
        ]
        syn, truth = (np.concatenate(x).astype(np.uint8) for x in zip(*batches))
        block, samples = run_block(report, graph, syn, seed, packages, i)
        block.update(dets=np.packbits(syn, axis=1), obs=np.packbits(truth, axis=1))
        blocks.append(block)
        for m in TIMED:
            times[m].extend(samples[m])
        print(cell["label"], cell["p"], "Relay seed", seed, flush=True)
    arrays = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    cell.update(faults=graph.num_faults, detectors=graph.num_detectors,
                observables=graph.num_observables, shots=len(arrays["obs"]), depth=7, decoders={})
    errors = {}
    for m in report["methods"]:
        trace = {k.removeprefix(m + "_"): v for k, v in arrays.items() if k.startswith(m + "_")}
        errors[m] = np.any(trace["pred"] != arrays["obs"], axis=1)
        summary = _summarize(trace, errors[m], size)
        summary["damped_sweeps"] = int(trace["damped"].sum())
        if m in times:
            summary.update(us_per_shot=float(np.median(times[m])), timings_us_per_shot=times[m])
        cell["decoders"][m] = summary

    # Posterior OSD can revise the raw post-processing solution before BP review.
    stage = arrays["unreviewed_stage"]
    fast = (stage == 0) & (arrays["unreviewed_iterations"] < 10)
    masks = {"fast": fast, "post": stage == 2}
    counts = {}
    for m in TIMED:
        for key in ("stage", "iterations", "damped", "max_cluster"):
            np.testing.assert_array_equal(arrays[m + "_" + key], arrays["unreviewed_" + key])
        pred = arrays[m + "_pred"]
        # v0.5 and v0.6 still agree outside fast BP, including all post exits.
        comparable = stage != 2 if m == "posterior" else np.ones_like(fast)
        fixed = comparable & ~fast
        np.testing.assert_array_equal(pred[fixed], arrays["accuracy_pred"][fixed])
        changed = np.any(pred != arrays["unreviewed_pred"], axis=1)
        np.testing.assert_array_equal(changed[comparable], arrays[m + "_changed"][comparable])
        flags = arrays[m + "_ambiguous"]
        if np.any(comparable & changed & ~flags):
            raise AssertionError("A prediction changed without a competing logical class")
        if m == "posterior":
            prob = arrays["posterior_alternative"][fast]
            cutoff = report["configs"][m]["fast_posterior_threshold"]
            np.testing.assert_array_equal(prob > 0, flags[fast])
            np.testing.assert_array_equal(prob > cutoff, changed[fast])
        row = review_counts(errors["unreviewed"], errors[m], flags, fast)
        row["changed"] = int((fast & changed).sum())
        row["wrong_to_wrong"] = int((fast & changed & errors["unreviewed"] & errors[m]).sum())
        counts[m] = row
    cell["fast"] = {m: _rates(row) for m, row in counts.items()}
    cell["effects"] = _effects(errors)
    cell["stage_effects"] = _stage_effects(errors, masks)
    return arrays, errors, counts, masks


def compare(packages, digests, output, workers, size):
    configs = {
        "accuracy": packages["accuracy"].make_accuracy_relay_lsd_config(),
        "guarded": packages["guarded"].make_guarded_relay_lsd_config(),
        "posterior": current.make_posterior_relay_lsd_config(),
        "unreviewed": replace(current.make_accuracy_relay_lsd_config(), review_candidates=False),
    }
    report = dict(
        study="posterior", getqldpc=current.__version__, wheels_sha256=digests,
        versions={k: v.__version__ for k, v in packages.items()},
        python=platform.python_version(), os=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, scipy=scipy.__version__, stim=stim.__version__,
        workers=workers, shots_per_seed=size, code="mixed", basis="Z", noise="si1000", rounds=3,
        decoder_seed=707000, methods=list(configs), configs={k: asdict(v) for k, v in configs.items()},
        cells=[],
    )
    cases = [
        ("bb_36", "Archived", ARCHIVED, .002),
        ("bb_36", "Archived", ARCHIVED, .003),
        ("bb_36", "Pilot", PILOT, .003),
        ("bb_36", "D7-290", get_universal_bb_depth7_schedules()[290], .003),
        ("bb_72", "Archived", ARCHIVED, .003),
    ]
    arrays, failures, counts, partitions = {}, [], [], []
    for i, (code, name, (tx, tz), p) in enumerate(cases):
        label = code.upper().replace("_", "-") + " / " + name
        cell = dict(index=i, code=code, schedule=name, label=label, p=p, params=dict(tx=tx, tz=tz),
                    sampler_seeds=[707100 + 20*i + j for j in range(16)],
                    decoder_seeds=[report["decoder_seed"] + j for j in range(4)])
        data, errors, fast, masks = measure(report, cell, packages)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        failures.append(errors)
        counts.append(fast)
        partitions.append(masks)
        report["cells"].append(cell)
        print(label, p, {m: int(e.sum()) for m, e in errors.items()}, fast, flush=True)
    _correct([c["effects"][m] for c in report["cells"] for m in BASELINES])

    # Pooled comparisons use the fixed five-case mix and a separate two-test family.
    errors = {m: np.concatenate([e[m] for e in failures]) for m in configs}
    masks = {stage: np.concatenate([p[stage] for p in partitions]) for stage in ("fast", "post")}
    pooled = dict(
        shots=len(errors["posterior"]),
        decoders={m: dict(failures=int(e.sum()), ler=float(e.mean())) for m, e in errors.items()},
        fast={m: _rates({k: sum(c[m][k] for c in counts) for k in counts[0][m]}) for m in TIMED},
        effects=_effects(errors),
        stage_effects=_stage_effects(errors, masks),
    )
    _correct(list(pooled["effects"].values()))
    report["pooled"] = pooled
    archive_io.save_report(output, report, arrays)
    print(pooled, flush=True)
    from getqldpc.posterior_plot import plot_report
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v050", type=Path, required=True, help="Trusted v0.5.0 wheel")
    parser.add_argument("--v060", type=Path, required=True, help="Trusted v0.6.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_posterior"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "0.7.0":
        parser.error("Run the comparison in a v0.7.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        packages, digests = {}, {}
        for name, wheel, version in (("accuracy", args.v050, "0.5.0"), ("guarded", args.v060, "0.6.0")):
            packages[name] = load_baseline(wheel, Path(temp) / name, version)
            digests[name] = sha256(wheel.read_bytes()).hexdigest()
        compare(packages, digests, args.output_dir, args.workers, args.shots_per_seed)
