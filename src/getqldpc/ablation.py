"""Fixed-budget BB circuit × decoder ablation with paired shots and offline replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from .ablation_stats import heterogeneity, holm_adjust, paired_effect
# Keep private aliases for previous releases' benchmark scripts.
from .archive import load_report as _load_report, open_archive as _open_archive, save_report as _save_report
from .benchmark import wilson_ci95
from .codes import AVAILABLE_PRESETS
from .decoder import (
    CoDesignedQLDPCDecoder,
    DecoderConfig,
    make_baseline_bplsd_config,
    make_baseline_bposd_config,
    make_codesigned_relay_lsd_config,
)
from .dem_analysis import DEMHypergraph
from .encoding import (
    NoiseModelConfig,
    build_bb_algebraic_schedule,
    build_naive_baseline_schedule,
    compile_projective_encoding_circuit,
    get_universal_bb_depth7_schedules,
)
from .outputs import is_published, prepare_output

# Freeze the BB-36 schedule from results/decoder_v020.json and the pilot control.
# The same monomial orders can also be evaluated on the other BB presets.
ARCHIVED = ((5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
PILOT = ((6, 1, 5, 3, 4, 2), (3, 2, 4, 1, 6, 0))
STAGES = ("bp", "relay", "post")
CONTROLS = ("off", "mean", "shuffle")


def _schedules(code, extra: int, seed: int) -> dict:
    pool = get_universal_bb_depth7_schedules()
    names = {"archived": ARCHIVED, "pilot": PILOT}
    eligible = [i for i, pair in enumerate(pool) if pair not in (ARCHIVED, PILOT)]
    if not 0 <= extra <= len(eligible):
        raise ValueError(f"extra_d7 must be between 0 and {len(eligible)}")
    for i in np.random.default_rng(seed).choice(eligible, extra, replace=False):
        names[f"D7-{i}"] = pool[i]
    schedules = {"baseline": build_naive_baseline_schedule(code)}
    for name, pair in names.items():
        schedules[name] = build_bb_algebraic_schedule(code, *pair)
    for name, sched in schedules.items():
        valid, reason = sched.verify(code)
        if not valid:
            raise ValueError(f"Invalid {name} schedule: {reason}")
    return schedules


def _configs(beta: float) -> dict[str, DecoderConfig]:
    relay = make_codesigned_relay_lsd_config(nms_alpha=0.85, bp_damping=0.20, cycle4_damping=beta)
    return {
        "bp_osd": make_baseline_bposd_config(),
        "bp_lsd": make_baseline_bplsd_config(),
        "off": replace(relay, cycle4_damping=0.0),
        "c4": relay,
        "mean": relay,
        "shuffle": relay,
    }


def _decoder(report, graph, method):
    cfg = DecoderConfig(**report["configs"][method])
    dec = CoDesignedQLDPCDecoder(graph, cfg, seed=report["decoder_seed"])
    if method == "mean":
        dec.var_alphas.fill(dec.var_alphas.mean())
    elif method == "shuffle":
        # Preserve the gain distribution within each (degree, prior LLR quartile) group.
        cuts = np.quantile(graph.prior_llrs, [0.25, 0.5, 0.75])
        groups = 4 * np.diff(graph.var_ptr) + np.searchsorted(cuts, graph.prior_llrs)
        rng = np.random.default_rng(report["permutation_seed"])
        for group in np.unique(groups):
            idx = np.flatnonzero(groups == group)
            dec.var_alphas[idx] = dec.var_alphas[rng.permutation(idx)]
    return dec


def _circuit(report, cell):
    code = AVAILABLE_PRESETS[cell.get("code", report["code"])]()
    schedule = build_bb_algebraic_schedule(code, **cell["params"])
    circuit = compile_projective_encoding_circuit(
        code, schedule, rounds=cell.get("rounds", report["rounds"]), basis=report["basis"],
        noise=NoiseModelConfig(p=cell["p"], model=cell.get("noise", report["noise"])),
    )
    graph = DEMHypergraph.from_stim_dem(
        circuit.detector_error_model(approximate_disjoint_errors=True)
    )
    return circuit, graph


def _decode(dec, syndromes, workers):
    pred, t = dec.decode_batch(syndromes, workers=workers, trace=True)
    return _trace_arrays(pred, t)


def _trace_arrays(pred, t):
    trace = {
        "pred": np.packbits(pred, axis=1),
        "stage": np.asarray(t.shot_stages, dtype=np.uint8),
        "iterations": np.asarray(t.shot_iterations, dtype=np.int32),
        "max_cluster": np.asarray(t.shot_max_cluster_sizes, dtype=np.int32),
    }
    if getattr(t, "shot_bp_risk", None):
        trace["risk"] = np.asarray(t.shot_bp_risk, dtype=np.bool_)
    if getattr(t, "shot_damped_sweeps", None):
        trace["damped"] = np.asarray(t.shot_damped_sweeps, dtype=np.int32)
    if getattr(t, "shot_review_ambiguous", None):
        trace["ambiguous"] = np.asarray(t.shot_review_ambiguous, dtype=np.bool_)
        trace["changed"] = np.asarray(t.shot_review_changed, dtype=np.bool_)
    if getattr(t, "shot_fast_review_ratio", None):
        trace["fast_ratio"] = np.asarray(t.shot_fast_review_ratio, dtype=float)
    if getattr(t, "shot_fast_alternative", None):
        trace["alternative"] = np.asarray(t.shot_fast_alternative, dtype=float)
        trace["error_probability"] = np.asarray(t.shot_fast_error_probability, dtype=float)
    if getattr(t, "shot_budget_slots", None):
        trace["budget_slots"] = np.asarray(t.shot_budget_slots, dtype=np.int64)
    if getattr(t, "shot_memory_retries", None):
        trace["memory_retries"] = np.asarray(t.shot_memory_retries, dtype=np.uint8)
    if getattr(t, "shot_refinement_sweeps", None):
        trace["refinement_sweeps"] = np.asarray(t.shot_refinement_sweeps, dtype=np.uint8)
    if getattr(t, "shot_expanded", None):
        trace["expanded"] = np.asarray(t.shot_expanded, dtype=np.bool_)
        trace["probe_label"] = np.asarray(t.shot_probe_label, dtype=np.uint64)
        trace["probe_raw_risk"] = np.asarray(t.shot_probe_raw_risk, dtype=float)
        trace["probe_risk"] = np.asarray(t.shot_probe_risk, dtype=float)
    return trace


def _counts(stages):
    return dict(zip(STAGES, np.bincount(stages, minlength=3).tolist(), strict=True))


def _summarize(trace, failed, batch_size):
    n, errors = len(failed), int(failed.sum())
    low, high = wilson_ci95(errors, n)
    return {
        "failures": errors, "ler": errors / n, "ci95_low": low, "ci95_high": high,
        "failures_per_seed": failed.reshape(-1, batch_size).sum(axis=1).tolist(),
        "mean_iterations": float(trace["iterations"].mean()),
        "shot_max_cluster_p99": float(np.percentile(trace["max_cluster"], 99)),
        "exits": _counts(trace["stage"]),
        "failed_exits": _counts(trace["stage"][failed]),
    }


def _measure(report, cell, workers):
    circuit, graph = _circuit(report, cell)
    cell.update(detectors=graph.num_detectors, observables=graph.num_observables,
                faults=graph.num_faults, cycles=int(graph.total_4cycles),
                weighted_cycles=float(graph.weighted_4cycle_score))
    # Pre-sample once. Every method receives the same rows in the same order.
    batches = [
        circuit.compile_detector_sampler(seed=s).sample(
            shots=report["shots_per_seed"], separate_observables=True
        )
        for s in cell["sampler_seeds"]
    ]
    syndromes, obs = (np.concatenate(rows) for rows in zip(*batches))
    data = {"dets": np.packbits(syndromes, axis=1), "obs": np.packbits(obs, axis=1)}
    cell["shots"] = len(obs)
    cell["decoders"] = {}
    failed = {}
    for method in report["methods"]:
        dec = _decoder(report, graph, method)
        try:
            trace = _decode(dec, syndromes, workers)
        finally:
            dec.close()
        mask = np.any(trace["pred"] != data["obs"], axis=1)
        failed[method] = mask
        summary = _summarize(trace, mask, report["shots_per_seed"])
        summary["mean_gain"] = float(dec.var_alphas.mean())
        cell["decoders"][method] = summary
        for key, values in trace.items():
            data[f"{method}_{key}"] = values
    cell["effects"] = {m: paired_effect(failed["c4"], failed[m]) for m in CONTROLS}
    return data


def _correct(rows):
    adjusted = holm_adjust([r["p_value"] for r in rows])
    for row, p in zip(rows, adjusted, strict=True):
        row["p_holm"] = p


def _analyze(report):
    # Primary family: c4 vs off over all schedules and rates. Secondary family:
    # both gain controls. Depth-7 heterogeneity tests form a separate family.
    cells = report["cells"]
    _correct([c["effects"]["off"] for c in cells])
    _correct([c["effects"][m] for c in cells for m in ("mean", "shuffle")])
    report["depth7_heterogeneity"] = []
    for p in report["p_values"]:
        effects = [c["effects"]["off"] for c in cells if c["p"] == p and c["depth"] == 7]
        result = heterogeneity(effects)
        report["depth7_heterogeneity"].append({"p": p, "test": result})
    _correct([r["test"] for r in report["depth7_heterogeneity"] if r["test"] is not None])


def run_ablation(
    output_dir: Path, *, code: str = "bb_36", p_values=(0.002, 0.003), basis: str = "Z",
    rounds: int = 3, noise: str = "si1000", beta: float = 0.12, extra_d7: int = 5,
    seed: int = 303020, seeds: int = 4, shots_per_seed: int = 2048, workers: int = 1,
    overwrite: bool = False,
) -> dict:
    """Evaluate a fixed matrix of schedules and decoder settings, without tuning."""
    if min(rounds, seeds, shots_per_seed, workers) < 1 or seed < 0:
        raise ValueError("rounds, seeds, shots per seed and workers must be positive, seed nonnegative")
    if not p_values or len(set(p_values)) != len(p_values) or not all(0 < p < 1 for p in p_values):
        raise ValueError("p_values must be distinct probabilities in (0, 1)")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if code not in AVAILABLE_PRESETS or not code.startswith("bb_"):
        raise ValueError("Expected a BB code preset")
    if basis not in ("X", "Z") or noise not in ("uniform", "si1000"):
        raise ValueError("Expected X/Z basis and uniform/si1000 circuit noise")
    output_dir = prepare_output(output_dir, ("report.json", "shots.npz"), overwrite=overwrite)
    schedules = _schedules(AVAILABLE_PRESETS[code](), extra_d7, seed)
    configs = _configs(beta)
    report = {
        "study": "ablation",
        "code": code, "basis": basis, "rounds": rounds, "noise": noise,
        "beta": beta, "p_values": list(p_values), "workers": workers, "seed": seed,
        "decoder_seed": seed + 1, "permutation_seed": seed + 2, "shots_per_seed": shots_per_seed,
        "methods": list(configs), "configs": {k: asdict(v) for k, v in configs.items()},
        "cells": [],
    }
    arrays = {}
    for p in p_values:
        for name, sched in schedules.items():
            index = len(report["cells"])
            stream = np.random.SeedSequence([seed, index, 3])
            cell = {
                "index": index, "p": p, "schedule": name, "depth": sched.depth,
                "params": sched.params, "sampler_seeds": stream.generate_state(seeds).tolist(),
            }
            print(f"[{index+1}/{len(p_values)*len(schedules)}] {name}  p={p:g}", flush=True)
            for key, value in _measure(report, cell, workers).items():
                arrays[f"{index}_{key}"] = value
            report["cells"].append(cell)
    _analyze(report)
    _save_report(output_dir, report, arrays, overwrite=overwrite)
    return report


_DECODER_STUDIES = {"adaptive", "accuracy", "guarded", "posterior", "calibrated", "transfer", "memory"}
_SPECIAL_REPLAY = {
    "windows": "compare_windows.py",
    "continuous": "compare_continuous.py",
    "continuous_memory": "continuous_memory.py",
    "finite_size": "compare_scaling.py",
}
_STUDIES = _DECODER_STUDIES | set(_SPECIAL_REPLAY) | {"ablation", "refined"}


def _study(report: dict) -> str:
    """Recognize the original untagged v0.3 reports without guessing for other data."""
    if "study" not in report and report.get("methods") == ["bp_osd", "bp_lsd", "off", "c4", "mean", "shuffle"]:
        return "ablation"
    study = report.get("study")
    if not isinstance(study, str) or study not in _STUDIES:
        raise ValueError(f"Unsupported study {study!r}. Check the study field and use its matching release.")
    return study


def _recorded_inputs(report, cell, data):
    _, graph = _circuit(report, cell)
    prefix = f"{cell['index']}_"
    dets, truth = data[prefix + "dets"], data[prefix + "obs"]
    n = report["shots_per_seed"] * len(cell["sampler_seeds"])
    if (cell["shots"] != n or cell["detectors"] != graph.num_detectors
            or cell["observables"] != graph.num_observables or cell["faults"] != graph.num_faults
            or dets.shape != (n, (graph.num_detectors + 7) // 8)
            or truth.shape != (n, (graph.num_observables + 7) // 8)):
        raise ValueError(f"Recorded dimensions disagree for cell {cell['index']}")
    return graph, np.unpackbits(dets, axis=1, count=graph.num_detectors), truth


def _replay_trace(report, cell, graph, name, syndromes, ids, workers):
    """Replay ordered sample IDs with the Relay weights used for each block."""
    seeds = cell.get("decoder_seeds", [report["decoder_seed"]])
    if not seeds or cell["shots"] % len(seeds):
        raise ValueError("Invalid Relay seed blocks")
    size = cell["shots"] // len(seeds)
    parts = []
    for block, seed in enumerate(seeds):
        lo, hi = np.searchsorted(ids, [block * size, (block + 1) * size])
        if hi == lo:
            continue
        configs = cell.get("configs", report["configs"])
        dec = _decoder(dict(report, decoder_seed=seed, configs=configs), graph, name)
        try:
            parts.append(_decode(dec, syndromes[ids[lo:hi]], workers))
        finally:
            dec.close()
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def replay(
    output_dir: Path, *, workers: int = 1, cell_index: int | None = None,
    method: str | None = None, shot: int | None = None, all_shots: bool = False,
) -> dict:
    """Replay every recorded decoder failure, or inspect one shot across methods.

    Indices are zero-based within the report and within a cell. No Stim sampling
    takes place. Both predictions and the decoder's exit diagnostics must match.
    """
    directory = Path(output_dir)
    report = _load_report(directory)
    study = _study(report)
    if study in _SPECIAL_REPLAY:
        # Use the leaf directory directly. --confirm and --followup append a subdirectory.
        raise ValueError(f"For {study} replay, run from the source checkout: "
                         f'python benchmarks/{_SPECIAL_REPLAY[study]} --replay --input-dir "{directory}"')
    cells, methods = report["cells"], report["methods"]
    if workers < 1:
        raise ValueError("workers must be positive")
    if method is not None and method not in methods:
        raise ValueError("Unknown decoder method")
    if cell_index is not None:
        if not 0 <= cell_index < len(cells):
            raise ValueError("Cell index out of range")
        cells = [cells[cell_index]]
    if shot is not None and (cell_index is None or not 0 <= shot < cells[0]["shots"]):
        raise ValueError("A single shot needs a valid --cell and an in-range --shot")

    result = {"checked": 0, "failures": 0, "failed_exits": dict.fromkeys(STAGES, 0)}
    with _open_archive(directory, report) as data:
        for cell in cells:
            prefix = f"{cell['index']}_"
            graph, syndromes, truth = _recorded_inputs(report, cell, data)
            if shot is not None:
                result.update(
                    cell=cell_index, p=cell["p"], schedule=cell["schedule"], shot=shot,
                    active_detectors=np.flatnonzero(syndromes[shot]).tolist(),
                    truth=np.unpackbits(truth[shot], count=graph.num_observables).tolist(),
                    decoders={},
                )
            for name in ([method] if method else methods):
                config = cell.get("configs", report["configs"])[name]
                keys = ["pred", "stage", "iterations", "max_cluster"]
                if config.get("bp_risk_threshold"):
                    keys.append("risk")
                if config.get("cycle4_window"):
                    keys.append("damped")
                if config.get("review_candidates"):
                    keys.extend(("ambiguous", "changed"))
                if config.get("fast_review_ratio", 1.) > 1.:
                    keys.append("fast_ratio")
                if config.get("fast_posterior_threshold"):
                    keys.extend(("alternative", "error_probability"))
                if config.get("calibrate_posterior"):
                    keys.extend(("expanded", "probe_label", "probe_raw_risk", "probe_risk"))
                if config.get("transfer_strategy", "off") != "off":
                    keys.append("budget_slots")
                if config.get("memory_distance"):
                    keys.append("memory_retries")
                if config.get("refine_recovery"):
                    keys.append("refinement_sweeps")
                stored = {key: data[prefix + name + "_" + key] for key in keys}
                for key, values in stored.items():
                    shape = truth.shape if key == "pred" else (cell["shots"],)
                    if values.shape != shape:
                        raise ValueError(f"Invalid {name} {key} shape for cell {cell['index']}")
                errors = np.any(stored["pred"] != truth, axis=1)
                summary = cell["decoders"][name]
                if (int(errors.sum()) != summary["failures"]
                        or _counts(stored["stage"][errors]) != summary["failed_exits"]):
                    raise ValueError(f"Failure totals disagree for cell {cell['index']} {name}")
                ids = np.arange(len(errors)) if all_shots else np.flatnonzero(errors)
                if shot is not None:
                    ids = np.array([shot])
                if not len(ids):
                    continue
                actual = _replay_trace(report, cell, graph, name, syndromes, ids, workers)
                if actual.keys() != stored.keys():
                    raise ValueError(f"Replay trace fields disagree at cell {cell['index']}, {name}")
                for key, values in actual.items():
                    if values.shape != stored[key][ids].shape:
                        raise ValueError(f"Replay trace shape mismatch at cell {cell['index']}, {name}, {key}")
                    expected = stored[key][ids]
                    diff = (~np.isclose(values, expected, rtol=1e-12, atol=0)
                            if key in ("fast_ratio", "alternative", "error_probability",
                                       "probe_raw_risk", "probe_risk") else values != expected)
                    if np.any(diff):
                        bad = ids[np.nonzero(diff)[0][0]]
                        raise ValueError(
                            f"Replay mismatch at cell {cell['index']}, {name}, shot {bad}, {key}"
                        )
                result["checked"] += len(ids)
                result["failures"] += int(errors[ids].sum())
                if "first_failure" not in result and errors[ids].any():
                    result["first_failure"] = {
                        "cell": cell["index"], "method": name, "shot": int(ids[errors[ids]][0]),
                    }
                counts = _counts(actual["stage"][errors[ids]])
                for stage in STAGES:
                    result["failed_exits"][stage] += counts[stage]
                if shot is not None:
                    result["decoders"][name] = {
                        "prediction": np.unpackbits(
                            actual["pred"][0], count=graph.num_observables
                        ).tolist(),
                        "failure": bool(errors[shot]),
                        "exit": STAGES[actual["stage"][0]],
                        "iterations": int(actual["iterations"][0]),
                        "max_cluster": int(actual["max_cluster"][0]),
                    }
                    if "risk" in actual:
                        result["decoders"][name]["bp_risk"] = bool(actual["risk"][0])
                    if "damped" in actual:
                        result["decoders"][name]["damped_sweeps"] = int(actual["damped"][0])
                    if "ambiguous" in actual:
                        result["decoders"][name]["review_ambiguous"] = bool(actual["ambiguous"][0])
                        result["decoders"][name]["review_changed"] = bool(actual["changed"][0])
                    if "fast_ratio" in actual:
                        ratio = float(actual["fast_ratio"][0])
                        result["decoders"][name]["fast_review_ratio"] = ratio
                        result["decoders"][name]["review_withheld"] = ratio > 0 and not bool(actual["changed"][0])
                    if "budget_slots" in actual:
                        result["decoders"][name]["budget_slots"] = int(actual["budget_slots"][0])
                    if "memory_retries" in actual:
                        result["decoders"][name]["memory_retries"] = int(actual["memory_retries"][0])
                    if "refinement_sweeps" in actual:
                        result["decoders"][name]["refinement_sweeps"] = int(actual["refinement_sweeps"][0])
                    if "expanded" in actual:
                        for key in ("expanded", "probe_label", "probe_raw_risk", "probe_risk"):
                            result["decoders"][name][key] = actual[key][0].item()
                    if "alternative" in actual:
                        prob = float(actual["alternative"][0])
                        result["decoders"][name]["fast_alternative"] = prob
                        result["decoders"][name]["fast_error_probability"] = float(actual["error_probability"][0])
                        result["decoders"][name]["review_withheld"] = prob > .5 and not bool(actual["changed"][0])
    return result


def _plot_actions(report: dict, source: Path) -> dict:
    """Collect all figures and validate companion reports before writing any image."""
    study = _study(report)
    if study == "finite_size":
        from .continuous_plot import plot_followup, plot_scaling
        plot = plot_followup if report.get("followup") else plot_scaling
        return {"scaling.png": partial(plot, report)}
    if study == "continuous" and all(c.get("us_per_shot") for c in report["cells"]):
        from .continuous_plot import plot_continuous
        return {"comparison.png": partial(plot_continuous, report)}
    if study in ("windows", "continuous", "continuous_memory"):
        from .study_plot import plot_record_failures
        return {"comparison.png": partial(plot_record_failures, report)}
    if study == "refined":
        from .refined_plot import plot_crossings, plot_performance, plot_report
        if "fit_sensitivity" in report:
            return {"scaling.png": partial(plot_report, report),
                    "comparison.png": partial(plot_performance, report)}
        return {"comparison.png": partial(plot_crossings, report)}
    if study == "ablation":
        from .ablation_plot import plot_ablation
        return {"comparison.png": partial(plot_ablation, report)}

    # Only names in the decoder study allowlist can reach this branch.
    module = import_module(f".{study}_plot", __package__)
    actions = {"comparison.png": partial(module.plot_report, report)}
    if study in ("memory", "transfer"):
        paths = [source / "diagnostics.json"]
        if study == "transfer":
            paths.append(source / "budget.json")
        if all(p.exists() for p in paths):
            extra = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
            if any(d["shots_sha256"] != report["shots_sha256"] for d in extra):
                raise ValueError("Diagnostics belong to a different set of shots")
            if study == "memory":
                from .memory_risk_plot import plot_risk
                actions["risk.png"] = partial(plot_risk, *extra)
            else:
                actions["diagnostics.png"] = partial(module.plot_diagnostics, *extra)
    return actions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="getqldpc-ablation", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a fixed-budget experiment and plot the results")
    check = commands.add_parser("replay", help="Re-decode failures from a recorded experiment")
    plot = commands.add_parser("plot", help="Render figures from an archived report.json")
    check.add_argument("--input-dir", "--output-dir", dest="output_dir", type=Path, required=True,
                       help="Read report.json and shots.npz from this experiment directory")
    plot.add_argument("--input-dir", type=Path,
                      help="Read-only source. Legacy --output-dir alone reads that directory and "
                           "plots there unless it contains published results.")
    for command in (run, plot):
        command.add_argument("--output-dir", type=Path, help="Output directory (default: a new runs/ directory)")
        command.add_argument("--overwrite", action="store_true", help="Replace existing unpublished outputs")
    for command in (run, check):
        command.add_argument("--workers", type=int, default=1)
    run.add_argument("--code", choices=[k for k in AVAILABLE_PRESETS if k.startswith("bb_")],
                     default="bb_36")
    run.add_argument("--basis", choices=("X", "Z"), default="Z")
    run.add_argument("--noise", choices=("uniform", "si1000"), default="si1000")
    run.add_argument("--rounds", type=int, default=3)
    run.add_argument("--p-values", type=float, nargs="+", default=[0.002, 0.003])
    run.add_argument("--beta", type=float, default=0.12, help="Four-cycle damping strength")
    run.add_argument("--extra-d7", type=int, default=5, help="Additional random depth-7 schedules")
    run.add_argument("--seed", type=int, default=303020, help="Master seed")
    run.add_argument("--seeds", type=int, default=4, help="Independent sampler seeds per cell")
    run.add_argument("--shots-per-seed", type=int, default=2048)
    check.add_argument("--cell", type=int, dest="cell_index", help="Zero-based cell index")
    check.add_argument("--method", help="One decoder key from report.json")
    group = check.add_mutually_exclusive_group()
    group.add_argument("--shot", type=int, help="Inspect one zero-based shot within --cell")
    group.add_argument("--all-shots", action="store_true", help="Include successes too")
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    try:
        if action == "replay":
            print(json.dumps(replay(**args), indent=2))
            return 0
        dest, overwrite = args.pop("output_dir"), args.pop("overwrite")
        if action == "run":
            directory = prepare_output(dest, ("report.json", "shots.npz", "comparison.png"), overwrite=overwrite)
            report = run_ablation(directory, overwrite=overwrite, **args)
            actions = _plot_actions(report, directory)
        else:
            source = args["input_dir"]
            if source is None:
                if dest is None:
                    parser.error("plot requires --input-dir")
                source = dest
                if is_published(source):
                    dest = None
            elif dest and source.resolve() == dest.resolve():
                parser.error("Choose an --output-dir distinct from the read-only --input-dir")
            actions = _plot_actions(_load_report(source), source)
            directory = prepare_output(dest, actions, overwrite=overwrite)
        for name, draw in actions.items():
            draw(directory / name)
        print(f"Results in {directory.resolve()}")
    except KeyError as exc:
        parser.error(f"Missing study field or array {exc}. Check the report and its companion files.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
