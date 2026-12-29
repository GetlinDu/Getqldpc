"""Paired SI1000 sweeps against the trusted v1.0.0 wheel."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import tempfile

import numba
import numpy as np
import scipy
import stim

from getqldpc import archive as archive_io
import getqldpc as current
from getqldpc.ablation import ARCHIVED, _correct
from getqldpc.refined_plot import plot_study
from getqldpc.scaling import analyze, crossing_resamples
from calibrate_memory import DISTANCES
from study_tools import load_baseline
from compare_calibrated import measure, _pool

METHODS = ("memory", "refined")
RATES = (.002, .003, .0035, .004, .005, .0065, .008, .010)
CASES = [(code, p) for code in ("bb_36", "bb_90", "bb_144") for p in RATES] + [("bb_72", .003)]


def configs(baseline, distance):
    return dict(memory=asdict(baseline.make_memory_relay_lsd_config(distance=distance)),
                refined=asdict(current.make_refined_relay_lsd_config(distance=distance)))


def compare(baseline, digest, output, workers, size, check_crossings=False):
    cases = CASES
    if check_crossings:
        # Independent, uniformly spaced grid around the primary reversal.
        output = output / "crossings"
        cases = [(code, p) for code in ("bb_36", "bb_90", "bb_144")
                 for p in (.005, .0055, .006, .0065, .007)]
    report = dict(
        study="refined", getqldpc=current.__version__, wheels_sha256={"memory": digest},
        versions={"memory": baseline.__version__}, python=platform.python_version(),
        os=platform.platform(), numpy=np.__version__, numba=numba.__version__,
        scipy=scipy.__version__, stim=stim.__version__, workers=workers, shots_per_seed=size,
        code="mixed", basis="Z", noise="si1000", rounds=3, decoder_seed=1150000 if check_crossings else 1110000,
        methods=list(METHODS), cells=[], fit_max_p=.004, configs=configs(baseline, 6),
    )
    arrays, rows, by_code, low = {}, [], {}, []
    for i, (code, p) in enumerate(cases):
        distance = DISTANCES[code]
        # Allocate more independent draws where the error counts are sparse.
        batches = {0.002: 64, 0.003: 32, 0.0035: 16, 0.004: 16}.get(p, 8) if code == "bb_144" else 8
        if check_crossings:
            batches = 4
        sampler = 1160000 if check_crossings else 1120000
        label = code.upper().replace("_", "-")
        cell = dict(index=i, code=code, distance=distance, label=label, schedule="Archived",
                    noise="si1000", p=p, configs=configs(baseline, distance),
                    params=dict(tx=ARCHIVED[0], tz=ARCHIVED[1]),
                    sampler_seeds=[sampler + 100*i + j for j in range(batches)],
                    decoder_seeds=[report["decoder_seed"] + j for j in range(2)])
        data, outcomes = measure(dict(report, configs=cell["configs"]), cell, baseline)
        for key in ("probe_raw_risk", "probe_label", "probe_risk", "alternative", "error_probability",
                    "memory_retries", "expanded"):
            np.testing.assert_array_equal(data["memory_" + key], data["refined_" + key])
        refined = data["refined_refinement_sweeps"] > 0
        np.testing.assert_array_equal(data["memory_pred"][~refined], data["refined_pred"][~refined])
        cell["refinements"] = int(refined.sum())
        cell["reverse_sweeps"] = int(data["refined_refinement_sweeps"].sum())
        cell["budget_slots"] = {m: int(data[m + "_budget_slots"].sum()) for m in METHODS}
        rows.append(outcomes)
        by_code.setdefault(code, []).append(outcomes)
        if code == "bb_144" and p <= .003:
            low.append(outcomes)
        report["cells"].append(cell)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        print(label, p, cell["refinements"], "refined,",
              *(f"{m} {d['failures']} failures, {d['us_per_shot']:.2f} us/shot"
                for m, d in cell["decoders"].items()), flush=True)
    _correct([c["effects"]["memory"] for c in report["cells"]])
    report["pooled"] = _pool(rows, METHODS)
    report["by_code"] = {code: _pool(parts, METHODS) for code, parts in by_code.items()}
    if not check_crossings:
        report["bb144_low"] = _pool(low, METHODS)
        report["fit_sensitivity"] = analyze(dict(report, fit_max_p=.0035))
    report["scaling"] = analyze(report)
    report["crossing_bootstrap"] = crossing_resamples(report, seed=1130000)
    archive_io.save_report(output, report, arrays)
    print(report["pooled"]["effects"], flush=True)
    plot_study(report, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v100", type=Path, required=True, help="Trusted v1.0.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=512)
    parser.add_argument("--check-crossings", action="store_true",
                        help="Run the independent five-rate check in OUTPUT_DIR/crossings")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_refined"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "1.1.0":
        parser.error("Run the comparison in a v1.1.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        package = load_baseline(args.v100, Path(temp), "1.0.0")
        compare(package, sha256(args.v100.read_bytes()).hexdigest(),
                args.output_dir, args.workers, args.shots_per_seed, args.check_crossings)
