"""Paired SI1000 sweeps against the trusted v0.8.0 wheel."""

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
from getqldpc.scaling import analyze
from getqldpc.transfer_plot import plot_report
from study_tools import load_baseline
from compare_calibrated import measure, _pool

METHODS = ("calibrated", "transfer")
RATES = (.002, .0028, .0034, .004, .005, .0065, .008, .01)
CASES = [(code, p) for code in ("bb_36", "bb_90", "bb_144") for p in RATES] + [("bb_72", .003)]


def compare(baseline, digest, output, workers, size):
    report = dict(
        study="transfer", getqldpc=current.__version__, wheels_sha256={"calibrated": digest},
        versions={"calibrated": baseline.__version__}, python=platform.python_version(),
        os=platform.platform(), numpy=np.__version__, numba=numba.__version__,
        scipy=scipy.__version__, stim=stim.__version__, workers=workers, shots_per_seed=size,
        code="mixed", basis="Z", noise="si1000", rounds=3, decoder_seed=905000,
        methods=list(METHODS), fit_max_p=.004, cells=[],
        configs=dict(calibrated=asdict(baseline.make_calibrated_relay_lsd_config()),
                     transfer=asdict(current.make_transfer_relay_lsd_config())),
    )
    arrays, rows, by_code = {}, [], {}
    for i, (code, p) in enumerate(CASES):
        cell = dict(index=i, code=code, schedule="Archived", label=code.upper().replace("_", "-"),
                    noise="si1000", p=p, params=dict(tx=ARCHIVED[0], tz=ARCHIVED[1]),
                    sampler_seeds=[906000 + 10*i + j for j in range(8)],
                    decoder_seeds=[report["decoder_seed"] + j for j in range(2)])
        data, outcomes = measure(report, cell, baseline)
        for key in ("probe_raw_risk", "probe_label", "alternative", "error_probability"):
            np.testing.assert_array_equal(data["calibrated_" + key], data["transfer_" + key])
        cell["budget_slots"] = int(data["transfer_budget_slots"].sum())
        rows.append(outcomes)
        by_code.setdefault(code, []).append(outcomes)
        report["cells"].append(cell)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        print(cell["label"], p, *(f"{m} {d['failures']} failures, {d['us_per_shot']:.2f} us/shot"
                                  for m, d in cell["decoders"].items()), flush=True)
    _correct([c["effects"]["calibrated"] for c in report["cells"]])
    report["pooled"] = _pool(rows, METHODS)
    report["by_code"] = {code: _pool(parts, METHODS) for code, parts in by_code.items()}
    report["scaling"] = analyze(report)
    archive_io.save_report(output, report, arrays)
    print(report["pooled"], flush=True)
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v080", type=Path, required=True, help="Trusted v0.8.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots-per-seed", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_transfer"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "0.9.0":
        parser.error("Run the comparison in a v0.9.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        package = load_baseline(args.v080, Path(temp), "0.8.0")
        compare(package, sha256(args.v080.read_bytes()).hexdigest(),
                args.output_dir, args.workers, args.shots_per_seed)
