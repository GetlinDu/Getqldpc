"""Paired SI1000 sweeps against the trusted v0.9.0 wheel."""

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
from getqldpc.memory_plot import plot_report
from calibrate_memory import DISTANCES
from study_tools import load_baseline
from compare_calibrated import measure, _pool

METHODS = ("transfer", "memory")
CASES = [(arm, code, p) for arm, rates in (("fixed", (.002, .003, .004)), ("scaled", (.002, .003)))
         for code in DISTANCES for p in rates]


def compare(baseline, digest, output, workers, size, replicate_low=False):
    if replicate_low:
        output = output / "low"
    relay_seed = 1050000 if replicate_low else 1030000
    cases = [("fixed", code, .002) for code in DISTANCES] if replicate_low else CASES
    report = dict(
        study="memory", getqldpc=current.__version__, wheels_sha256={"transfer": digest},
        versions={"transfer": baseline.__version__}, python=platform.python_version(),
        os=platform.platform(), numpy=np.__version__, numba=numba.__version__,
        scipy=scipy.__version__, stim=stim.__version__, workers=workers, shots_per_seed=size,
        code="mixed", basis="Z", noise="si1000", rounds=3, decoder_seed=relay_seed,
        methods=list(METHODS), cells=[], arms={},
        configs=dict(transfer=asdict(baseline.make_transfer_relay_lsd_config()),
                     memory=asdict(current.make_memory_relay_lsd_config(distance=6))),
    )
    arrays, rows = {}, []
    for i, (arm, code, p) in enumerate(cases):
        distance = DISTANCES[code]
        rounds = 3 if arm == "fixed" else distance
        batches = 16 if arm == "fixed" else 8
        sampler = 1040000 + 100*i
        if replicate_low:
            batches = 128
            sampler = 1060000 + 1000*i
        label = f"{code.upper().replace('_', '-')} / {rounds} rounds"
        config = current.make_memory_relay_lsd_config(distance=distance)
        cell = dict(index=i, arm=arm, code=code, distance=distance, rounds=rounds, label=label,
                    schedule="Archived", noise="si1000", p=p, configs=dict(report["configs"], memory=asdict(config)),
                    params=dict(tx=ARCHIVED[0], tz=ARCHIVED[1]),
                    sampler_seeds=[sampler + j for j in range(batches)],
                    decoder_seeds=[relay_seed + j for j in range(8 if replicate_low else 2)])
        data, outcomes = measure(dict(report, configs=cell["configs"]), cell, baseline)
        for key in ("probe_raw_risk", "probe_label", "alternative", "error_probability"):
            np.testing.assert_array_equal(data["transfer_" + key], data["memory_" + key])
        cell["memory_retries"] = int(data["memory_memory_retries"].sum())
        cell["budget_slots"] = {m: int(data[m + "_budget_slots"].sum()) for m in METHODS}
        rows.append(outcomes)
        report["cells"].append(cell)
        arrays.update({f"{i}_{k}": v for k, v in data.items()})
        print(label, p, *(f"{m} {d['failures']} failures, {d['us_per_shot']:.2f} us/shot"
                          for m, d in cell["decoders"].items()), flush=True)
    _correct([c["effects"]["transfer"] for c in report["cells"]])
    report["pooled"] = _pool(rows, METHODS)
    for arm in ("fixed", "scaled"):
        cases = [c for c in report["cells"] if c["arm"] == arm]
        if not cases:
            continue
        report["arms"][arm] = dict(
            pooled=_pool([rows[c["index"]] for c in cases], METHODS),
            by_code={code: _pool([rows[c["index"]] for c in cases if c["code"] == code], METHODS)
                     for code in DISTANCES},
        )
    archive_io.save_report(output, report, arrays)
    print(report["pooled"], flush=True)
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v090", type=Path, required=True, help="Trusted v0.9.0 wheel")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replicate-low", action="store_true",
                        help="Repeat three rounds at p=0.002 with fresh seeds in OUTPUT_DIR/low")
    parser.add_argument("--shots-per-seed", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/my_memory"))
    args = parser.parse_args()
    if min(args.shots_per_seed, args.workers) < 1:
        parser.error("Workers and shots per seed must be positive")
    if current.__version__ != "1.0.0":
        parser.error("Run the comparison in a v1.0.0 environment")
    with tempfile.TemporaryDirectory() as temp:
        package = load_baseline(args.v090, Path(temp), "0.9.0")
        compare(package, sha256(args.v090.read_bytes()).hexdigest(),
                args.output_dir, args.workers, args.shots_per_seed, args.replicate_low)
