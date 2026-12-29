"""Select a BP schedule for bounded OSD and same-syndrome review on separate shots."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from getqldpc import CoDesignedQLDPCDecoder, make_accuracy_relay_lsd_config
from getqldpc.ablation import ARCHIVED, PILOT, _circuit


def calibrate(workers):
    report = dict(basis="Z", rounds=3, noise="si1000", decoder_seed=502000, cells=[], trials=[])
    cases = []
    for i, (code, params, n) in enumerate([
        ("bb_36", ARCHIVED, 2048), ("bb_36", PILOT, 2048), ("bb_72", ARCHIVED, 1024),
    ]):
        cell = dict(code=code, params=dict(tx=params[0], tz=params[1]), p=.003, seed=502100+i, shots=n)
        report["cells"].append(cell)
        circuit, graph = _circuit(dict(report, code=code), cell)
        syn, truth = circuit.compile_detector_sampler(seed=cell["seed"]).sample(
            shots=n, separate_observables=True
        )
        cases.append((graph, syn, truth))

    for window, beta, rebound, legs in [
        (3, .06, False, 4), (2, 0., True, 2), (2, .03, True, 2),
        (2, .06, True, 2), (2, .03, True, 1), (2, .06, True, 1), (3, .03, True, 2),
    ]:
        cfg = replace(make_accuracy_relay_lsd_config(), cycle4_window=window, cycle4_damping=beta,
                      cycle4_rebound_only=rebound, relay_legs=legs)
        trial = dict(config=asdict(cfg), failures=[], iterations=0, damped_sweeps=0, post=0)
        for graph, syn, truth in cases:
            dec = CoDesignedQLDPCDecoder(graph, cfg, seed=report["decoder_seed"])
            try:
                pred, t = dec.decode_batch(syn, workers=workers)
            finally:
                dec.close()
            trial["failures"].append(int(np.any(pred != truth, axis=1).sum()))
            trial["iterations"] += t.total_bp_iterations
            trial["post"] += t.post_invocations
            trial["damped_sweeps"] += t.damped_sweeps
        print(window, beta, rebound, legs, trial["failures"], sum(trial["failures"]),
              trial["iterations"], trial["post"], flush=True)
        report["trials"].append(trial)
    report["selected"] = min(report["trials"], key=lambda t: (sum(t["failures"]), t["iterations"]))["config"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_accuracy"))
    args = parser.parse_args()
    result = calibrate(args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
