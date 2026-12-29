"""Fit initial-list error risk on independent SI1000 data, holding out BB-144."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from getqldpc import ablation, make_posterior_relay_lsd_config
from calibrate_risk import InitialListDecoder

CODES = ("bb_36", "bb_72", "bb_90")
RATES = (.0025, .004, .006, .008, .01)


def fit(x, y):
    """Minimize mean binomial deviance with a small L2 penalty on slopes."""
    def objective(w):
        logits = x @ w
        penalty = w.copy()
        penalty[0] = 0.
        return (np.logaddexp(0., (1. - 2. * y) * logits).mean() + 5e-5 * (penalty @ penalty),
                x.T @ (expit(logits) - y) / len(y) + 1e-4 * penalty)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", tol=1e-8)
    if not result.success and np.max(np.abs(result.jac)) > 1e-6:
        raise RuntimeError(result.message)
    return result.x.round(6)


def calibrate(workers, shots):
    report = dict(code="mixed", rounds=3, basis="Z", noise="si1000", shots_per_cell=shots,
                  features=["intercept", "logit_raw", "cost_z", "log_size",
                            "log_cost_density", "syndrome_weight_scaled"], cells=[])
    cfg = replace(make_posterior_relay_lsd_config(), review_candidates=False,
                  fast_posterior_threshold=0.)
    features, targets = [], []
    for code in CODES:
        for p in RATES:
            i = len(report["cells"])
            cell = dict(code=code, p=p, params=dict(tx=ablation.ARCHIVED[0], tz=ablation.ARCHIVED[1]),
                        sampler_seed=901000+i, decoder_seed=902000+i)
            circuit, graph = ablation._circuit(report, cell)
            syn, truth = circuit.compile_detector_sampler(seed=cell["sampler_seed"]).sample(
                shots=shots, separate_observables=True)
            syn = syn.astype(np.uint8)
            decoder = InitialListDecoder(graph, cfg, seed=cell["decoder_seed"])
            decoder.features = {}
            try:
                pred, trace = decoder.decode_batch(syn, workers=workers, trace=True)
            finally:
                decoder.close()
            scale = np.sqrt(np.sum(graph.priors * (1. - graph.priors) * graph.prior_llrs**2))
            m = graph.num_detectors
            expected = decoder._expected_cost
            start = len(targets)
            for j in np.flatnonzero(np.asarray(trace.shot_stages) == 2):
                item = decoder.features.get(syn[j].tobytes())
                if item is None:
                    continue
                raw, cost = item
                features.append([1., logit(np.clip(raw, 1e-6, 1. - 1e-6)),
                                 (cost - expected) / scale, np.log(m / 108),
                                 np.log(expected / m), syn[j].sum() / np.sqrt(m)])
                targets.append(float(np.any(pred[j] != truth[j])))
            cell.update(solved=len(targets) - start, wrong=int(sum(targets[start:])))
            report["cells"].append(cell)
            print(code, p, cell["solved"], cell["wrong"], flush=True)
    x, y = np.asarray(features), np.asarray(targets)
    weights = fit(x, y)
    report.update(coefficients=weights.tolist(), solved=len(y), wrong=int(y.sum()),
                  fitted_brier=float(np.mean((expit(x @ weights) - y)**2)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_transfer"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots", type=int, default=4096)
    args = parser.parse_args()
    if min(args.workers, args.shots) < 1:
        parser.error("Workers and shots must be positive")
    result = calibrate(args.workers, args.shots)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["coefficients"], result["fitted_brier"])
