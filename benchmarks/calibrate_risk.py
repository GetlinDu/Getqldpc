"""Fit the two risk mappings using only the v0.7 BB-36/72 SI1000 archive."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from getqldpc import archive as archive_io
from getqldpc import CoDesignedQLDPCDecoder, ablation, make_posterior_relay_lsd_config
from getqldpc.adaptive_list import probe


class InitialListDecoder(CoDesignedQLDPCDecoder):
    """Stop after the first list and collect its features without using labels."""

    def _solve_localized_clusters(self, syndrome, bp_hard, posterior, budget=None, diagnostics=None):
        g = self.dem
        hard, ok, mass, cost = probe(
            g.var_ptr, g.var_chks, syndrome, g.prior_llrs, posterior, g.obs_matrix,
            self.config.shortlist_size, self.config.osd_order,
        )
        if ok and mass >= 0:
            self.features[syndrome.tobytes()] = (1. - mass, cost)
        return hard, [self.config.shortlist_size]


def fit(raw, wrong, excess=None):
    # Fast BP temperature scaling preserves ties. The OSD map also models
    # truncation risk when the winning pattern has an unusually high cost.
    x = logit(np.clip(raw, 1e-6, 1 - 1e-6))[:, None]
    if excess is not None:
        x = np.column_stack((np.ones(len(x)), x, excess))

    def objective(w):
        logits = x @ w
        return np.logaddexp(0., (1. - 2. * wrong) * logits).mean(), x.T @ (expit(logits) - wrong) / len(x)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", tol=1e-8)
    if not result.success and np.max(np.abs(result.jac)) > 1e-6:
        raise RuntimeError(result.message)
    coef = result.x.round(6)
    calibrated = expit(x @ coef)
    return dict(shots=len(x), failures=int(wrong.sum()), coefficients=coef.tolist(),
                raw_brier=float(np.mean((raw - wrong)**2)),
                fitted_brier=float(np.mean((calibrated - wrong)**2)))


def calibrate(workers):
    root = Path(__file__).resolve().parents[1] / "results/posterior_v070"
    report = archive_io.load_report(root)
    config = replace(make_posterior_relay_lsd_config(), review_candidates=False,
                     fast_posterior_threshold=0.)
    fast_rows, post_rows = [], []
    with archive_io.open_archive(root, report) as data:
        for i, cell in enumerate(report["cells"]):
            g, syn, truth = ablation._recorded_inputs(report, cell, data)
            raw = data[f"{i}_posterior_error_probability"]
            wrong = np.any(data[f"{i}_unreviewed_pred"] != truth, axis=1)
            mask = data[f"{i}_posterior_alternative"] > 0
            fast_rows.extend(zip(raw[mask], wrong[mask]))
            post = data[f"{i}_posterior_stage"] == 2
            scale = np.sqrt(np.sum(g.priors * (1. - g.priors) * g.prior_llrs**2))
            blocks = np.split(np.arange(cell["shots"]), len(cell["decoder_seeds"]))
            for seed, block in zip(cell["decoder_seeds"], blocks):
                ids = block[post[block]]
                dec = InitialListDecoder(g, config, seed=seed)
                dec.features = {}
                try:
                    pred, trace = dec.decode_batch(syn[ids], workers=workers)
                finally:
                    dec.close()
                if trace.post_invocations != len(ids):
                    raise ValueError("The recorded post-processing partition changed")
                errors = np.any(np.packbits(pred, axis=1) != truth[ids], axis=1)
                for j, error in zip(ids, errors):
                    item = dec.features.get(syn[j].tobytes())
                    if item is not None:
                        p, cost = item
                        post_rows.append((p, error, (cost - dec._expected_cost) / scale))
            print(cell["label"], len(fast_rows), len(post_rows), flush=True)
    return dict(source="results/posterior_v070", shots_sha256=report["shots_sha256"],
                fast=fit(*np.asarray(fast_rows).T), post=fit(*np.asarray(post_rows).T))


if __name__ == "__main__":
    from study_io import add_paths, destination

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    add_paths(parser, reading=False)
    args = parser.parse_args()
    output = destination(parser, args, ["calibration.json"])
    results = calibrate(args.workers)
    (output / "calibration.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(results)
