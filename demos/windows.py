"""Separate window adaptation from retries on the same archived detector records."""

from pathlib import Path

import numpy as np

from getqldpc.ablation_stats import paired_effect
from getqldpc.archive import load_report, open_archive


def main():
    directory = Path(__file__).resolve().parents[1] / "results/continuous_v120"
    report = load_report(directory)
    groups = {method: [] for method in report["methods"]}
    with open_archive(directory, report) as archive:
        for cell in report["cells"]:
            prefix = f"{cell['index']}_"
            truth = archive[prefix + "obs"]
            for method in groups:
                # One incorrect logical bit makes the entire block a failure.
                predicted = archive[prefix + method + "_pred"]
                groups[method].append(np.any(predicted != truth, axis=1))

    errors = {name: np.concatenate(parts) for name, parts in groups.items()}
    count = len(errors["fixed"])
    print(f"{count:,} paired records | BB-36/72/144/288 | 12 rounds | SI1000 at 0.35% and 0.50%")
    for method, flags in errors.items():
        print(f"{method:12}  {flags.sum():,} failures  {flags.mean():.2%}")
    effect = paired_effect(errors["adaptive"], errors["fixed"])
    print(f"Width + retry vs fixed W6  {100 * effect['delta']:+.2f} percentage points "
          f"(95% CI [{100 * effect['ci95_low']:.2f}, {100 * effect['ci95_high']:.2f}])")
    for treatment, control in (("width_only", "fixed"), ("adaptive", "retry_only")):
        comparison = paired_effect(errors[treatment], errors[control])
        print(f"{treatment} vs {control}  exact McNemar p={comparison['p_value']:.3f}")

    # Weight each setting's archived timing median by its number of records.
    times = {}
    for method in ("fixed", "adaptive"):
        total_us = sum(c["shots"] * c["us_per_shot"][method] for c in report["cells"])
        times[method] = total_us / count / 1000
    print(f"Archived warm batch times (ms/record)  fixed {times['fixed']:.2f}  "
          f"adaptive {times['adaptive']:.2f}  ({times['adaptive'] / times['fixed'] - 1:+.1%})")


if __name__ == "__main__":
    main()
