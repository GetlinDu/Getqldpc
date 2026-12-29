"""Refit the archived three-round experiment and check the common-threshold model."""

from pathlib import Path

from getqldpc.archive import load_report
from getqldpc.finite_size import analyze_finite_size


def main():
    root = Path(__file__).resolve().parents[1] / "results/continuous_v120/scaling"
    print("Full-history Refined | 3 projective Z rounds | SI1000 | 12 logical qubits")
    for name, directory in (("Primary", root), ("Follow-up", root / "followup")):
        report = load_report(directory)
        results = analyze_finite_size(
            report["cells"], fit_max_p=report["fit_max_p"], crossing_range=report["crossing_range"]
        )
        if not report["followup"]:
            print(f"\nEffective distance proxy (twice the slope), p <= {report['fit_max_p']:.2%}")
            for code, fit in results["fits"].items():
                print(f"{code:7} {fit['d_eff']:5.2f}  95% profile interval "
                      f"[{fit['ci95_low']:.2f}, {fit['ci95_high']:.2f}]")
            reduced = results["fit_sensitivity"]["bb_288"]
            print(f"BB-288 dropping the highest fit rate  {reduced['status']} "
                  f"({reduced['failures']} failures)")

        joint = results["joint"]
        print(f"\n{name} common crossing model  {joint['status']}")
        for pair in results["crossings"]:
            rate = "" if pair["p"] is None else f" at {pair['p']:.3%}"
            print(f"  {' / '.join(pair['codes'])}  {pair['status']}{rate}")
        if joint["gof_p"] is not None:
            print(f"Goodness-of-fit p={joint['gof_p']:.3g}")
        if joint["pc"] is None:
            print("Common threshold and critical exponent withheld.")


if __name__ == "__main__":
    main()
