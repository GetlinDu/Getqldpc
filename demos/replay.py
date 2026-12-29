"""Re-decode a rescued BB-144 record and a newly introduced failure."""

from pathlib import Path

from getqldpc.ablation import replay
from getqldpc.archive import load_report


def main():
    directory = Path(__file__).resolve().parents[1] / "results/refined_v110"
    cell = load_report(directory)["cells"][17]
    print(f"{cell['label']} | 3 projective Z rounds | SI1000 | p={cell['p']:.2%}")
    print("Each replay checks predictions and diagnostics against the v1.1 archive.")
    for shot in (282, 2109):
        record = replay(directory, cell_index=cell["index"], shot=shot)
        print(f"\nShot {shot}  simulated flips {record['truth']}")
        for method, result in record["decoders"].items():
            outcome = "failed" if result["failure"] else "correct"
            print(f"  {method:8} {outcome:7}  flips {result['prediction']}")

    # The two examples were deliberately selected. Use the entire cell for rates.
    print(f"\nAll {cell['shots']:,} archived records at this setting")
    for name, summary in cell["decoders"].items():
        print(f"  {name:8} {summary['failures']} failures ({summary['ler']:.4%})")
    effect = cell["effects"]["memory"]
    print(f"Refined rescued {effect['control_only']} records and introduced "
          f"{effect['treatment_only']} failures.")
    print(f"Paired change {100 * effect['delta']:+.4f} percentage points "
          f"(95% CI [{100 * effect['ci95_low']:.4f}, {100 * effect['ci95_high']:.4f}])")


if __name__ == "__main__":
    main()
