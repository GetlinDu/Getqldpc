"""Rebuild two BB-36 circuits and contrast their topology and archived error rates."""

import json
from pathlib import Path

import getqldpc as q
from getqldpc.encoding import build_naive_baseline_schedule


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    trace = root / "bb_36_projective_si1000_optimization_trace.json"
    params = json.loads(trace.read_text(encoding="utf-8"))["optimized_schedule_params"]
    code = q.load_code("bb_36")
    schedules = {
        "Baseline": build_naive_baseline_schedule(code),
        "Co-designed": q.build_bb_algebraic_schedule(code, **params),
    }

    # The historical trace undercounted W4. Recount over every merged fault column.
    print("BB-36 | 3 projective Z rounds | SI1000 | recomputed topology at p=0.175%")
    for name, schedule in schedules.items():
        circuit = q.compile_projective_encoding_circuit(
            code, schedule, rounds=3, basis="Z", noise=q.NoiseModelConfig(p=0.00175, model="si1000")
        )
        graph = q.DEMHypergraph.from_stim_dem(
            circuit.detector_error_model(approximate_disjoint_errors=True)
        )
        stats = q.analyze_dem_topology(graph, circuit_depth=schedule.depth)
        print(f"{name:12} depth={stats.circuit_depth:2}  "
              f"4-cycles={stats.total_4cycles:,}  W4={stats.w4_logical_count:,}")

    print("\nArchived v0.1.0 block error rates at p=0.20% (95% Wilson intervals)")
    archive = root / "bb_36_projective_si1000.json"
    for pipeline in json.loads(archive.read_text(encoding="utf-8")):
        row = next(point for point in pipeline["points"] if point["p"] == 0.002)
        rate = row["logical_failures"] / row["shots"]
        print(f"{pipeline['label']:37} {row['logical_failures']:3}/{row['shots']}  "
              f"{rate:.2%} [{row['ler_ci95_low']:.2%}, {row['ler_ci95_high']:.2%}]")
    print("The circuit and decoder both change in this comparison.")


if __name__ == "__main__":
    main()
