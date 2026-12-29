"""Check worker equivalence and recover throughput ratios from archived batch times."""

import json
from pathlib import Path
from statistics import median

import numpy as np

import getqldpc as q


def main():
    source = Path(__file__).resolve().parents[1] / "results/decoder_v020.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    code = q.load_code(report["code"])
    schedule = q.build_bb_algebraic_schedule(code, **report["schedule"])
    circuit = q.compile_projective_encoding_circuit(
        code, schedule, rounds=report["rounds"], basis=report["basis"],
        noise=q.NoiseModelConfig(p=0.002, model=report["noise"]),
    )
    graph = q.DEMHypergraph.from_stim_dem(circuit.detector_error_model(approximate_disjoint_errors=True))

    # Four 64-record blocks exercise both batch paths in the installed version.
    batch = circuit.compile_detector_sampler(seed=42).sample(256)
    decoder = q.CoDesignedQLDPCDecoder(graph, q.DecoderConfig(**report["decoder"]))
    try:
        serial, _ = decoder.decode_batch(batch, workers=1)
        parallel, _ = decoder.decode_batch(batch, workers=4)
    finally:
        decoder.close()
    np.testing.assert_array_equal(parallel, serial)
    print(f"Local v{q.__version__} | 1 and 4 workers agree on all {len(batch)} BB-36 records.")

    # Recompute speedups from raw times on the original machine, without timing this host.
    print("\nArchived BB-36 | 3 rounds | SI1000 | median microseconds per record")
    print("      p    v0.1.1 x1    v0.2.0 x1   speedup    v0.2.0 x4   speedup")
    for point in report["points"]:
        times = {}
        for method in ("v0.1.1", "v0.2.0", "v0.2.0_x4"):
            batches = [ms for trial in point["trials"] for ms in trial["decode_ms"][method]]
            times[method] = median(batches) * 1000 / report["shots_per_seed"]
        base, one, four = times["v0.1.1"], times["v0.2.0"], times["v0.2.0_x4"]
        print(f"{point['p']:7.2%} {base:12.1f} {one:12.1f} {base / one:8.2f}x"
              f"{four:12.1f} {base / four:8.2f}x")


if __name__ == "__main__":
    main()
