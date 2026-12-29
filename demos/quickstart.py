"""Decode one BB-36 detector record without running a schedule search."""

import numpy as np

import getqldpc as q


def main():
    code = q.load_code("bb_36")
    schedule = q.build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
    circuit = q.compile_projective_encoding_circuit(
        code, schedule, rounds=3, basis="Z", noise=q.NoiseModelConfig(p=0.002, model="si1000")
    )
    graph = q.DEMHypergraph.from_stim_dem(
        circuit.detector_error_model(approximate_disjoint_errors=True)
    )
    detector_bits, truth = circuit.compile_detector_sampler(seed=42).sample(
        shots=1, separate_observables=True
    )

    # Only the detector bits go into the decoder. Stim supplies truth for evaluation.
    decoder = q.create_decoder(graph, preset="relay")
    try:
        prediction, faults, stage, iterations, _ = decoder.decode_detailed(detector_bits[0])
    finally:
        decoder.close()

    np.testing.assert_array_equal((graph.h_dem @ faults) & 1, detector_bits[0])
    print(f"BB-36 | {graph.num_detectors} detectors | {graph.num_observables} logical bits")
    print(f"Syndrome verified. Exit stage {stage}, BP iterations {iterations}")
    print("Predicted flips", prediction.tolist())
    print("Simulated flips", truth[0].astype(int).tolist())


if __name__ == "__main__":
    main()
