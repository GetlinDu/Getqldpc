"""Feed one BB-72 record to an online decoder and verify the final frame."""

import numpy as np

import getqldpc as q


def main():
    code = q.load_code("bb_72")
    schedule = q.build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
    noise = q.NoiseModelConfig(p=0.0035, model="si1000")
    cfg = q.decoder_config("refined", distance=code.nominal_distance)

    # Stim stands in for a live source. Only the simulator needs the total round count.
    rounds = 24
    circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=rounds, noise=noise)
    record = circuit.compile_detector_sampler(seed=42).sample(1)[0]
    sizes = q.projective_round_sizes(code, rounds)
    plan = q.ContinuousWindowDecoder(code, schedule, cfg, noise=noise)
    try:
        print(f"BB-72 | {rounds} rounds | buffer capacity {plan.max_window_detectors} detector bits")
        stream = plan.stream()
        offset = 0
        for i, size in enumerate(sizes[:-1]):
            block = record[offset:offset + size]
            # A single push may emit zero, one or several permanent decisions.
            for event in stream.push(block, last=(i == rounds - 1)):
                print(f"Committed [{event.start_block}, {event.stop_block})  "
                      f"width={event.width}  retried={event.retried}")
            offset += size
        final = stream.flush(record[offset:])
        print(f"Readout committed through block {final.stop_block - 1}  width={final.width}")
        print("Final frame", final.frame.tolist())

        # Cross-check using the same policy with the entire record available up front.
        reference = q.predict(plan, record)
        np.testing.assert_array_equal(final.frame, reference)
        print("Stream and complete-record API agree.")
    finally:
        plan.close()


if __name__ == "__main__":
    main()
