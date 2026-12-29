# Python API

[Home](../README.md) · [CLI](cli.md) · [Architecture](architecture.md) · [Demos](../demos/README.md)

## Decode an existing circuit

Start with a code and a schedule or supply your own Stim circuit. The detector error model (DEM) specifies how faults map to observed detector events and logical flips. A code alone cannot determine those relationships. Keep the schedule, basis, rounds and noise model consistent with your records.

```python
import getqldpc as q

code = q.load_code("bb_36")
schedule = q.build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
noise = q.NoiseModelConfig(p=0.002, model="si1000")
rounds = 3
circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=rounds, noise=noise)
dem_graph = q.DEMHypergraph.from_stim_dem(
    circuit.detector_error_model(approximate_disjoint_errors=True)
)
dets, truth = circuit.compile_detector_sampler(seed=42).sample(32, separate_observables=True)
decoder = q.create_decoder(dem_graph, "refined", distance=code.nominal_distance)
try:
    one = q.predict(decoder, dets[0])
    batch = q.predict(decoder, dets)
    assert batch.shape == truth.shape and (one == batch[0]).all()
    print("Block failures", (batch != truth).any(axis=1).sum())
finally:
    decoder.close()
```

For any supported plan, `predict(plan, records)` accepts a binary vector of detector bits or a two-dimensional array in shot order. Output is a logical vector or a batch of logical vectors. Keep truth labels separate and use them only for scoring. For full diagnostics call the native methods.

## Decoder presets

`q.DECODER_PRESETS` lists the same names as the fixed-schedule CLI. Use `q.decoder_config(name, distance=...)` to obtain a fresh configuration. All historical `make_*_config` factories remain available for parameter control.

| Name | Starting point |
|---|---|
| `bp-osd`, `bp-lsd` | Flooding BP with global OSD or localized post-processing |
| `relay` | Serial BP, four-cycle gains, relay legs and LSD with factory defaults |
| `adaptive` | Residual-based damping, BP screening and adaptive LSD |
| `accuracy`, `guarded` | Candidate review, with a stricter evidence requirement for Guarded |
| `posterior`, `calibrated` | Logical-class scoring, with calibration and list expansion for Calibrated |
| `transfer` | Cross-size risk estimates and balanced search |
| `memory`, `refined` | Distance-conditioned risk, with reverse recovery for Refined |

For Memory and Refined use a supported BB code and pass its nominal distance (6, 10, 12 or 18). BB-288 uses the frozen distance-12 calibration. The [research studies](studies/README.md) describe the operating ranges. The default Relay configuration is distinct from a configuration selected by a joint search.

## Window plans

| Plan | Required input | `decode_detailed(record)` | `decode_batch(records)` |
|---|---|---|---|
| `CoDesignedQLDPCDecoder` | Full DEM | Predictions, faults, stage, iterations, cluster sizes | Predictions and telemetry |
| `SlidingWindowDecoder` | Full DEM and known round sizes | Final frame and global fault vector | Predictions |
| `ContinuousWindowDecoder` | Code, schedule and noise for repeated projective rounds | Final frame and widths | Predictions |

- [Finite history](studies/windows.md#stream-a-shot-or-reproduce-the-experiments) uses `push` for every block including readout. A push returns one commit or `None`. Finish with `flush()`.
- [Open-ended stream](../demos/stream.py) uses `push` for check rounds only. A push returns a tuple of commits. Mark the last check with `last=True` when known. Call `flush(readout)` exactly once. Without an ending marker, earlier bulk commitments remain fixed.
- Use a fresh `plan.stream()` per record and call `plan.close()` after all streams. A bounded input buffer does not measure total process memory or hardware latency.

## Joint design with a custom code

The following longer example searches a BB-72 circuit, then evaluates it at a separate noise level. For a smaller first run use the [quickstart](../demos/quickstart.py).

```python
import numpy as np
from getqldpc import (
    CoDesignConfig,
    CoDesignedQLDPCDecoder,
    DEMHypergraph,
    JointCircuitDecoderOptimizer,
    NoiseModelConfig,
    build_bivariate_bicycle_code,
    compile_projective_encoding_circuit,
)

# 1. Construct a custom Bivariate Bicycle code (e.g., [[72, 12, 6]]: ell=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2)
code = build_bivariate_bicycle_code(
    ell=6,
    m=6,
    a_terms=[(3, 0), (0, 1), (0, 2)],
    b_terms=[(0, 3), (1, 0), (2, 0)],
    name="Custom-BB-72",
    nominal_distance=6,
)
print(code.summary())

# 2. Run two-stage joint fault-tolerant circuit & low-complexity decoder optimization
optimizer = JointCircuitDecoderOptimizer(
    code,
    CoDesignConfig(
        encoding_mode="projective",
        basis="Z",
        rounds=3,
        noise_model="si1000",
        reference_p=0.002,
        stage1_budget=40,
        stage2_decoder_trials=6,
        validation_shots=1000,
    ),
)
result = optimizer.run()
print("Co-design summary:", result.summary_dict())

# 3. Compile a noisy Stim circuit with the co-designed schedule and decode syndrome batches
circuit = compile_projective_encoding_circuit(
    code,
    result.optimized_schedule,
    rounds=3,
    basis="Z",
    noise=NoiseModelConfig(p=0.0015, model="si1000"),
)
dem_graph = DEMHypergraph.from_stim_dem(
    circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
)
decoder = CoDesignedQLDPCDecoder(dem_graph, config=result.optimized_decoder_config)

try:
    sampler = circuit.compile_detector_sampler(seed=42)
    dets, obs = sampler.sample(shots=2000, separate_observables=True)
    preds, telemetry = decoder.decode_batch(dets.astype(np.uint8), workers=4)
finally:
    decoder.close()

block_ler = float(np.mean(np.any(preds != obs, axis=1)))
print(f"Block LER = {block_ler:.4e}")
print(f"Pure BP convergence rate = {100 * telemetry.pure_bp_convergence_rate:.2f}%")
print(telemetry.cluster_percentiles())
```
