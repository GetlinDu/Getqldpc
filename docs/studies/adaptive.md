# Adaptive Decoding in v0.4.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/f4a91073a0d8e383a204a876e4ad2ac0e3a27fcb)

**When to use it.** The adaptive preset reduced batch decoding time in all five held-out cases. The strongest accuracy control, v0.3.0 Relay-LSD with four-cycle damping off, had fewer failures in four cases. Keep that control when selecting a schedule. Use `--adaptive` to add the new decoder to a benchmark without changing the optimizer or its search budget.

<p align="center">
  <img src="../../results/adaptive_v040/comparison.png" alt="Matched decoding times, changes in block logical error rate with paired intervals, and BP risk recall and precision across five circuits" width="1050" />
</p>

## What changes during decoding

- **Dynamic four-cycle damping.** Each serial BP leg starts at the ordinary NMS gain of 0.85. Every three sweeps the decoder counts unsatisfied checks. The first checkpoint establishes a reference. A checkpoint that fails to beat the best count triggers one sweep with the cycle-weighted gain from [Section 1.4](../architecture.md#14-cycle-aware-horizontally-layered-serial-cycle-relay-lsd-decoder), using β = 0.06. A second consecutive stall hands off to the next Relay leg or LSD. Improvement clears the stall. The original iteration caps remain in place.
- **BP convergence screening.** A valid syndrome can still give the wrong logical bits. Screen Relay exits and initial BP exits taking at least 10 iterations. For the accepted hard decision $x$, flag a prior cost $\sum_j x_j L_j \geq \sum_j p_j L_j$, where $p_j$ is the DEM prior and $L_j$ its log-likelihood ratio. Only evaluation uses the observed logical bits. The flag never changes a prediction.
- **Adaptive LSD budget.** For local matrices with up to 64 columns, repeatedly solve checks with one unknown. A proven conflict requires further cluster growth. A fully determined and consistent assignment gives the unique solution. Both outcomes skip Gaussian elimination. Every unresolved or larger matrix retains the full OSD search, with the usual global fallback.

Reuse `dem_graph` and `dets` from the [Python API example](../api.md).

```python
from getqldpc import CoDesignedQLDPCDecoder, make_adaptive_relay_lsd_config

cfg = make_adaptive_relay_lsd_config()
decoder = CoDesignedQLDPCDecoder(dem_graph, cfg, seed=403000)
try:
    pred, stats = decoder.decode_batch(dets, workers=8, trace=True)
    print(stats.shot_bp_risk, stats.shot_damped_sweeps)
    print(stats.local_eliminations, stats.local_solves_skipped)
finally:
    decoder.close()
```

Set `cycle4_damping=0` with a positive window for early handoff alone, or `cycle4_window=0` for static gain. Set `bp_risk_threshold=0` to disable screening and `adaptive_lsd=False` for full local elimination. The CLI writes diagnostics to Markdown and the per-point `adaptive_diagnostics` JSON field. Routine CLI timing includes the trace needed for screening metrics.

## Paired comparison with v0.3.0

The [calibration sweep](../../results/adaptive_v040/calibration.json) tested ten window and gain combinations on 4,096 BB-36 shots at `p = 0.003` on the archived order. The selected setting had 96 failures, compared with 110 with damping off. We froze it before generating **40,960 new shots**. Each row below uses four independent batches of 2,048 shots, shared across methods. All runs use projective Z preparation, three rounds of SI1000 noise, depth 7, BP message damping 0.20 and the same four Relay legs. The schedules come from [the v0.3.0 study](damping.md).

| Code and schedule | p | v0.3 off | v0.3 fixed β = 0.12 | Handoff only | Adaptive | Δ LER, percentage points [95% CI] | Holm p | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BB-36 Archived | 0.002 | 51 | 56 | 56 | 58 | +0.085 [−0.046, +0.223] | 0.743 | 1.27× |
| BB-36 Archived | 0.003 | 206 | 227 | 205 | 228 | +0.269 [+0.032, +0.511] | 0.158 | 1.33× |
| BB-36 Pilot | 0.003 | 255 | 268 | 257 | 247 | −0.098 [−0.365, +0.168] | 1.000 | 1.27× |
| BB-36 D7-290 | 0.003 | 228 | 275 | 231 | 246 | +0.220 [−0.047, +0.490] | 0.494 | 1.35× |
| BB-72 Archived | 0.003 | 132 | 144 | 128 | 134 | +0.024 [−0.158, +0.208] | 1.000 | 1.29× |

Counts are block failures out of 8,192. Δ is adaptive minus v0.3 off. The [comparison figure](../../results/adaptive_v040/comparison.png) shows pointwise paired Newcombe intervals. Exact two-sided McNemar tests use Holm correction across the five cases. The five comparisons against handoff only form a second family. Neither family had an adjusted p-value below 0.05. This does not establish equivalence. Across this particular mix of cases, off had 872 failures (2.129%), fixed damping 970 (2.368%), handoff only 877 (2.141%) and adaptive 913 (2.229%).

**Where the savings came from.** Mean BP iterations fell from 13.36 to 10.51 with early handoff and to 10.22 with pulses. The full preset shortened 18,317 BP legs and applied 29,721 damped sweeps on 9,977 shots. Relative to handoff alone, pulses rescued 158 shots and introduced 194 failures. The larger part of the iteration reduction came from handing off early.

**Elimination budget.** A fifth control, `full_lsd`, used the same dynamic BP with screening and peeling disabled. Peeling skipped 4,667 of 11,129 local eliminations (41.9%) and reduced the total columns sent to local elimination from 311,077 to 280,044 (10.0%). Both paths used 33 global fallbacks. The logical predictions, exit stages, iteration counts, damped sweeps and maximum cluster sizes matched on every shot. The counts measure the amount of work. The timing below covers the entire decoder.

**Timing protocol.** The [version comparison](../../benchmarks/compare_adaptive.py) loads both reference configurations from the actual v0.3.0 wheel. We measured warm `decode_batch` calls with tracing disabled on an Intel Core i9-14900KF running Windows 11, with eight workers on logical CPUs 0, 2, …, 14. Each of four batches ran twice in opposite orders. Speedup divides the median of the eight v0.3 off times by the corresponding adaptive median. Sampling, compilation and correctness checks were outside the timer. The [report](../../results/adaptive_v040/report.json) includes every timing, the baseline wheel digest, settings, versions and paired counts. These are batch throughput measurements on one host.

## Failure mechanisms and replay

The [exit analysis](../../results/adaptive_v040/failures.json) separates **wrong BP convergence** from **failure after post-processing**. Compared with v0.3 off, adaptive rescued 189 shots and introduced 230 failures. Of the latter, 212 exited through post-processing. Even when both paths reached post-processing, 140 shots improved and 152 regressed. An exit labels where the decoder finished. It cannot establish which operation caused the error.

| Adaptive exit | Shots | Logical failures | Risk flags | Failures flagged |
|---|---:|---:|---:|---:|
| Initial BP | 32,259 | 99 | 668 | 15 |
| Relay BP | 4,562 | 114 | 3,363 | 110 |
| Post-processing | 4,139 | 700 | — | — |

Among the 36,821 BP and Relay exits, 213 were logically wrong (0.58%). The screen caught 125 of them (**58.7% recall**) with 3,906 false alarms (**3.10% precision**). Of 88 misses, 84 converged before iteration 10. Flags help prioritize replay, but most flagged outputs were correct. Early incorrect convergence and the 700 post-processing failures remain open problems.

The [shot archive](../../results/adaptive_v040/shots.npz) adds per-shot risk flags and pulse counts to the v0.3 replay data. In cell 1, shot 776 is a flagged Relay failure after 41 iterations. Shot 37 is an unflagged initial BP failure after three iterations. Pulses change the outcome from success to failure on shot 101 and from failure to success on shot 584 compared with handoff alone.

```bash
# Try the extra pipeline on a newly optimized circuit.
uv run getqldpc --adaptive --code bb_36 --workers 8 --output-dir runs/adaptive_codesign

# Replay the 4,545 recorded failures across five configurations, or inspect one shot.
uv run getqldpc-ablation replay --input-dir results/adaptive_v040 --workers 8
uv run getqldpc-ablation replay --input-dir results/adaptive_v040 --cell 1 --shot 776
uv run getqldpc-ablation plot --input-dir results/adaptive_v040
uv run python benchmarks/analyze_adaptive.py --input-dir results/adaptive_v040
```

## Repeat the experiment in v0.4.0

Use a separate [v0.4.0 · `f4a9107`](https://github.com/GetlinDu/Getqldpc/tree/f4a91073a0d8e383a204a876e4ad2ac0e3a27fcb) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

Place the trusted v0.3.0 wheel in the v0.4.0 project root.

```bash
uv run python benchmarks/calibrate_adaptive.py --workers 8 --output-dir runs/my_adaptive
uv run python benchmarks/compare_adaptive.py --baseline getqldpc-0.3.0-py3-none-any.whl --workers 8 --output-dir runs/my_adaptive
uv run python benchmarks/analyze_adaptive.py --output-dir runs/my_adaptive
```

The comparison uses the frozen preset independently of any new calibration result. Replay uses the stored samples and does not require the baseline wheel. Fresh Stim samples and throughput can vary across environments.
