# Continuous Decoding and Finite-Size Scaling in v1.2.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/43bbdb7a5524ca880c9672970b9c4f5033ce538c)

The current checkout includes three short examples that cover [paired window outcomes](../../demos/windows.py), [streaming one record](../../demos/stream.py) and [checking the scaling fit](../../demos/scaling.py). See the [demo guide](../../demos/README.md) for commands and expected outputs.

## Which changes improve accuracy?

![Paired block failures, window widths and warm decoding times across four codes](../../results/continuous_v120/comparison.png)

The [paired experiment](../../benchmarks/compare_continuous.py) compares the original v1.1.0 wheel at fixed width 6 with three v1.2 policies. Each row uses the same 12-round detector records, logical observables and Relay seed across all four methods. A failure means at least one wrong logical bit at final readout. We used the archived depth-7 schedule, projective Z preparation, SI1000 noise and two independent sampler seeds per setting. A separate pilot at 0.40% informed the retry policy and is excluded from these results.

| Code | Physical error | Records | v1.1 W6 | Adaptive width only | W6 + retry | Adaptive width + retry |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 | 0.35% | 1,536 | 177 | 180 | 136 | 140 |
| BB-36 | 0.50% | 1,536 | 602 | 612 | 533 | 548 |
| BB-72 | 0.35% | 1,024 | 82 | 83 | 63 | 70 |
| BB-72 | 0.50% | 1,024 | 421 | 424 | 398 | 408 |
| BB-144 | 0.35% | 512 | 8 | 10 | 5 | 6 |
| BB-144 | 0.50% | 512 | 149 | 141 | 139 | 130 |
| BB-288 | 0.35% | 256 | 1 | 1 | 1 | 1 |
| BB-288 | 0.50% | 256 | 53 | 51 | 51 | 45 |
| **Total failures** | | **6,656** | **1,493** | **1,502** | **1,326** | **1,348** |

**Accuracy and cost.** Adaptive width with retries reduced block LER from **22.43% to 20.25%** (9.71% relative). It rescued 332 records and introduced 187 failures. The paired change was −2.18 percentage points (95% CI −2.85 to −1.51, two-sided exact McNemar p = 2.00 × 10⁻¹⁰). The weighted time per 12-round record rose from **6.93 to 9.97 ms** (+43.9%). The adaptive plan used width 8 for 7,671 of 30,657 windows, attempted 15,248 retries and changed 6,146 local solutions.

**What the controls show.** Retries account for most of the improvement. Width adaptation alone gave no clear gain over v1.1 (p = 0.688). Fixed W6 with retries had the lowest pooled count, 1,326. Its difference from adaptive width with retries was inconclusive (p = 0.243). BB-36 and BB-72 account for 77% of these records. Both favored fixed W6 with retries by count. The two larger codes favored the adaptive combination by count. Only the two BB-36 primary comparisons survived Holm correction across the eight settings.

**BB-288 check.** Pooling the two BB-288 settings gives 54 → 46 failures on 512 records (p = 0.185). After seeing that result, we repeated the 0.50% setting on [1,024 independent records](../../results/continuous_v120/bb288/report.json) with two new Relay seeds. The batches gave 125 → 105 and 122 → 116 failures. Together this was **247 → 221** (24.12% → 21.58%, 82 rescued and 56 new). The paired change was −2.54 percentage points (95% CI −4.80 to −0.29, unadjusted p = 0.033). This selected follow-up supports a gain at one noise setting. It does not establish one across noise models or all seed choices.

**Width selection.** Each stream commits two blocks at a time. It counts residual detector events in the first six available blocks after subtracting earlier commitments. At or above $\lceil \mu + 0.5\sigma \rceil$, it waits for eight blocks. The local DEM estimates each detector's odd-parity probability $q_i$. We use $\mu=\sum_i q_i$ and $\sigma^2=\sum_i q_i(1-q_i)$. Detector correlations make this a heuristic. The terminal window consumes the remaining blocks together.

**Retry policy.** Both retry arms use the Refined preset. When post-processing returns a correction whose prior cost is at least the model mean minus half a standard deviation, we try a second decoding of that window. It uses the reverse check order, gain 0.60, damping 0.10 and up to nine BP sweeps. It skips Relay and recursive refinement. The replacement must satisfy the entire local syndrome and reduce prior cost by more than $10^{-9}$. A change in a provisional solution need not change the committed prefix. Every arm was checked against the original global detector and observable matrices on the 12-round records.

**BB-288 transfer.** The new `bb_288` preset uses $\ell=m=12$, $A=x^3+y^2+y^7$ and $B=y^3+x+x^2$. The nominal parameters are `[[288,12,18]]` as listed in [Bravyi et al., Table 3](https://arxiv.org/pdf/2308.07915#page=8). The v1.1 wheel receives the same graph from the new circuit builder with its largest supported calibration, distance 12. The v1.2 distance-18 configuration intentionally reuses those frozen coefficients. BB-288 data did not enter that calibration.

The [comparison figure](../../results/continuous_v120/comparison.png) shows pointwise paired 95% intervals and warm batch timings. The [report](../../results/continuous_v120/report.json) includes a Holm correction for the eight primary cell comparisons. Each timing is the median of four calls per method, with both orders on 48 records from each sampler seed. We used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF. Sampling, plan construction, lazy template initialization, JIT and parity checks ran outside the timer. The average weights each setting by its shot count. These values measure throughput on this workload.

## Long continuous streams

The [online decoder](../../src/getqldpc/continuous.py) builds a reference circuit of at most 11 rounds for the default policy. It reuses local models for preparation, interior rounds and readout. Each stream retains only a syndrome buffer, frame and counters. The plan also holds the shared local decoder matrices. Its size depends on the code and maximum lookahead. Unlike a full-record plan, it needs no matrix proportional to the total number of rounds.

The [long-run study](../../results/continuous_v120/long/report.json) used eight independent records per code at 0.20% physical error. The simulator sampled each full circuit. The decoder received one block at a time, with a final-round marker before readout. It made **14,291 commits over 28,672 check rounds**. The archive keeps the input, fault IDs, frame after each commit and widths for replay.

| Code | Rounds per record | Detector bits per record | Stream buffer in detector entries | Commits | Failed records |
|---|---:|---:|---:|---:|---:|
| BB-36 | 1,024 | 36,864 | 288 | 4,086 | 4/8 |
| BB-72 | 1,024 | 73,728 | 576 | 4,085 | 2/8 |
| BB-144 | 1,024 | 147,456 | 1,152 | 4,083 | 0/8 |
| BB-288 | 512 | 147,456 | 2,304 | 2,037 | 0/8 |

These runs check bounded buffering and continuity. They give little precision on reliability. Even 0/8 has a Wilson 95% upper limit near 32.4% for whole-record failure. The test does not measure hardware latency, total peak memory or a per-round logical error rate.

## Threshold and effective distance

To separate size effects from changes in logical qubit count, we compared BB-72, BB-144 and BB-288, all with $k=12$. This is a separate **three-round, full-history Refined** study. It tests cross-size transfer without window truncation. It cannot establish a threshold for arbitrarily long adaptive streams.

The [primary grid](../../results/continuous_v120/scaling/report.json) has 135,168 records across 33 settings, with four sampler seeds and two Relay seeds per setting. The low-noise fit uses binomial likelihood for $P_L=A p^s$, including zero counts. Following [the transfer study](transfer.md), the distance proxy is $2s$. The plot shows 95% profile intervals. At the primary cutoff, BB-288 contributes only 16 failures. Removing 0.40% leaves five, below the reporting minimum. Raising the cutoff to 0.45% changes the BB-288 estimate from 17.52 to 15.07. The intervals describe a fitted slope over that range and do not establish a change in algebraic code distance.

<p align="center">
  <img src="../../results/continuous_v120/scaling/scaling.png" alt="Measured block error curves and effective distance profiles for three codes with 12 logical qubits" width="1150" />
</p>

The [joint binomial model](../../src/getqldpc/finite_size.py) fits a common crossing $p_c$ and exponent $\nu$ over the shared critical grid.

$$
\operatorname{logit}(P_L) = a + b (d/12)^{1/\nu} \log(p/p_c).
$$

The model uses nominal distance as the size variable. We require a positive slope, an interior crossing, $0 < 1/\nu < 4$, adequate expected counts, a binomial deviance goodness-of-fit p-value of at least 0.05, and bounded 95% profile intervals. The inference conditions on the chosen Relay seeds. The primary 0.50%–0.70% interval contained no pairwise crossing.

An [independent follow-up](../../results/continuous_v120/scaling/followup/report.json) used 61,440 fresh records at five higher rates. Interpolation on log physical error gave BB-72/144 at **0.767%**, BB-72/288 at **0.727%** and BB-144/288 at **0.697%**. All three have overlapping pointwise Wilson intervals at one or both bracket endpoints. The common crossing model failed its fit check (deviance 56.05 on 11 degrees of freedom, p = 4.97 × 10⁻⁸). Dropping either endpoint also failed. **We withhold a common threshold and critical exponent.** More code sizes and experiments with rounds growing with distance would help distinguish finite-size corrections from a poor scaling model.

<p align="center">
  <img src="../../results/continuous_v120/scaling/followup/scaling.png" alt="Independent high-noise sweep with pairwise crossings and three rejected joint scaling fits" width="1150" />
</p>

## Stream a record and reproduce the results

This example uses Stim to supply one record. A live source can push detector blocks in measurement order without constructing a full-record graph.

```python
import getqldpc as q

code = q.AVAILABLE_PRESETS["bb_72"]()
schedule = q.build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
noise = q.NoiseModelConfig(p=0.0035, model="si1000")
cfg = q.make_refined_relay_lsd_config(distance=code.nominal_distance)
plan = q.ContinuousWindowDecoder(code, schedule, cfg, noise=noise)
rounds = 24
circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=rounds, noise=noise)
record = circuit.compile_detector_sampler(seed=42).sample(1)[0]
sizes = q.projective_round_sizes(code, rounds)
try:
    stream = plan.stream()
    offset = 0
    for i, size in enumerate(sizes[:-1]):
        block = record[offset:offset + size]
        for event in stream.push(block, last=(i == rounds - 1)):
            print(event.stop_block, event.width, event.frame)
        offset += size
    prediction = stream.flush(record[offset:]).frame
finally:
    plan.close()
```

A single push can produce several commits as the window contracts. Each event exposes `fault_ids`, the cumulative `frame`, `retried` and `revised`. When an ending is unannounced, call `flush(readout)` directly. A prefix already committed using a bulk boundary stays fixed. Marking the last check with `last=True` enables the terminal template when the window ends exactly there. A contradictory prefix raises an error. Use a fresh stream for each record. To compare a fixed width of six with retries enabled, pass `min_width=6, max_width=6, retry=True`.

The following commands replay the recorded decisions without resampling. The version comparison uses the installed code with the recorded v1.1 settings during replay.

```bash
uv run python benchmarks/compare_continuous.py --replay --input-dir results/continuous_v120
uv run python benchmarks/compare_continuous.py --replay --confirm --input-dir results/continuous_v120
uv run python benchmarks/continuous_memory.py --replay --input-dir results/continuous_v120/long
uv run python benchmarks/compare_scaling.py --replay --input-dir results/continuous_v120/scaling
uv run python benchmarks/compare_scaling.py --replay --followup --input-dir results/continuous_v120/scaling

# Render the comparison and scaling figures to separate run directories.
uv run getqldpc-ablation plot --input-dir results/continuous_v120
uv run getqldpc-ablation plot --input-dir results/continuous_v120/scaling
```

## Repeat the experiment in v1.2.0

Use a separate [v1.2.0 · `43bbdb7`](https://github.com/GetlinDu/Getqldpc/tree/43bbdb7a5524ca880c9672970b9c4f5033ce538c) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

Build the trusted control with `uv build --wheel` in a separate [v1.1.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/2a9301f529c50af72ec2fd8ebf3d87e973678678) and copy the wheel into the v1.2.0 checkout. For timing, use an idle CPU with the same affinity across versions.

```bash
uv run python benchmarks/compare_continuous.py --v110 getqldpc-1.1.0-py3-none-any.whl --workers 8 --output-dir runs/my_continuous
uv run python benchmarks/compare_continuous.py --v110 getqldpc-1.1.0-py3-none-any.whl --confirm --workers 8 --output-dir runs/my_continuous
uv run python benchmarks/continuous_memory.py --workers 8 --output-dir runs/my_continuous/long
uv run python benchmarks/compare_scaling.py --workers 12 --output-dir runs/my_continuous/scaling
uv run python benchmarks/compare_scaling.py --workers 12 --followup --output-dir runs/my_continuous/scaling
```
