# Refined Decoding and Sliding Windows in v1.1.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/2a9301f529c50af72ec2fd8ebf3d87e973678678)

<p align="center">
  <img src="../../results/refined_v110/scaling.png" alt="Measured SI1000 error curves, finite-size crossings and effective distance profile intervals for v1.0.0 and v1.1.0" width="1150" />
</p>

## BB-144 at low noise

At 0.30% physical error, the initial 256-column list could not explain the syndrome for any of the 18 failures in the [v1.0 three-round BB-144 experiment](../../results/memory_v100/report.json). Risk calibration applies only to solved lists, so it could not address those failures. The [new preset](../../src/getqldpc/refinement.py) revisits expensive recoveries from an infeasible first list. It uses fresh BP messages in reverse check order to choose a different set of fault columns.

The [main comparison](../../benchmarks/compare_refined.py) uses fresh sampler and Relay seeds, the v1.0.0 wheel, the archived depth-7 schedule, projective Z preparation, three rounds and SI1000 circuit noise. Each pair shares the detector record, logical truth and Relay seed. One failure means any logical bit was wrong at the end of the record. A rescue is a failure unique to v1.0. A new failure is unique to v1.1.

| BB-144 physical error | Pairs | Failures v1.0 → v1.1 | Rescued / new | Time per shot v1.0 → v1.1 |
|---|---:|---:|---:|---:|
| 0.20% | 32,768 | 9 → 1 | 8 / 0 | 311.6 → 297.1 µs |
| 0.30% | 16,384 | 43 → 13 | 32 / 2 | 530.3 → 494.1 µs |
| **0.20% and 0.30% pooled** | **49,152** | **52 → 14** | **40 / 2** | **384.5 → 362.8 µs** |
| 0.35% | 8,192 | 57 → 22 | 35 / 0 | 590.1 → 569.5 µs |
| 0.40% | 8,192 | 159 → 78 | 84 / 3 | 719.4 → 696.2 µs |

At the two lowest rates, BB-144 block LER fell from **0.1058% to 0.0285%**, a 73.1% relative reduction. The paired change was −0.0773 percentage points (95% CI −0.1072 to −0.0530, two-sided exact McNemar p = 4.11 × 10⁻¹⁰). The 0.20% point alone is sparse. Its Holm-adjusted p-value across the 25 settings was 0.102. The 0.30% point remained significant after adjustment.

**Where the 14 remaining failures came from.** The extra search ran on only 125 of the 49,152 low-noise BB-144 shots (0.25%). It reached 47 of the 52 original failures and corrected 40. Seven remained wrong after the search, five never triggered it and two were newly introduced. This breakdown separates missed cases from unsuccessful recovery.

Across all 151,552 shots, v1.1 rescued **785** and introduced **80** failures. The block failure count fell from 22,074 to 21,369 (−3.19% relative). The [full report](../../results/refined_v110/report.json) preserves individual comparisons, both configurations, the baseline wheel checksum, timing samples and per-shot budget totals aggregated by setting. BB-72 contributes one control setting and is excluded from scaling fits.

<p align="center">
  <img src="../../results/refined_v110/comparison.png" alt="Paired changes in block LER and time per shot for BB-36, BB-72, BB-90 and BB-144 across 25 three-round SI1000 settings" width="1150" />
</p>

**Recovery rule.** Let each fault have probability $p_j$ and prior log odds $w_j=\log((1-p_j)/p_j)$. The decoder requests a second ranking only if the first probe was infeasible and the recovered solution costs more than $\sum_j p_j w_j + \sqrt{\sum_j p_j(1-p_j)w_j^2}$. A fresh reverse BP pass uses at most six sweeps, gain 0.60 and damping 0.10. Two OSD searches use the new posterior alone and with one prior term. The full-rank basis remains in the expanded set. At this step, a feasible representative replaces the incumbent only if its computed floating-point cost is strictly lower. Rounding can affect near ties. The estimates from overlapping lists are never added together.

This path ran on 4,694 of 151,552 shots. The nominal expanded-list budget rose from 732.0 to 810.5 million assignments before pruning. The original BP and Relay exits, iteration counts, probe labels and risks matched exactly. With `trace=True`, `shot_refinement_sweeps` records reverse sweeps separately and `shot_budget_slots` includes their OSD searches.

## BB-36 timing and the cost of extra searches

The [posterior OSD kernel](../../src/getqldpc/posterior_osd.py) now visits the set bits in selected reduced columns, computes logical label changes once per free variable and reuses two 64-bit words for 65–128 pivots. It retains the prior addition order for floating-point ties. The serial BP sweep merges two inputs at a time when finding the two smallest message magnitudes. It keeps the earliest minimum on ties and uses a scalar update for odd tails.

In the main sweep, BB-36 took **132.2 → 117.1 µs/shot** across eight rates (−11.4%), with 6,200 → 6,199 failures. BB-144 took 571.7 → 550.6 µs/shot (−3.7%). Its largest time increase was 1.7% at 0.65% physical error. Overall time was **440.0 → 420.1 µs/shot** (−4.5%).

The main sweep used four warm, untraced 512-shot timings per version per setting. Both version orders ran on the first batch of each of two Relay seeds. We weighted per-setting medians by shot count. Because we sampled BB-144 more densely at low noise, this average describes the recorded workload. Both timing studies used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF. Sampling, graph construction, JIT warm-up and validation were outside the timer.

We repeated the [five original BB-36 settings](../../results/refined_v110/bb36.json) to check the regression in [the Memory study](memory.md). The [timing script](../../benchmarks/time_bb36.py) verifies the v0.9 and v1.0 wheels against their archived predictions. It times all six version orders for each of two Relay seeds, giving 12 measurements per setting and version.

| BB-36 | v0.9 µs/shot | v1.0 µs/shot | v1.1 µs/shot | Change vs v1.0 | Change vs v0.9 |
|---|---:|---:|---:|---:|---:|
| 3 rounds, 0.20% | 30.27 | 29.25 | 26.93 | −7.9% | −11.1% |
| 3 rounds, 0.30% | 54.21 | 55.15 | 50.45 | −8.5% | −6.9% |
| 3 rounds, 0.40% | 81.49 | 86.73 | 79.64 | −8.2% | −2.3% |
| 6 rounds, 0.20% | 125.64 | 119.03 | 112.93 | −5.1% | −10.1% |
| 6 rounds, 0.30% | 197.98 | 194.73 | 183.88 | −5.6% | −7.1% |
| **3 rounds pooled** | 55.32 | 57.04 | 52.34 | −8.2% | −5.4% |
| **6 rounds pooled** | 161.81 | 156.88 | 148.41 | −5.4% | −8.3% |

At three rounds and 0.40%, v1.0 again took longer than v0.9. The v1.1 median was 79.64 µs, below both earlier versions in this run. Small differences can vary with machine load. These measurements describe batched throughput on one CPU.

## Finite-size crossings and effective distance

The [scaling figure](../../results/refined_v110/scaling.png) covers 147,456 shots on the three swept codes. We fit a binomial power law to whole-block LER at 0.20%, 0.30%, 0.35% and 0.40%, retaining zero-failure points. Following [the transfer study](transfer.md), the effective distance proxy is twice the fitted log–log slope. Brackets give profile-likelihood 95% intervals.

| Code | Nominal distance | v1.0 proxy | v1.1 proxy | v1.1 with fit restricted to ≤ 0.35% |
|---|---:|---:|---:|---:|
| BB-36 | 6 | 7.02 [5.97, 8.12] | 7.04 [5.99, 8.15] | 6.93 |
| BB-90 | 10 | 12.71 [10.14, 15.56] | 15.78 [12.10, 19.97] | 25.88 |
| BB-144 | 12 | 13.11 [11.51, 14.85] | 17.34 [14.19, 20.92] | 15.93 |

These exponents describe a finite noise range. The BB-90 estimate changes sharply when the fit drops 0.40%, with zero observed failures at 0.20%. An estimate above the nominal distance does not imply a larger algebraic code distance.

We interpolated changes of sign in the LER difference on a log physical error axis. The primary sweep found BB-36/90 crossings at **0.550% → 0.593%** and BB-36/144 at **0.562% → 0.630%**. In each v1.1 bracket, the pointwise Wilson intervals overlap at one or both endpoints. Of 5,000 paired bootstrap draws, 4,899 and 4,059 retained both versions’ crossings in the original 0.50%–0.65% bracket. BB-90/144 reversed order more than once.

An [independent check](../../results/refined_v110/crossings/report.json) used 2,048 new shots at each of 15 settings from 0.50% to 0.70%. In this grid the BB-36/90 crossing moved from **0.581% to 0.629%** and BB-36/144 from **0.584% to 0.626%**. BB-90/144 crossed at 0.604% and 0.621%. All six estimates have overlapping Wilson intervals at one or both bracket endpoints. These measurements at three rounds do not establish an asymptotic threshold or a threshold shift. Concurrent validation makes this supplementary run suitable for accuracy comparisons only.

<p align="center">
  <img src="../../results/refined_v110/crossings/comparison.png" alt="Independent SI1000 scan with 95% Wilson intervals for each code and decoder from 0.50 to 0.70 percent" width="1150" />
</p>

## Causal multi-round decoding

The [sliding-window decoder](../../src/getqldpc/window.py) accepts detector blocks in circuit order, including the first boundary and the final data readout. A circuit with $T$ rounds has $T+1$ detector blocks. At width six with a two-block stride, the decoder waits for six blocks, commits faults whose first detector lies in the oldest two blocks, then carries the remaining syndrome into the overlap. It discards provisional right-edge decisions. `flush()` commits the tail and returns the cumulative logical frame.

The [window study](../../benchmarks/compare_windows.py) uses independent SI1000 records with rounds equal to nominal distance. Each row contains 1,024 shots. The two window sizes commit two blocks at a time using the v1.1 preset. Each result is a whole-record failure count. All four methods share the same shots and decoder seed in each row.

| Code | Rounds | Physical error | v1.0 full | v1.1 full | Width 4 | Width 6 |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 | 6 | 0.30% | 36 | 35 | 47 | 39 |
| BB-36 | 6 | 0.40% | 116 | 115 | 135 | 110 |
| BB-72 | 6 | 0.30% | 30 | 30 | 27 | 33 |
| BB-72 | 6 | 0.40% | 99 | 96 | 104 | 91 |
| BB-90 | 10 | 0.30% | 11 | 9 | 26 | 10 |
| BB-90 | 10 | 0.40% | 98 | 82 | 121 | 70 |
| BB-144 | 12 | 0.30% | 3 | 2 | 3 | 1 |
| BB-144 | 12 | 0.40% | 68 | 49 | 86 | 53 |
| **All 8,192 shots** | | | **461** | **418** | **549** | **407** |

With full histories, v1.1 reduced failures by 9.3% (52 rescued and 9 new, paired p = 1.80 × 10⁻⁸). For streaming, **width 6** was the better of the two tested choices. On BB-144 it limited each solve to 864 detector rows out of 1,728. Width 4 used at most 576 rows but increased the pooled LER by 1.60 percentage points compared with v1.1 full history. For width 6 the difference was −0.13 percentage points (95% CI −0.48 to +0.21, p = 0.487). The [paired data](../../results/refined_v110/windows/report.json) leave room for either a small benefit or a small penalty.

Each setting uses one Relay seed. The six-round records have seven blocks including the final readout. On BB-36 and BB-72, width 6 therefore makes its first commitment only one block before the end. Its largest local graph still covers 11/12 of the detector rows. Longer streams are needed to evaluate steady-state latency.

Every committed correction was checked against the original detector matrix and observable map. Matching the syndrome alone is insufficient to establish logical success. Insufficient overlap raises an error. On general rank-deficient detector models, a causal commitment can leave a later suffix without a solution even for a globally feasible record. The stream then raises `ValueError` and requires a new stream with a wider window or a full-history decode. It never silently revises earlier decisions.

## Stream a shot or reproduce the experiments

Use this example with a projective circuit, its detector graph `dem_graph`, the matching code and a single syndrome in circuit order. A real source can supply each block as soon as it is measured.

```python
import getqldpc as qldpc

sizes = qldpc.projective_round_sizes(code, rounds, basis="Z")
config = qldpc.make_refined_relay_lsd_config(distance=code.nominal_distance)
plan = qldpc.SlidingWindowDecoder(dem_graph, sizes, config, window_size=6, commit_size=2)
try:
    stream = plan.stream()
    offset = 0
    for size in sizes:
        event = stream.push(syndrome[offset:offset + size])
        offset += size
        if event is not None:
            print(event.stop_block, event.fault_ids, event.frame)
    prediction = stream.flush().frame
finally:
    plan.close()
```

`plan.decode_batch(syndromes)` returns logical predictions in input order. For an individual shot, `plan.decode_detailed(syndrome)` also returns the global binary fault vector. Only the streaming interface bounds buffered detector **input** by the window size. The plan is built from a known finite DEM and keeps local decoders and column maps. This experiment does not establish constant total memory usage or real-time hardware latency.

The [main archive](../../results/refined_v110/shots.npz) and [window archive](../../results/refined_v110/windows/shots.npz) support replay without resampling. Replay uses the installed decoder with each saved configuration and checks it against the recorded predictions. Repeating the original version comparison requires the baseline wheel. In the main study, cell 17 shot 282 was rescued and shot 2109 was a newly introduced failure. Run `uv run python demos/replay.py` for a [side-by-side replay](../../demos/replay.py) with the counts for all 16,384 records in that setting.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --memory --refined --workers 8 --output-dir runs/windows_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/refined_v110 --workers 8 --all-shots
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 282
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 2109
uv run getqldpc-ablation replay --input-dir results/refined_v110/crossings --workers 8 --all-shots
uv run getqldpc-ablation plot --input-dir results/refined_v110
uv run getqldpc-ablation plot --input-dir results/refined_v110/crossings
uv run python benchmarks/compare_windows.py --replay --workers 8 --input-dir results/refined_v110/windows
```

## Repeat the experiment in v1.1.0

Use a separate [v1.1.0 · `2a9301f`](https://github.com/GetlinDu/Getqldpc/tree/2a9301f529c50af72ec2fd8ebf3d87e973678678) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

Build the trusted comparison wheels with `uv build --wheel` in separate [v1.0.0](https://github.com/GetlinDu/Getqldpc/tree/eba685e51cdea2055fcde08ded80fc1712b10ed5) and [v0.9.0](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) checkouts. Copy the wheels to the project root. For timings, use an idle machine and the same CPU affinity across versions.

```bash
uv run python benchmarks/compare_refined.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --output-dir runs/my_refined
uv run python benchmarks/compare_refined.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --check-crossings --output-dir runs/my_refined
uv run python benchmarks/time_bb36.py --v090 getqldpc-0.9.0-py3-none-any.whl --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --output-dir runs/my_refined
uv run python benchmarks/compare_windows.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 12 --output-dir runs/my_refined/windows
```
