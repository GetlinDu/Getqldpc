# Decoder Accuracy in v0.5.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd)

**Can we reduce logical errors while keeping the throughput gain?** On 40,960 fresh matched shots, the v0.5.0 preset produced 692 block failures (1.689%), compared with 835 (2.039%) on v0.3.0 and 856 (2.090%) on v0.4.0. The relative reductions were **17.1% and 19.2%** for this mix of circuits. Every case ran faster. Three of the five cases had significantly fewer failures against both references after correction for multiple testing.

<p align="center">
  <img src="../../results/accuracy_v050/comparison.png" alt="Block logical error rate, median batch decoding time per shot and paired 95% intervals for v0.5.0 against v0.3.0 and v0.4.0" width="1100" />
</p>

## What the decoder checks

1. **Fast BP convergence.** A correction can reproduce the measured syndrome and still predict the wrong logical bits. The decoder looks for three or four active, high-prior faults in a connected component of degree-three DEM columns. It searches for disjoint replacements of equal or smaller weight with exactly the same detector parity. It sums relative prior odds within each logical class, including the original solution. A different class must win outright to change the decision. Ties retain the original correction. No observed logical label enters the decoder.
2. **Selective four-cycle damping.** Every two sweeps, compare the number of unsatisfied checks with the best count in the current leg. Only a strict rise on the first stalled checkpoint triggers a single damped sweep (β = 0.03). A flat count does not trigger a pulse. Two consecutive stalls hand off to the next leg or post-processing. The preset allows two Relay legs.
3. **Bounded post-processing.** Rank DEM columns by posterior LLR plus prior LLR. Try packed OSD-CS on the 256 lowest-scoring columns, retaining every detector row and using the original prior cost for candidate selection. The pair search covers the first 64 free columns. If the selected columns cannot span the syndrome, fall back to adaptive LSD. The same logical-class review also applies to Relay and post-processing outputs.

The [review implementation](../../src/getqldpc/bp_review.py) restricts the prior LLR to within 1.4 of the graph minimum and limits each eligible detector to eight selected neighbors. It skips oversized searches. These choices keep the review local and can miss other logical classes. A flag means that a competing class exists. A change can help or hurt.

## Three-version experiment

The v0.4.0 archives informed development. A separate [5,120-shot calibration](../../results/accuracy_v050/calibration.json) compared seven schedules for BP updates. The selected setting and its no-pulse control tied at 107 failures. The selected setting took 37,422 iterations versus 37,554. We froze the preset before the final experiment.

Each row uses **8,192 shots** from four new Stim seeds. All six configurations see the same four batches. These are projective Z-basis circuits with three rounds of SI1000 noise and depth-7 schedules. The [comparison script](../../benchmarks/compare_accuracy.py) loads the actual v0.3.0 zero-damping decoder and v0.4.0 adaptive decoder from wheels. Fresh inputs explain why their counts differ from [the adaptive study](adaptive.md).

| Code and schedule | p | v0.3 failures | v0.4 failures | v0.5 failures | Speedup vs v0.3 / v0.4 | Holm p vs v0.3 / v0.4 |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 Archived | 0.002 | 47 | 43 | 32 | 1.70× / 1.39× | 0.0803 / 0.135 |
| BB-36 Archived | 0.003 | 220 | 230 | 169 | 1.98× / 1.53× | 5.84e−6 / 1.62e−8 |
| BB-36 Pilot | 0.003 | 230 | 226 | 183 | 1.99× / 1.61× | 0.00105 / 0.00210 |
| BB-36 D7-290 | 0.003 | 210 | 230 | 206 | 2.06× / 1.64× | 0.793 / 0.135 |
| BB-72 Archived | 0.003 | 128 | 127 | 102 | 1.91× / 1.58× | 0.00517 / 0.0153 |

The [figure](../../results/accuracy_v050/comparison.png) shows pointwise 95% paired Newcombe intervals for v0.5.0 minus each reference. Exact two-sided McNemar tests use Holm correction over ten version comparisons. The [report](../../results/accuracy_v050/report.json) includes every timing, package version, wheel digest, decoder configuration and paired failure count.

**Timing.** We warmed each decoder on all samples, rotated the starting version by batch and reversed the order on the second pass. The figure shows the median of eight timed `decode_batch` calls per version and case, divided by the batch size. Timing includes candidate review, with tracing off. It excludes graph construction, sampling, compilation and correctness checks. The host used Windows 11, an Intel Core i9-14900KF and eight workers on logical CPUs 0, 2, …, 14. Results measure throughput on this host. Mean BP iterations per shot fell from 13.26 on v0.3.0 and 10.10 on v0.4.0 to 6.67.

## Where the improvement came from

The three controls below keep the other v0.5.0 settings fixed. Gains overlap and cannot be added together. The 15 per-case control comparisons form a separate Holm family.

| Control | Control failures | Rescued by v0.5 | Introduced by v0.5 | Cases with adjusted p < 0.05 |
|---|---:|---:|---:|---:|
| Skip the same-syndrome review | 709 | 36 | 19 | 0 / 5 |
| Disable pulses, retain early handoff | 738 | 143 | 97 | 0 / 5 |
| Replace the shortlist and wider OSD search with order-8 LSD | 850 | 220 | 62 | 4 / 5 |

The strongest evidence favors the **post-processing change**. The shortlist solved 5,929 of 5,969 post-processing cases and 40 required LSD. The effect of the damping pulses alone remains uncertain. The new preset used 17,688 damped sweeps, down from 29,157 on v0.4.0.

**Fast BP** means initial BP acceptance before iteration 10. Among 30,990 such decisions, the unreviewed decoder made 75 logical errors. Of 48 flags, 25 were true errors (52.1% precision, 33.3% recall). Review rescued 12 shots and introduced six failures, leaving 69. The Relay-only count went from 59 to 61. Keep these small discordant counts in mind when interpreting the overall improvement.

An [independent fast BP check](../../results/accuracy_v050/fast_bp.json) used another 262,144 shots at `p = 0.003`, equally split between the three BB-36 schedules and BB-72 Archived. Of 189,484 fast exits, the review flagged 415 and identified 208 of the original 528 errors (**50.1% precision, 39.4% recall**). Across 106 revised decisions it rescued 56, introduced 46 failures and left four wrong under both decisions. Fast BP failures fell to 518. The effect varied by schedule. No individual comparison passed Holm correction across the four tests. These samples are separate from the three-version comparison.

| Fast BP sample | Fast exits | Errors before → after review | Rescued / introduced |
|---|---:|---:|---:|
| BB-36 Archived | 49,580 | 132 → 129 | 15 / 12 |
| BB-36 Pilot | 48,993 | 82 → 83 | 14 / 15 |
| BB-36 D7-290 | 47,681 | 156 → 157 | 14 / 15 |
| BB-72 Archived | 43,230 | 158 → 149 | 13 / 4 |

## Use and reproduce the results

Reuse `dem_graph` and `dets` from the [Python API example](../api.md).

```python
from getqldpc import CoDesignedQLDPCDecoder, make_accuracy_relay_lsd_config

dec = CoDesignedQLDPCDecoder(dem_graph, make_accuracy_relay_lsd_config(), seed=503000)
try:
    pred, stats = dec.decode_batch(dets, workers=8, trace=True)
    print(stats.review_ambiguous, stats.review_changed, stats.shortlist_solved)
    print(stats.shot_review_ambiguous, stats.shot_review_changed)
finally:
    dec.close()
```

The [v0.5.0 archive](../../results/accuracy_v050/shots.npz) supports offline replay from the current checkout. Cell 0, shot 2434 is a successful correction after six iterations. Shot 4526 is a harmful change after two. Compare `accuracy` and `unreviewed` on both. `--accuracy` adds the preset to the normal optimizer output and leaves the existing search space unchanged.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --adaptive --accuracy --workers 8 --output-dir runs/accuracy_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/accuracy_v050 --cell 0 --shot 2434
uv run getqldpc-ablation replay --input-dir results/accuracy_v050 --cell 0 --shot 4526
uv run getqldpc-ablation replay --input-dir results/accuracy_v050 --workers 8 --all-shots
uv run getqldpc-ablation plot --input-dir results/accuracy_v050
```

## Repeat the experiment in v0.5.0

Use a separate [v0.5.0 · `746e606`](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

For new timings, build trusted wheels from the [v0.3.0 source](https://github.com/GetlinDu/Getqldpc/tree/26b8952d2e107914b41ff10bb1cc291993c3246b) and [v0.4.0 source](https://github.com/GetlinDu/Getqldpc/tree/f4a91073a0d8e383a204a876e4ad2ac0e3a27fcb) with `uv build --wheel` in separate checkouts. Put both wheels in the v0.5.0 project root. Calibration records the search separately. The comparison and fast BP check use the frozen v0.5.0 preset. Fresh sampling can vary across Stim versions and CPU architectures.

```bash
uv run python benchmarks/calibrate_accuracy.py --workers 8 --output-dir runs/my_accuracy
uv run python benchmarks/compare_accuracy.py --v030 getqldpc-0.3.0-py3-none-any.whl --v040 getqldpc-0.4.0-py3-none-any.whl --workers 8 --output-dir runs/my_accuracy
uv run python benchmarks/check_fast_bp.py --workers 8 --output-dir runs/my_accuracy
```
