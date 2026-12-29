# Logical-Class Posteriors in v0.7.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/bfaf27bd52afd8b659d275985d0e7d8fb9d5f59d)

Across 327,680 paired BB-36 and BB-72 shots, the posterior preset reduced block logical failures from **5,668 on v0.5.0 and 5,650 on v0.6.0 to 5,497**. Compared with v0.6.0, it rescued 19 more fast BP errors and introduced five fewer. Most of the overall gain came from post-processing.

<p align="center">
  <img src="../../results/posterior_v070/comparison.png" alt="Three-version comparison of fast BP rescues, harmful changes, total block failures and decoding times" width="1100" />
</p>

## How the decoder scores a logical class

Different fault patterns can explain the same detector events. Let $S$ be the list of distinct patterns consistent with the observed syndrome, $L(e)$ the logical bits of pattern $e$, and $c_j$ the prior log odds of no fault versus a fault in DEM column $j$. Under the independent merged-column model, the decoder estimates

$$
\widehat P(\ell\mid s,S) =
\frac{\sum_{e\in S:\,L(e)=\ell} \exp(-\sum_j c_j e_j)}
     {\sum_{e\in S} \exp(-\sum_j c_j e_j)}.
$$

All weights use the physical priors. BP scores guide the search. The probability is conditional on the candidates the search found. Omitted patterns and circuit correlations can affect it.

- **[Fast BP](../../src/getqldpc/posterior.py)** runs only on initial BP exits before iteration 10. The search now admits two likely degree-three faults plus a third fault crossing the component boundary. It also retains the local three- and four-column search. For competing logical classes it expands each candidate with a syndrome-preserving pair substitution, removes duplicate physical solutions, and selects the highest-weight pattern in the winning class. A change requires the **best alternative class** to have probability **strictly above 0.54**. Other BP and Relay exits retain the v0.5 review.
- **[OSD](../../src/getqldpc/posterior_osd.py)** sums class weights on a 256-column shortlist over zero, single and pair assignments to free columns, plus triples among the first 20 free columns. If the representative costs more than 1.5 times the expected prior cost, a [second ranking](../../src/getqldpc/shortlist.py) triples the prior term in column selection and caps the pair window at 48. The lower-cost representative wins across lists, so overlapping lists do not get added together. More than 64 observables triggers the original minimum-cost OSD path. The legacy local review still runs after post-processing.
- **[Serial BP](../../src/getqldpc/decoder.py)** reuses the two outgoing magnitudes per check on uniform-gain sweeps. Batch decoding computes residual parity from active fault columns. The comparison checks that stages, iteration counts, damping counts and maximum cluster sizes match the controls on every shot.

**Development data.** We used the [v0.6 archive](../../results/guarded_v060) to develop the search, threshold and retry policy. On 247,405 fast exits, a [cutoff sweep](../../results/posterior_v070/calibration.json) gave 34 rescues and 19 harmful changes at 0.54 versus 27 and 15 at 0.55. We chose 0.54 to retain seven more rescues for four additional harms, then froze the settings for the following comparison.

## Held-out results

The [benchmark](../../benchmarks/compare_posterior.py) loads the v0.5.0 and v0.6.0 presets from their wheels. Each case has 65,536 new shots with Z-basis projective preparation, three SI1000 rounds and a depth-7 schedule. Four Relay seeds each receive four independent batches of 4,096. Every decoder receives the same events and Relay weights within each block. The [full report](../../results/posterior_v070/report.json) includes wheel hashes, seeds, settings, per-case statistics and timing samples.

Values in each row are in release order, **v0.5.0 / v0.6.0 / v0.7.0**. Block failures and time cover all exits.

| Code and schedule | p | Block failures | Fast rescues | Fast harms | µs per shot |
|:--|--:|--:|--:|--:|--:|
| BB-36 Archived | 0.002 | 322 / 318 / 308 | 5 / 2 / 4 | 8 / 1 / 0 | 50.5 / 51.0 / 42.9 |
| BB-36 Archived | 0.003 | 1,309 / 1,307 / 1,273 | 10 / 5 / 10 | 11 / 4 / 4 | 82.2 / 81.8 / 70.0 |
| BB-36 Pilot | 0.003 | 1,494 / 1,492 / 1,416 | 11 / 5 / 5 | 16 / 8 / 4 | 106.9 / 107.2 / 91.1 |
| BB-36 D7-290 | 0.003 | 1,511 / 1,503 / 1,475 | 13 / 1 / 3 | 21 / 1 / 3 | 93.2 / 92.2 / 79.8 |
| BB-72 Archived | 0.003 | 1,032 / 1,030 / 1,025 | 11 / 7 / 17 | 12 / 6 / 4 | 292.3 / 290.7 / 248.4 |

**Fast BP.** A flag means that a competing logical class was found. We compare the decision against an unreviewed decoder on exactly the same fast exits. A rescue turns a wrong decision into a correct one. A harmful change turns a correct decision into a wrong one. Revisions also include wrong-to-wrong changes.

| Version | Flagged errors / flags | Error coverage | Rescues | Harmful / revised | Harm per correct exit | Block failures | Block LER |
|:--|--:|--:|--:|--:|--:|--:|--:|
| v0.5.0 | 216 / 421 | 36.2% | 50 | 68 / 120 (56.7%) | 0.0275% | 5,668 | 1.7297% |
| v0.6.0 | 216 / 421 | 36.2% | 20 | 20 / 40 (50.0%) | 0.0081% | 5,650 | 1.7242% |
| v0.7.0 | 257 / 597 | 43.1% | 39 | 15 / 54 (27.8%) | 0.0061% | 5,497 | 1.6776% |

Of 247,577 fast exits, 596 were wrong before review. The broader search flagged 41 more true errors, but flag precision fell from 51.3% to 43.0%. The decision threshold accepted 54 changes. Of these, 39 helped and 15 hurt (harmful share 27.8%, Wilson 95% CI 17.6–40.9%). v0.5.0 rescued 11 more than v0.7.0 but introduced 53 more errors. On D7-290, both v0.6.0 and v0.7.0 broke even on fast exits.

**Probability check.** On the 597 flagged fast exits, the mean estimated probability of a wrong original decision was 40.9%, compared with 43.0% observed (Brier score 0.205). In the highest risk band, 23 of 27 were wrong. The [reliability analysis](../../results/posterior_v070/reliability.json) excludes exits without a competing class. This small, selected sample cannot establish calibration across all shots.

**Where the overall difference comes from.** Compared with v0.6.0, fast BP accounted for **24** of the **153** fewer failures. Post-processing accounted for **129** across 47,835 post exits. Relative to v0.5.0 the split was 42 and 129. The post-processing result combines class scoring, the triple window and the retry rule. It does not isolate any one of them.

| Comparison | Relative LER reduction | Paired LER change in percentage points (95% CI) | Holm-adjusted p |
|:--|--:|--:|--:|
| v0.7.0 vs v0.5.0 | 3.02% | −0.0522 [−0.0662, −0.0383] | 3.41 × 10⁻¹³ |
| v0.7.0 vs v0.6.0 | 2.71% | −0.0467 [−0.0597, −0.0338] | 1.27 × 10⁻¹² |

We use paired Newcombe intervals and two-sided exact McNemar tests. Holm adjustment covers the two pooled comparisons separately from the ten case-level comparisons. Only BB-36 Archived at p = 0.003 and BB-36 Pilot improved significantly against both references at 0.05. On BB-72, v0.7.0 had five fewer failures than v0.6.0, with no significant difference. The pooled results apply to this fixed mix of cases.

**Timing.** Median decoding time per shot fell by 14.3–15.2% versus v0.5.0 and 13.4–16.0% versus v0.6.0 across the five cases. Each value is the median across eight warm, untraced `decode_batch` calls on an Intel Core i9-14900KF with Windows 11 and eight workers on logical CPUs 0, 2, …, 14. The first batch of each Relay block runs twice, reversing the order on the second pass and rotating the starting version across blocks. The timer excludes sampling, setup, JIT compilation and verification. Timings describe batch throughput on one machine.

## Reproduce and inspect the results

Use `--posterior` to add this preset to a standard optimization run. The defaults are unchanged. To inspect the decision, reuse the inputs from the [Python API example](../api.md).

```python
from getqldpc import CoDesignedQLDPCDecoder, make_posterior_relay_lsd_config

cfg = make_posterior_relay_lsd_config()
decoder = CoDesignedQLDPCDecoder(dem_graph, cfg, seed=707000)
try:
    pred, trace = decoder.decode_batch(dets, workers=8, trace=True)
    print(trace.review_changed, trace.review_withheld)
    print(trace.shot_fast_error_probability[:10])
    print(trace.shot_fast_alternative[:10])
finally:
    decoder.close()
```

`shot_fast_error_probability` sums all alternative classes. `shot_fast_alternative` gives the largest individual alternative. Both are zero when no competing class was scored. In this preset `review_withheld` counts fast alternatives above 0.5 that missed the cutoff. In cell 1, v0.7.0 corrected shot 58750 (alternative probability 0.9597) and harmed shot 19267 (0.7730). Both are included below.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --accuracy --guarded --posterior --workers 8 --output-dir runs/posterior_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/posterior_v070 --workers 8
uv run getqldpc-ablation replay --input-dir results/posterior_v070 --cell 1 --shot 58750
uv run getqldpc-ablation replay --input-dir results/posterior_v070 --cell 1 --shot 19267
uv run getqldpc-ablation plot --input-dir results/posterior_v070
```

## Repeat the experiment in v0.7.0

Use a separate [v0.7.0 · `bfaf27b`](https://github.com/GetlinDu/Getqldpc/tree/bfaf27bd52afd8b659d275985d0e7d8fb9d5f59d) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

For fresh samples, build trusted wheels in separate checkouts of [v0.5.0](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) and [v0.6.0](https://github.com/GetlinDu/Getqldpc/tree/064b0536dd19e212a250aeaafd41eafa90e4c867) with `uv build --wheel`. Place both wheels in the v0.7.0 checkout. The following commands write to a new directory. Sampler output can vary across Stim builds. The [stored shots](../../results/posterior_v070/shots.npz) allow replay without resampling.

```bash
uv run python benchmarks/calibrate_posterior.py --workers 8 --output-dir runs/my_posterior
uv run python benchmarks/compare_posterior.py --v050 getqldpc-0.5.0-py3-none-any.whl --v060 getqldpc-0.6.0-py3-none-any.whl --workers 8 --output-dir runs/my_posterior
uv run python benchmarks/analyze_posterior.py --output-dir runs/my_posterior
```
