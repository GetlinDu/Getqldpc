# Calibrated Decoding in v0.8.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8)

<p align="center">
  <img src="../../results/calibrated_v080/comparison.png" alt="Paired block logical error rates, 95% intervals for changes and decoding times across eight BB code and noise settings" width="1150" />
</p>

## What changes a decision

A list can assign nearly all its mass to one logical class and still miss a cheaper explanation outside the list. v0.8.0 estimates the probability that the current class is wrong **before** changing the decision. The [fit](../../benchmarks/calibrate_risk.py) uses only the [v0.7.0 archive](../../results/posterior_v070) of BB-36 and BB-72 under SI1000. We froze the [coefficients](../../results/calibrated_v080/calibration.json) and the 0.12 expansion cutoff before the comparison. The decoder needs only the syndrome, graph and BP state at inference time.

- **Fast BP.** On 597 exits with a competing class, we fit an inverse temperature of 0.732309. For BP error mass $r$, [the review](../../src/getqldpc/posterior.py) uses $\sigma(0.732309\,\mathrm{logit}(r))$, preserving relative weights among alternatives. A change still requires one alternative above 0.54.
- **First OSD list.** On 47,579 solved lists, we fit $q=\sigma(-1.387942+0.249340\,\mathrm{logit}(1-P_{\max})+1.103424z)$. Here $P_{\max}$ is the winning class mass on the initial list. The representative's prior cost is standardized as $z=(C-\sum_j p_j c_j)/\sqrt{\sum_j p_j(1-p_j)c_j^2}$ using the independent DEM priors $p_j$ and costs from [the posterior study](posterior.md). Both fits clip logit inputs to $[10^{-6},1-10^{-6}]$.
- **[Candidate expansion](../../src/getqldpc/adaptive_list.py).** Start with 256 columns. Expand once if the syndrome is unreachable, $q\geq0.12$, or the representative costs more than 1.5 times the expected prior cost. The new limit is the larger of 384 and the detector count plus 96, capped at the fault count. Pair and triple windows grow from 64 and 20 to 80 and 32. Expensive cases also get the prior-heavy ranking from v0.7.0. Keep the lowest-cost representative among list winners without pooling overlapping lists. Unresolved shots fall back to LSD. With more than 64 observables the decoder uses the previous minimum-cost OSD path.
- **Runtime.** Serial BP clips magnitudes while preserving signs. The [OSD kernel](../../src/getqldpc/posterior_osd.py) skips patterns whose weight is below $e^{-40}$ times the best weight seen. It uses a lower bound on pivot cost to avoid scanning uncompetitive patterns. When all prior costs are equal and positive, it looks up cost by Hamming weight and precomputes each free column's logical effect.

## Transfer across codes and noise models

The [paired comparison](../../benchmarks/compare_calibrated.py) runs the actual v0.7.0 wheel and v0.8.0 on identical detector events and Relay weights. All eight cases use projective Z preparation, three rounds and the archived depth-7 schedule. Each case uses four Relay seeds, with independent Stim batches of 1,024 shots. Sampler and Relay seeds are disjoint from the fit. BB-90 and BB-144 are unseen code sizes. Uniform, phenomenological and code-capacity noise are unseen models. In the latter two models, data depolarization occurs every round with measurement noise or once with perfect measurements, respectively. Compare versions **within a row** because the physical rates have different meanings across models.

| Code and noise | p | Shots | Failures v0.7 → v0.8 | Rescued / introduced | Holm p | µs per shot v0.7 → v0.8 |
|:--|--:|--:|--:|--:|--:|--:|
| BB-36 SI1000 | .003 | 32,768 | 658 → 637 | 32 / 11 | **.0131** | 83.1 → 73.5 |
| BB-72 SI1000 | .003 | 16,384 | 263 → 261 | 4 / 2 | .688 | 271.4 → 199.9 |
| BB-90 SI1000 | .004 | 16,384 | 493 → 478 | 28 / 13 | .138 | 547.9 → 408.3 |
| BB-144 SI1000 | .004 | 16,384 | 259 → 253 | 10 / 4 | .375 | 1,186.6 → 854.4 |
| BB-72 uniform | .003 | 16,384 | 105 → 100 | 5 / 0 | .250 | 251.7 → 185.2 |
| BB-144 uniform | .004 | 16,384 | 131 → 126 | 6 / 1 | .375 | 1,088.6 → 771.1 |
| BB-144 phenomenological | .04 | 16,384 | 461 → 442 | 27 / 8 | **.0131** | 119.5 → 121.1 |
| BB-144 code capacity | .09 | 16,384 | 1,362 → 1,340 | 23 / 1 | **.000024** | 35.6 → 37.1 |

**Accuracy.** In this fixed mix of 147,456 shots, v0.8.0 corrected 135 failures and introduced 40 compared with v0.7.0. Block LER fell from **2.5309% to 2.4665%** (3,732 → 3,637 failures, **2.55% relative reduction**). The paired difference was −0.0644 percentage points (Newcombe 95% CI −0.0824 to −0.0468). BB-144 accounted for 52 of the 95 fewer failures, with 2,213 → 2,161 across its four models. The pooled results depend on this mix of codes and noise rates.

All eight point estimates favored v0.8.0. Only **BB-36 SI1000, BB-144 phenomenological and BB-144 code capacity** reached 0.05 after Holm correction of the eight two-sided exact McNemar tests. The BB-144 circuit-level results show a clear timing gain with limited evidence for an accuracy gain. This experiment covers one schedule, one basis and a single rate per case.

**Speed.** The shot-weighted mean of per-case medians fell from **407.5 to 302.7 µs** (−25.7%). Each of the six circuit-level cases took 11.6–29.2% less time. BB-144 took 1.4% longer under phenomenological noise and 4.1% longer under code-capacity noise. In the latter case the graph has only 144 fault columns, so expansion widens the search on an already complete column set. After adding the equal-prior shortcut, we reran all eight cases and checked that every archived prediction and risk estimate was byte-identical. All timings shown here come from that final run.

**Timing.** The [report](../../results/calibrated_v080/report.json) records wheel hash, software versions, seeds, settings and all eight timings per row. Each measurement is a warm, untraced `decode_batch` call on the first 1,024 shots of a Relay block, run in both orders. We report the median wall time divided by batch size. This measures throughput on one Intel Core i9-14900KF with eight workers pinned as a group to logical CPUs 0, 2, …, 14. Sampling, graph setup, compilation and checks are excluded.

## Calibration and expansion checks

The [held-out diagnostics](../../results/calibrated_v080/diagnostics.json) compare each risk estimate with the **original** decision's error indicator. Lower Brier scores and natural-log losses are better. Log loss floors the probability of the observed outcome at $10^{-15}$. Each row covers only the cases for which an estimate exists.

| Pre-decision group | Scored | Wrong | Brier raw → calibrated | Log loss raw → calibrated |
|:--|--:|--:|--:|--:|
| Fast BP with a competitor | 131 | 53 | 0.18054 → 0.17904 | 0.52858 → 0.52279 |
| Solved first OSD list | 45,129 | 2,054 | 0.03092 → 0.02374 | 0.41008 → 0.08790 |

First-list Brier score improved in seven cases. On BB-144 uniform it worsened from 0.00031 to 0.00105. No fast BP exit on BB-90 or BB-144 produced a competing class, so fast BP calibration remains unverified at those sizes. Across 84,212 fast exits, v0.8.0 missed one correction that v0.7.0 made. On BB-72 SI1000 (cell 1, shot 2053) the best alternative dropped from 0.5532 to 0.5390, just below the 0.54 cutoff.

**Where the 95 fewer errors came from.** Post-processing accounted for 96 fewer failures, offset by that one fast BP miss. Only **7,896** lists expanded (5.35% of all shots, 16.81% of post-processing exits). Compared with v0.7.0, 1,855 initially infeasible lists yielded 40 rescues and 18 new errors. The other 6,041 expansions yielded 95 rescues and 21 new errors.

**Isolated cutoff check.** We [replayed](../../benchmarks/ablate_expansion.py) the affected shots with the cutoff raised to 1, retaining expansion for infeasible and high-cost lists. Relative to this control, the 0.12 cutoff triggered [974 extra searches](../../results/calibrated_v080/expansion.json), rescuing 25 failures and introducing five. BB-144 phenomenological noise accounted for 16 of those 20 net rescues. This check measures the value of additional risk-triggered searches. It does not compare different scoring rules at equal compute.

## Reproduce and inspect

Pass `--calibrated` or use `make_calibrated_relay_lsd_config()`. The default pipeline is unchanged. Setting `expansion_threshold=0.` keeps calibration and disables expansion. With `trace=True`, `shot_expanded` marks a wider search. `shot_probe_raw_risk` and `shot_probe_risk` score the first OSD list and use −1 for unavailable estimates. `shot_probe_label` packs the pre-decision logical bits with observable 0 in the low bit for scored fast BP or OSD cases up to 64 observables.

In the BB-144 SI1000 case (cell 3), the initial OSD list reported zero error mass on shots 1760 and 4333. Calibration raised their risks to 0.333 and 0.293. Expansion fixed the first and introduced an error on the second. Both can be inspected with the commands below.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --posterior --calibrated --workers 8 --output-dir runs/calibration_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/calibrated_v080 --workers 8
uv run getqldpc-ablation replay --input-dir results/calibrated_v080 --cell 3 --shot 1760
uv run getqldpc-ablation replay --input-dir results/calibrated_v080 --cell 3 --shot 4333
uv run getqldpc-ablation plot --input-dir results/calibrated_v080
```

## Repeat the experiment in v0.8.0

Use a separate [v0.8.0 · `3a72ffe`](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

Use the [archived shots](../../results/calibrated_v080/shots.npz) for exact input replay. For a fresh run, build the wheel with `uv build --wheel` in a separate [v0.7.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/bfaf27bd52afd8b659d275985d0e7d8fb9d5f59d) and copy it to this checkout. The first command reproduces the fit for inspection. The comparison uses the coefficients frozen in the package. Stim sampling can vary across builds.

```bash
uv run python benchmarks/calibrate_risk.py --workers 8 --output-dir runs/my_calibrated
uv run python benchmarks/compare_calibrated.py --v070 getqldpc-0.7.0-py3-none-any.whl --workers 8 --output-dir runs/my_calibrated
uv run python benchmarks/analyze_calibrated.py --output-dir runs/my_calibrated
uv run python benchmarks/ablate_expansion.py --workers 8 --output-dir runs/my_calibrated
```
