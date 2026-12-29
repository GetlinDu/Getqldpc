# Cross-Size Risk and Fixed-Budget Search in v0.9.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570)

<p align="center">
  <img src="../../results/transfer_v090/comparison.png" alt="BB code error curves, finite-size crossings, effective distance estimates and matched timing changes from v0.8 to v0.9" width="1150" />
</p>

## Paired comparison with v0.8.0

The [SI1000 sweep](../../benchmarks/compare_transfer.py) uses 4,096 shots per setting, with the archived depth-7 schedule, projective Z preparation and three syndrome rounds. BB-36, BB-90 and BB-144 each cover physical error rates of 0.20%, 0.28%, 0.34%, 0.40%, 0.50%, 0.65%, 0.80% and 1.00%. BB-72 contributes a single check at 0.30%. We ran the [v0.8.0 wheel](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) and the new preset on the same shots, using two Relay seeds per setting and four independent 512-shot batches per seed. The [report](../../results/transfer_v090/report.json) records the wheel digest, configurations, seeds and timings.

| Code | Shots | Failures v0.8 → v0.9 | Rescued / introduced | µs per shot v0.8 → v0.9 |
|:--|--:|--:|--:|--:|
| BB-36 | 32,768 | 6,256 → 6,217 | 258 / 219 | 135.5 → 110.3 |
| BB-72 | 4,096 | 69 → 66 | 5 / 2 | 230.7 → 182.0 |
| BB-90 | 32,768 | 7,592 → 7,522 | 272 / 202 | 517.7 → 421.1 |
| BB-144 | 32,768 | 8,368 → 8,327 | 320 / 279 | 980.2 → 743.5 |
| **All** | **102,400** | **22,285 → 22,132** | **855 / 702** | **531.9 → 415.3** |

**Accuracy depends on the noise range.** For this mix of rates, block LER fell from 21.7627% to 21.6133%, a **0.69% relative reduction**. The paired difference was −0.1494 percentage points (Newcombe 95% CI −0.2250 to −0.0739, two-sided exact McNemar p = 0.000116). No individual setting reached 0.05 after Holm adjustment across 25 tests. The three swept codes had **five more** failures at or below 0.40% (748 → 753, p = 0.733) and **155 fewer** above 0.40% (21,468 → 21,313). The BB-72 check accounted for the other three rescues. All net gains came from post-processing. Fast BP decisions were identical. The high aggregate LER reflects the deliberate inclusion of rates above the observed crossings.

**Speed.** Each timed batch ran in both version orders, alternating the starting version between Relay seeds. Each setting uses the median of four warm, untraced 512-shot calls to `decode_batch`. The table averages those medians by shot count. v0.9.0 used **21.9% less time overall**, with reductions of 13.2–26.7% across the 25 settings. This measures throughput on an Intel Core i9-14900KF with eight workers on logical CPUs 0, 2, …, 14. It excludes sampling, graph construction, basis selection, JIT compilation and verification. Serial BP now updates its two minima with min/max operations while retaining the first index on ties.

## Finite-size crossings and effective distance

All three pairs reversed their block-LER ordering between **0.50% and 0.65%**. The [analysis](../../src/getqldpc/scaling.py) linearly interpolates the difference in block LER against log physical error rate within a unique sign-changing bracket. It flags ambiguity when the pointwise Wilson intervals overlap at a bracket endpoint.

| Pair | Crossing v0.8 | Crossing v0.9 | Paired bootstrap range for the change, percentage points |
|:--|--:|--:|--:|
| BB-36 / BB-90 | 0.560% | 0.569% | [−0.00004, +0.02153] |
| BB-36 / BB-144 | 0.553% | 0.557% | [−0.00101, +0.00979] |
| BB-90 / BB-144 | 0.543% | 0.542% (uncertain) | [−0.01433, +0.01146] |

For each cell, 5,000 paired bootstrap draws resample the four joint failure outcomes. The table shows the 2.5th and 97.5th percentiles of the crossing shift among draws that retained both crossings in the measured bracket (4,999, 5,000 and 4,990 draws respectively). **All ranges include zero.** The finite-size crossings describe this schedule, these code sizes and a fixed round count. They cannot establish an asymptotic threshold or an increase in threshold.

We fit $P_{\mathrm{block}}=A p^s$ by binomial maximum likelihood on the four points through 0.40%, including zero failures. We report $d_{\mathrm{eff}}=2s$ for the even-distance presets, with 95% profile-likelihood intervals.

| Code | v0.8 estimate | v0.9 estimate |
|:--|--:|--:|
| BB-36 | 7.45 [6.41, 8.54] | 7.19 [6.17, 8.27] |
| BB-90 | 10.58 [8.57, 12.79] | 10.67 [8.64, 12.91] |
| BB-144 | 14.44 [11.27, 18.06] | 13.27 [10.40, 16.52] |

These are finite-window slope estimates and can exceed the nominal code distance. BB-144 had zero failures at 0.20% in both versions. Its interval is wide. The data provide no clear evidence of an effective-distance gain.

## Transfer of risk estimates

The [training script](../../benchmarks/calibrate_transfer.py) generated 61,440 independent SI1000 shots on BB-36, BB-72 and BB-90 at five rates (0.25%, 0.40%, 0.60%, 0.80%, 1.00%). The [frozen logistic fit](../../results/transfer_v090/calibration.json) used the 32,131 solved initial lists. Its features are the log odds of the initial list's error mass, standardized cost, log detector count relative to 108, log expected cost per detector, and active detector count divided by the square root of detector count. We chose the search rule on separate development shots and held **BB-144 out of fitting and strategy selection**. The calibration and comparison use disjoint sampler and Relay seeds.

The [diagnostics](../../results/transfer_v090/diagnostics.json) score both versions against the same initial logical decision, before changing candidates. Brier score is the mean squared probability error. Expected calibration error (ECE) is the count-weighted mean absolute gap between predicted and observed error rates across ten equal-width probability bins.

- Across 42,236 solved first lists, Brier score fell from **0.20876 to 0.08191** and ECE from **21.03% to 4.65%**.
- On BB-144, Brier score improved from 0.04647 to 0.04111, but ECE rose from 3.46% to 9.17%. The model predicted 14.11% mean risk against 4.94% observed. On the single BB-72 setting, both scores worsened. The new risk estimate can overstate uncertainty on an unseen code size.
- Neither score includes the 13,232 infeasible first lists. Those shots contributed 534 rescues and 437 new errors relative to v0.8.0.

<p align="center">
  <img src="../../results/transfer_v090/diagnostics.png" alt="First-list probability scores and block failures under three rankings with equal per-shot OSD assignment counts" width="1150" />
</p>

## Equal-budget candidate search

The [transfer preset](../../src/getqldpc/transfer.py) keeps the initial 256-column list. It expands when that list cannot explain the syndrome, its estimated error risk reaches 0.35, or its cost exceeds 1.5 times the expected prior cost. The expanded set includes a cheap full-rank column basis of the detector matrix to preserve the span of every valid syndrome. With $m$ detector rows, the default width is $\max(384,m+96)$ plus $2m$ if the initial list was infeasible, capped at the number of faults. All strategies fill remaining positions by the same BP-plus-prior score.

The [budget comparison](../../benchmarks/compare_budget.py) changes only pivot and free-column order within that set. With $f$ free columns, the zero, single, pair and triple assignments total

$$
1+\min(f,240)+\binom{\min(f,80)}{2}+\binom{\min(f,32)}{3}.
$$

We verified equal counts on **every shot**, for a total of **244,426,579** assignments per strategy across **29,357** expansions. This fixes the candidate budget before weight pruning. Actual CPU time can vary with elimination and pruning. The version timing comparison in the [paired sweep](#paired-comparison-with-v080) is a separate experiment.

| Ranking | Expansion score | Block failures | Difference vs balanced |
|:--|:--|--:|--:|
| `bp` | BP posterior | 22,329 | +197 |
| `balanced` | BP if the initial list solved, prior-heavy otherwise | 22,132 | 0 |
| `prior` | BP posterior plus three times the prior LLR | 22,122 | −10 |

The preset keeps the cheaper representative of the two lists. The [matched outcomes](../../results/transfer_v090/budget.json) favor the balanced rule over pure BP (exact paired p = 5.55 × 10⁻¹¹). Fixed prior-heavy ranking had the lowest count overall, with a small difference from balanced (p = 0.725). We retained the preset selected before the test. The version comparison combines risk calibration, list construction and ranking, so it cannot isolate the effect of calibration alone.

## Reproduce and inspect

Use `--transfer` to add the preset to a normal run or call `make_transfer_relay_lsd_config(strategy="balanced")`. Existing presets remain available. With `trace=True`, `shot_probe_risk` records the risk of the original OSD solution (−1 if unavailable) and `shot_budget_slots` gives the per-shot assignment count on the expanded list. The [paired shots](../../results/transfer_v090/shots.npz) and [alternative predictions](../../results/transfer_v090/budget.npz) are archived. In BB-144 at 0.65% (cell 21), shot 6 was rescued and shot 46 was harmed.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --calibrated --transfer --workers 8 --output-dir runs/transfer_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/transfer_v090 --workers 8 --all-shots
uv run getqldpc-ablation replay --input-dir results/transfer_v090 --cell 21 --shot 6
uv run getqldpc-ablation replay --input-dir results/transfer_v090 --cell 21 --shot 46
uv run getqldpc-ablation plot --input-dir results/transfer_v090
```

## Repeat the experiment in v0.9.0

Use a separate [v0.9.0 · `0c46cc9`](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

To repeat the experiment, build a trusted wheel with `uv build --wheel` in a separate [v0.8.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) and copy it here. The first command reproduces the coefficients for inspection. The decoder uses the frozen values in the package. Stim samples may differ across builds.

```bash
uv run python benchmarks/calibrate_transfer.py --workers 8 --output-dir runs/my_transfer
uv run python benchmarks/compare_transfer.py --v080 getqldpc-0.8.0-py3-none-any.whl --workers 8 --output-dir runs/my_transfer
uv run python benchmarks/analyze_transfer.py --output-dir runs/my_transfer
uv run python benchmarks/compare_budget.py --workers 8 --output-dir runs/my_transfer
uv run getqldpc-ablation plot --output-dir runs/my_transfer
```
