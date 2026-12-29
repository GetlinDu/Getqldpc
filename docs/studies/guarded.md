# Fast BP Corrections and Damping in v0.6.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/064b0536dd19e212a250aeaafd41eafa90e4c867)

The new `--guarded` preset made **75% fewer harmful changes** on 327,680 fresh paired shots. It also passed up 43 successful corrections. Block logical failures went from **5,724 (1.7468%) to 5,722 (1.7462%)**. This experiment supports using the guard when avoiding a harmful change matters. It does not establish an overall accuracy gain.

<p align="center">
  <img src="../../results/guarded_v060/comparison.png" alt="Harmful and successful fast BP changes, batch decoding time and paired effect of four-cycle damping on five BB circuits" width="1100" />
</p>

## Which decisions change?

The guarded preset intervenes only when initial BP finishes in fewer than ten iterations and the [v0.5 review](accuracy.md) proposes a logical change. It keeps the same syndrome, BP trajectory, Relay weights and post-processing settings. It can veto an existing proposal. It never adds a new one.

**The decision rule.** The [review code](../../src/getqldpc/bp_review.py) considers both the original hard decision and the leading alternative. For each, pair a fault unique to that decision with a fault shared by both. Look for substitutions of one or two inactive columns that preserve both detector parity and logical bits. These additional representations contribute their relative prior odds to that class. The pair check is skipped above 32 shared faults. The proposed class must outweigh its strongest competitor by a factor **strictly greater than 1.10** after this adjustment. This is a local score. It does not enumerate the full posterior.

**Development data.** We reused the 262,144 shots from the [v0.5 fast BP study](../../results/accuracy_v050/fast_bp.json) for [calibration](../../results/guarded_v060/calibration.json). The original 106 revisions rescued 56 shots and introduced 46 failures. The 1.10 threshold alone gave 27 rescues and 12 harmful changes. Adding the pair check gave 34 and 11. We froze that rule before testing it on new samples.

## Held-out comparison

Each row uses 65,536 shots with projective Z preparation, three rounds of SI1000 noise and depth-7 schedules. Each of four Relay seeds receives four independent 4,096-shot batches. All methods share the same inputs and weights within each block. The [comparison](../../benchmarks/compare_guarded.py) loads v0.5.0 from its wheel. The [report](../../results/guarded_v060/report.json) records versions, seeds, settings, per-batch results and timing samples.

Pairs show **v0.5.0 / v0.6.0**. Changes, harmful changes and rescues refer to fast exits only. Failures and time cover all shots.

| Code and schedule | p | Fast exits | Changes | Harmful | Rescued | All failures | µs per shot |
|:--|--:|--:|--:|--:|--:|--:|--:|
| BB-36 Archived | 0.002 | 58,104 | 8 / 0 | 5 / 0 | 3 / 0 | 310 / 308 | 51.5 / 49.0 |
| BB-36 Archived | 0.003 | 49,538 | 32 / 10 | 17 / 4 | 14 / 5 | 1,345 / 1,341 | 85.1 / 80.5 |
| BB-36 Pilot | 0.003 | 48,875 | 33 / 14 | 14 / 5 | 19 / 9 | 1,508 / 1,509 | 105.4 / 102.5 |
| BB-36 D7-290 | 0.003 | 47,800 | 38 / 10 | 16 / 4 | 22 / 6 | 1,498 / 1,502 | 94.2 / 89.9 |
| BB-72 Archived | 0.003 | 43,088 | 19 / 7 | 8 / 2 | 10 / 5 | 1,063 / 1,062 | 285.2 / 271.8 |
| **Total** | | **247,405** | **130 / 41** | **60 / 15** | **68 / 25** | **5,724 / 5,722** | |

**How to read the counts.** A harmful revision changes a correct fast BP output to a wrong one. A rescue changes a wrong output to the correct one. The denominator for the harmful share includes all revisions, including changes from one wrong output to another. With zero revisions the share is undefined. The [review analysis](../../results/guarded_v060/review.json) also reports the chance of harming an originally correct fast exit, Wilson intervals and a threshold-only control.

Across 246,765 originally correct fast exits, the guard reduced the risk of introducing an error from **0.0243% to 0.0061%**. Among actual revisions, the harmful share fell from **60/130 (46.2%, 95% CI 37.8–54.7%)** to **15/41 (36.6%, 23.6–51.9%)**. These estimates are imprecise. Of 89 withheld decisions, 45 avoided a failure, 43 lost a rescue and one remained wrong. The exact paired test for the net change on fast exits gave p = 0.915. No individual circuit had a significant change in overall block error rate.

**What did the pair check add?** Using only the 1.10 threshold rescued 17 shots and harmed 12. The pair check raised those counts to 25 and 15, leaving 630 fast errors compared with 635 for the threshold alone and 640 before any review.

**Throughput.** Median batch time per shot was 2.7–5.4% lower with v0.6.0 in this run. This small difference may reflect host variability. The [figure](../../results/guarded_v060/comparison.png) shows median microseconds per shot on an Intel Core i9-14900KF running Windows 11 with eight workers on logical CPUs 0, 2, …, 14. Each Relay block first warmed all methods. The first batch then ran twice with the method order reversed on the second pass and the starting position rotated across blocks. Each median covers eight `decode_batch` calls with tracing off. Sampling, decoder setup, compilation and result checks are excluded.

## Does dynamic four-cycle damping help independently?

Keep the guard, 2-sweep window, early handoff, two Relay legs and OSD/LSD settings fixed. Compare v0.6.0 (β = 0.03) against two controls over **all shots**, including cases that never received a pulse.

- **No pulse** sets β to zero. This measures the contribution of the entire damping rule.
- **Mean gain** keeps the rebound trigger and replaces all per-column pulse gains with their graph-wide mean. This isolates the extra contribution of weighting columns by their four-cycle counts. Later triggers can differ because the earlier sweeps change the residual.

**The independent benefit remains uncertain.** Across the five cases, the weighted rule had 24 fewer failures than no pulse and 19 fewer than mean gain. BB-72 had more failures with the weighted rule than with either control. Summing the on-minus-off failure counts across cases for each Relay seed gave −18, −27, −10 and +31. These blocks also use different noise samples. All ten paired intervals include zero and all Holm-adjusted p-values equal 1.

| Code and schedule | p | Weighted failures | No pulse | Mean gain | Δ vs no pulse | Δ vs mean |
|:--|--:|--:|--:|--:|--:|--:|
| BB-36 Archived | 0.002 | 308 | 313 | 307 | −0.008 | +0.002 |
| BB-36 Archived | 0.003 | 1,341 | 1,346 | 1,355 | −0.008 | −0.021 |
| BB-36 Pilot | 0.003 | 1,509 | 1,515 | 1,499 | −0.009 | +0.015 |
| BB-36 D7-290 | 0.003 | 1,502 | 1,520 | 1,532 | −0.027 | −0.046 |
| BB-72 Archived | 0.003 | 1,062 | 1,052 | 1,048 | +0.015 | +0.021 |

Differences are v0.6.0 minus the control, in percentage points. Negative values favor cycle-weighted pulses. The figure uses pointwise 95% paired Newcombe intervals. Exact two-sided McNemar tests use Holm correction across ten damping comparisons. The five comparisons against v0.5.0 form a separate family.

## Reproduce and inspect a decision

Reuse `dem_graph` and `dets` from the [Python API example](../api.md).

```python
from getqldpc import CoDesignedQLDPCDecoder, make_guarded_relay_lsd_config

cfg = make_guarded_relay_lsd_config()
decoder = CoDesignedQLDPCDecoder(dem_graph, cfg, seed=604000)
try:
    pred, trace = decoder.decode_batch(dets, workers=8, trace=True)
    print(trace.review_changed, trace.review_withheld)
    print(trace.shot_fast_review_ratio[:10])
finally:
    decoder.close()
```

A zero ratio indicates no fast proposal. A positive score at or below the cutoff means the guard kept the original decision. `fast_review_ratio=1.0` restores the original v0.5 policy, including its tie handling. The standard CLI keeps the previous optimizer and adds this preset with `--guarded`.

The [shot archive](../../results/guarded_v060/shots.npz) stores detector events, logical outcomes, predictions and traces. In cell 1 the guard prevented an error on shot 13802 (ratio 1.0738) and missed a rescue on shot 2064 (ratio 1.0820). Both fell just below the same cutoff. The replay commands below check all recorded failures and then inspect these two decisions.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_36 --accuracy --guarded --workers 8 --output-dir runs/guarded_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/guarded_v060 --workers 8
uv run getqldpc-ablation replay --input-dir results/guarded_v060 --cell 1 --shot 13802
uv run getqldpc-ablation replay --input-dir results/guarded_v060 --cell 1 --shot 2064
uv run getqldpc-ablation plot --input-dir results/guarded_v060
```

## Repeat the experiment in v0.6.0

Use a separate [v0.6.0 · `064b053`](https://github.com/GetlinDu/Getqldpc/tree/064b0536dd19e212a250aeaafd41eafa90e4c867) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

For a new comparison, build a trusted wheel from the [v0.5.0 source](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) with `uv build --wheel` in a separate checkout. Put that wheel in the v0.6.0 project root. The following commands write to a fresh directory. New samples and timings may vary by environment.

```bash
uv run python benchmarks/calibrate_guarded.py --workers 8 --output-dir runs/my_guarded
uv run python benchmarks/compare_guarded.py --v050 getqldpc-0.5.0-py3-none-any.whl --workers 8 --output-dir runs/my_guarded
uv run python benchmarks/analyze_guarded.py --output-dir runs/my_guarded
```
