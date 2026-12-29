# Low-Noise Memory Decoding in v1.0.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/eba685e51cdea2055fcde08ded80fc1712b10ed5)

<p align="center">
  <img src="../../results/memory_v100/comparison.png" alt="Paired logical block errors and decoding times for four BB codes with three rounds and with rounds equal to distance" width="1150" />
</p>

## What changed at low noise?

The [paired study](../../benchmarks/compare_memory.py) compares v0.9.0 Transfer Relay-LSD from the original wheel with v1.0.0 Memory Relay-LSD. Each pair uses the same detector record, logical observables and Relay seed. All 20 settings use the archived depth-7 schedule, projective Z preparation and SI1000 circuit noise. One failure means at least one logical bit was wrong after decoding the **entire syndrome history**. We decode once at the end of the window. The results measure block error over that window and do not estimate a per-round failure probability.

| Syndrome rounds | Physical error rate | Paired shots | Failures v0.9 → v1.0 | Rescued / new | Block LER v0.9 → v1.0 | µs/shot v0.9 → v1.0 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.20% | 32,768 | 58 → 55 | 4 / 1 | 0.177% → 0.168% | 153.7 → 147.8 |
| 3 | 0.30% | 32,768 | 342 → 330 | 14 / 2 | 1.044% → 1.007% | 250.7 → 241.4 |
| 3 | 0.40% | 32,768 | 1,323 → 1,272 | 80 / 29 | 4.037% → 3.882% | 366.4 → 356.1 |
| Distance | 0.20% | 16,384 | 56 → 53 | 3 / 0 | 0.342% → 0.323% | 871.2 → 837.2 |
| Distance | 0.30% | 16,384 | 375 → 359 | 24 / 8 | 2.289% → 2.191% | 1,553.4 → 1,510.6 |
| **All settings** | | **131,072** | **2,154 → 2,069** | **125 / 40** | **1.643% → 1.579%** | **495.7 → 479.8** |

The aggregate relative reduction in block LER was **3.95%**. The absolute change was −0.0648 percentage points (paired 95% CI −0.0845 to −0.0456, two-sided exact McNemar p = 2.20 × 10⁻¹¹). At the lowest physical error rate, 0.20%, there were only eight discordant pairs across both round counts, seven rescues and one new failure (p = 0.0703). The primary study alone was inconclusive at this rate. Fourteen settings had fewer failures and six tied. No individual setting reached 5% significance after Holm correction across the 20 comparisons. The pooled results describe this mixture of codes and rates.

**Independent check at 0.20%.** After seeing the sparse counts, we repeated only the three-round experiment with unchanged settings, eight fresh Relay seeds and 65,536 fresh shots per code. In these [262,144 additional pairs](../../results/memory_v100/low/report.json), failures fell from **516 to 504** (0.1968% → 0.1923%, 15 rescues and 3 new failures, paired p = 0.00754). This is a **2.33% relative reduction**. BB-36 accounted for nine of the twelve net rescues and was the only code to pass Holm correction across the four replication tests (adjusted p = 0.0469). BB-144 tied at 14 failures. The [replication figure](../../results/memory_v100/low/comparison.png) and [shots](../../results/memory_v100/low/shots.npz) are separate from the primary results. Background validation ran during this check, so we use the primary experiment for timing comparisons.

## What happens when the number of rounds grows with distance?

The fixed experiment used 8,192 shots per code and noise setting. The second experiment used 4,096 fresh shots per setting, with the round count equal to the nominal distance. The table gives **whole-window failure counts** for that second experiment.

| Code | Rounds | Detectors | Failures at 0.20% v0.9 → v1.0 | Failures at 0.30% v0.9 → v1.0 | µs/shot across both rates v0.9 → v1.0 |
|---|---:|---:|---:|---:|---:|
| BB-36 | 6 | 216 | 30 → 30 | 166 → 159 | 169.1 → 171.0 |
| BB-72 | 6 | 432 | 17 → 17 | 115 → 114 | 413.4 → 411.3 |
| BB-90 | 10 | 900 | 9 → 6 | 62 → 56 | 1,154.0 → 1,122.4 |
| BB-144 | 12 | 1,728 | 0 → 0 | 32 → 30 | 3,112.5 → 2,990.9 |

With rounds equal to distance, failures fell from **431 to 412** (27 rescues and 8 new failures, paired p = 0.00188). Both decoders saw zero failures on BB-144 at 0.20% over 4,096 shots. The Wilson 95% upper limit is 0.094%. A separate comparison at fixed three rounds gave **1,723 to 1,657** failures. The two experiments use different rate mixtures and independent shots. Compare versions within each row. These data alone cannot establish a threshold or isolate a distance effect.

**Timing.** The [report](../../results/memory_v100/report.json) records the wheel digest, seeds, per-setting configurations and four timings per version per setting. Each version decoded the first 512-shot batch for each of two Relay seeds twice in opposite version orders after warm-up. We averaged per-setting medians by shot count. Measurements used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF and exclude sampling, graph construction, compilation, tracing and verification. Weighted time fell 3.29% at three rounds and 3.16% with rounds equal to distance. Four settings were slower, most visibly BB-36 at three rounds and 0.40% (+8.2%). The implementation defers BP magnitude clipping to the two row minima and skips empty row groups during sparse GF(2) elimination.

## BB-144 risk and candidate search

The [calibration script](../../benchmarks/calibrate_memory.py) uses the archived 102,400 v0.9 shots plus 20,480 new training shots at 0.25% and 0.35%. The [frozen fits](../../results/memory_v100/calibration.json) use 50,322 solved initial lists grouped by nominal distance 6, 10 and 12. Features are the log odds of the v0.9 and raw risks, log expected fault count per detector and log detector count relative to 108. **BB-144 participates in training.** The evaluation uses independent sampler and Relay seeds on these same code families. The added 12-round training records contained zero errors among 2,510 solved BB-144 lists.

<p align="center">
  <img src="../../results/memory_v100/risk.png" alt="BB-144 mean predicted probability of a wrong first-list class against observed frequencies and Wilson intervals across three and twelve rounds" width="1150" />
</p>

The [diagnostics](../../results/memory_v100/diagnostics.json) compare both probability estimates against the same **initial OSD decision before expansion**. Among 14,930 solved BB-144 probes, 13 had the wrong logical class (0.087%, Wilson 95% CI 0.051%–0.149%). Mean predicted risk fell from **3.821% to 0.052%**, leaving a small underestimate. The Brier score fell from 0.007949 to 0.000723. Across all four codes, Brier fell from 0.029443 to 0.023054 on 38,075 matched probes. These conditional probabilities differ from the final block LER, which covers every shot.

The [decoder](../../src/getqldpc/transfer.py) expands the 256-column list when it is infeasible, when the fitted risk reaches 0.05 or when the solution costs more than 1.5 times the expected prior cost. It reuses the same expanded matrix for up to two additional rankings. Solved probes can trigger a retry at fitted risk 0.15 or raw risk 0.05, and a second at fitted risk 0.35. For infeasible probes, a cheap recovery after the first retry ends the search. Each list votes by logical class. A new representative replaces the current one only at strictly lower prior cost. Overlapping lists never have their probability masses summed.

Both versions expanded the list on 2,863 shots where v1.0 also retried the ranking. These accounted for 90 rescues and 29 new failures. A further 2,479 newly expanded shots contributed 35 rescues and 11 new failures. The 182 skipped expansions produced no changes in failure status. All changes came during post-processing. The total nominal assignment count on expanded lists rose from 46,285,521 to 112,712,674 before pruning. This version comparison combines the new risk model, search policy and faster kernels. It does not isolate calibration as the cause of the LER improvement.

## Reproduce the comparison

Select `--memory` to add the preset to a new co-design run. The command-line interface reads the code's nominal distance. Set the round count independently. In Python use `make_memory_relay_lsd_config(distance=code.nominal_distance)`. With `trace=True`, `shot_probe_risk` contains the score before expansion (−1 when unavailable), `shot_memory_retries` counts extra rankings and `shot_budget_slots` sums nominal assignments over the expanded rankings.

```bash
# Optional full co-design run with fresh sampling, independent of the archive.
uv run getqldpc --code bb_144 --rounds 12 --transfer --memory --workers 8 --p-values 0.002 0.003 --output-dir runs/memory_codesign

# Use the archived records in the current checkout.
uv run getqldpc-ablation replay --input-dir results/memory_v100 --workers 8 --all-shots
uv run getqldpc-ablation replay --input-dir results/memory_v100 --cell 19 --shot 831
uv run getqldpc-ablation replay --input-dir results/memory_v100 --cell 19 --shot 1709
uv run getqldpc-ablation plot --input-dir results/memory_v100
```

In BB-144 at 12 rounds and 0.30% (cell 19), shot 831 was rescued and shot 1709 was a new failure. Both used two retries. Replay uses the [recorded detector and observable data](../../results/memory_v100/shots.npz) and the configuration, round count and Relay seeds of each setting.

## Repeat the experiment in v1.0.0

Use a separate [v1.0.0 · `eba685e`](https://github.com/GetlinDu/Getqldpc/tree/eba685e51cdea2055fcde08ded80fc1712b10ed5) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

To repeat the simulation, build a trusted wheel with `uv build --wheel` in a separate [v0.9.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) and copy the wheel here. The first command refits the model for inspection. The decoder uses the frozen coefficients in the package. Sampling and timing can vary with the build and hardware.

```bash
uv run python benchmarks/calibrate_memory.py --workers 8 --output-dir runs/my_memory
uv run python benchmarks/compare_memory.py --v090 getqldpc-0.9.0-py3-none-any.whl --workers 8 --output-dir runs/my_memory
uv run python benchmarks/analyze_memory.py --output-dir runs/my_memory
uv run getqldpc-ablation plot --output-dir runs/my_memory
uv run python benchmarks/compare_memory.py --v090 getqldpc-0.9.0-py3-none-any.whl --workers 8 --replicate-low --output-dir runs/my_memory
uv run getqldpc-ablation replay --output-dir runs/my_memory/low --workers 8 --all-shots
```
