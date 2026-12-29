# Four-Cycle Damping in v0.3.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/26b8952d2e107914b41ff10bb1cc291993c3246b)

**Does the four-cycle penalty improve Relay-LSD?** Across eight BB-36 schedules and two noise levels, none of the 16 paired comparisons showed a significant reduction in block logical error rate (LER) after Holm correction. At `p = 0.003`, two schedules showed significant increases. Mean BP iterations rose on all 16 cells. Keep zero damping in the validation grid and evaluate each schedule on held-out samples.

<p align="center">
  <img src="../../results/ablation_v030/comparison.png" alt="BB-36 block error rates for eight schedules and six decoders, with paired intervals for the effect of four-cycle damping" width="1050" />
</p>

## Crossed experiment

The [BB-36 comparison figure](../../results/ablation_v030/comparison.png) shows a complete matrix of 96 settings. The baseline has 12 CNOT layers. The seven depth-7 schedules include the [archived BB-36 order](../../results/decoder_v020.json), the earlier pilot control (pool index 8015) and five additional orders drawn without replacement from the 8,496 legal schedules. The `D7-` suffix is a zero-based pool index. The study fixes schedules and decoder parameters before sampling.

All six methods within a cell share the same 8,192 shots from four fresh Stim seeds. Different schedule and noise cells use independent samples. The workload uses SI1000 noise, Z-basis projective preparation and three rounds. Each trial counts a block failure if any logical bit differs from Stim's observables.

| Method | What varies |
| --- | --- |
| BP-OSD / BP-LSD | Existing flooding baselines with global OSD (order 10) or local LSD (order 8). Several settings differ between these pipelines. |
| Off / C₄ | Identical serial Relay-LSD settings and Relay weights. Only four-cycle damping changes from 0 to 0.12. NMS gain is 0.85, BP damping is 0.20 and there are four Relay legs. |
| Mean | Every fault column receives the arithmetic mean of the C₄ gains. |
| Shuffle | Permute the C₄ gains within groups of equal column degree and prior LLR quartile. This preserves the gain distribution within each group. |

| BB-36 at `p = 0.003` | Off failures | C₄ failures | C₄ − Off, percentage points (95% CI) | Holm p | Mean iterations, Off → C₄ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived D7 | 204 | 230 | +0.317 [0.019, 0.621] | 0.480 | 12.32 → 17.90 |
| Pilot D7 | 253 | 311 | +0.708 [0.347, 1.076] | 0.00223 | 14.21 → 19.73 |
| D7-290 | 186 | 250 | +0.781 [0.469, 1.104] | 0.000019 | 13.71 → 17.67 |

**Statistical scope.** The [full report](../../results/ablation_v030/report.json) gives Wilson intervals for individual LERs and pointwise Newcombe method 10 intervals for paired differences. Exact two-sided McNemar tests compare discordant failures. On Pilot D7, 143 shots failed only with C₄ and 85 only with Off. Holm correction covers the 16 primary comparisons together. A separate family covers the 32 comparisons of C₄ against Mean and Shuffle. None of those 32 passed the 0.05 threshold. The pointwise intervals can exclude zero even when a corrected test is inconclusive. Lack of significance does not establish equivalence.

An exploratory inverse-variance Cochran Q test compares the damping effects across the seven depth-7 schedules. Adjusting across both noise levels gives p = 0.291 at `p = 0.002` and p = 0.04998 at `p = 0.003`. The second result is borderline. The code skips this approximation if any schedule has fewer than ten discordant shots in either direction. Inference is conditional on the fixed Relay weights and the single stratified permutation.

**Relay seed check.** The pilot's apparent benefit on order 8015 did not repeat. Holding the new shots fixed, [reusing the three earlier Relay seeds](../../results/ablation_v030/relay_seeds.json) gave 23, 43 and 50 more failures with C₄. On the archived order the differences were +21, −5 and +22. These repeated decodes reuse inputs and do not add independent shots.

## Transfer to BB-72

A separate [BB-72 run](../../results/ablation_v030/bb72/report.json) used the same three fixed orders with 4,096 shots each at `p = 0.003`. Damping increased LER on the archived and pilot orders by 0.708 and 0.610 percentage points, respectively. Holm-adjusted p-values across these three tests were 0.000245 and 0.00525. This check covers one noise level and one basis.

<p align="center">
  <img src="../../results/ablation_v030/bb72/comparison.png" alt="BB-72 transfer check on the baseline, archived and pilot schedules" width="1000" />
</p>

## Replay and reproduction

The [BB-36 archive](../../results/ablation_v030/shots.npz) and [BB-72 archive](../../results/ablation_v030/bb72/shots.npz) contain the bit-packed detector inputs, true observables and predictions, plus each exit stage, BP iteration count and maximum cluster size. Replay checks the archive checksum, rebuilds the graph and re-decodes the recorded inputs without resampling. The full failure replay verified **36,032 BB-36 and 4,922 BB-72 decoder failures**. Multiple methods can fail on the same shot.

For BB-36 C₄, 191 failures exited after initial BP, 325 after Relay and 2,667 after post-processing. This breakdown describes where difficult cases ended. It does not attribute the errors to that stage.

```bash
# Re-decode all recorded failures. Add --all-shots to include successes.
uv run getqldpc-ablation replay --input-dir results/ablation_v030 --workers 8
uv run getqldpc-ablation replay --input-dir results/ablation_v030/bb72 --workers 8

# Pilot D7, p = 0.003. Off succeeds on shot 39 and C4 succeeds on shot 145.
uv run getqldpc-ablation replay --input-dir results/ablation_v030 --cell 10 --shot 39
uv run getqldpc-ablation replay --input-dir results/ablation_v030 --cell 10 --shot 145
uv run getqldpc-ablation plot --input-dir results/ablation_v030
```

## Repeat the experiment in v0.3.0

Use a separate [v0.3.0 · `26b8952`](https://github.com/GetlinDu/Getqldpc/tree/26b8952d2e107914b41ff10bb1cc291993c3246b) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

The run command also plots the figure.

```bash
uv run getqldpc-ablation run --workers 12 --output-dir runs/my_ablation
uv run python benchmarks/check_relay_seeds.py --workers 10 --output-dir runs/my_ablation
uv run getqldpc-ablation run --code bb_72 --extra-d7 0 --p-values 0.003 --seeds 4 --shots-per-seed 1024 --seed 723020 --workers 8 --output-dir runs/my_ablation/bb72
```

Cell and shot indices start at zero. Filter by `--method c4` to replay one decoder. In Python, `decoder.decode_batch(syndromes, trace=True)` adds ordered `shot_stages` (0 for BP, 1 for Relay, 2 for post-processing) and `shot_iterations` to the usual telemetry. Tracing defaults to off. Each report records the package versions, schedules, seeds and settings. Fresh sampling may vary across platforms and Stim versions.
