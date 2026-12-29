# Research studies

[Project home](../../README.md) · [Runnable demos](../../demos/README.md) · [Python API](../api.md)

Use the study pages to inspect published results, replay decisions or rerun a version comparison. Run replay and plotting examples in the current checkout. Only the final section of each study page requires historical source. Each row gives the original source revision and the wheels needed **only for new historical runs**. The findings apply to each study's stated mixture of code sizes, circuits and noise rates. Changes in those conditions prevent a direct ranking across rows.

| Research question | Main observation and limitation | Original checkout | Control wheels |
|---|---|---|---|
| [BB-36 co-design](codesign.md) | The joint design reduced CNOT depth from 12 to 7. The original report undercounted fourth-order hazards. See the corrected count before citing it. | [v0.1.0 · `92bec24`](https://github.com/GetlinDu/Getqldpc/tree/92bec246a274a42631582318b67e9975c246737e) | None |
| [Batch throughput](throughput.md) | On BB-36 at 0.20% noise, four workers gave 4.34× throughput against v0.1.1 on one worker. This measures a warm batch on one host. | [v0.2.0 · `711bea0`](https://github.com/GetlinDu/Getqldpc/tree/711bea0e3d857722861666a9d1511feaaf4584fa) | External v0.1.1 |
| [Four-cycle damping](damping.md) | No BB-36 setting showed a significant gain after correction. Two settings showed a significant increase in failures. | [v0.3.0 · `26b8952`](https://github.com/GetlinDu/Getqldpc/tree/26b8952d2e107914b41ff10bb1cc291993c3246b) | None |
| [Adaptive handoff and LSD](adaptive.md) | All five held-out cases ran faster. Zero damping in v0.3.0 gave fewer failures in four of them. | [v0.4.0 · `f4a9107`](https://github.com/GetlinDu/Getqldpc/tree/f4a91073a0d8e383a204a876e4ad2ac0e3a27fcb) | v0.3.0 |
| [Fast BP review](accuracy.md) | The new preset reduced pooled failures by 17.1% against v0.3.0. The independent fast-exit check showed both corrections and new errors. | [v0.5.0 · `746e606`](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) | v0.3.0, v0.4.0 |
| [Guarded changes](guarded.md) | Harmful changes fell from 60 to 15. The guard also lost 43 rescues, leaving overall accuracy inconclusive. | [v0.6.0 · `064b053`](https://github.com/GetlinDu/Getqldpc/tree/064b0536dd19e212a250aeaafd41eafa90e4c867) | v0.5.0 |
| [Logical-class posteriors](posterior.md) | Most of the 153 fewer failures against v0.6.0 came from post-processing. Risk estimates cover a selected candidate list. | [v0.7.0 · `bfaf27b`](https://github.com/GetlinDu/Getqldpc/tree/bfaf27bd52afd8b659d275985d0e7d8fb9d5f59d) | v0.5.0, v0.6.0 |
| [Calibration and expansion](calibration.md) | Failures fell from 3,732 to 3,637. Three of eight comparisons survived adjustment. Two BB-144 noise models took longer. | [v0.8.0 · `3a72ffe`](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) | v0.7.0 |
| [Risk transfer and equal budgets](transfer.md) | Pooled decoding time fell 21.9%. The main accuracy gain came at higher noise. The BB-144 risk model still overestimated errors. | [v0.9.0 · `0c46cc9`](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) | v0.8.0 |
| [Low-noise memory](memory.md) | The paired study saw 3.95% fewer block errors overall. In the low-noise replication BB-144 tied at 14 failures. | [v1.0.0 · `eba685e`](https://github.com/GetlinDu/Getqldpc/tree/eba685e51cdea2055fcde08ded80fc1712b10ed5) | v0.9.0 |
| [Refinement and sliding windows](windows.md) | Refinement reduced pooled failures by 3.19% at three rounds. The multi-round study found no clear difference between width six and full history. | [v1.1.0 · `2a9301f`](https://github.com/GetlinDu/Getqldpc/tree/2a9301f529c50af72ec2fd8ebf3d87e973678678) | v1.0.0 and v0.9.0 for the timing check |
| [Continuous streams and finite-size fits](continuous.md) | Adaptive width plus retries reduced pooled failures by 9.71% while taking 43.9% longer. Width alone gave no clear gain. The common threshold fit failed. | [v1.2.0 · `43bbdb7`](https://github.com/GetlinDu/Getqldpc/tree/43bbdb7a5524ca880c9672970b9c4f5033ce538c) | v1.1.0 |

## Inspecting published experiments

Run the commands in this section from the root of the **current checkout**. The repository includes the archived inputs and benchmark scripts. A wheel installation alone does not include those directories.

### Replay one correction and one new error

Each call reads the saved detector inputs, re-decodes with the recorded configuration and checks its prediction and diagnostics. Cell and shot indices start at zero. On this three-round BB-144 case, Refined corrected Memory's error on shot 282 and introduced an error on shot 2109.

```bash
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 282
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 2109
```

Use `decoders.memory.failure` and `decoders.refined.failure` to compare each pair. The [full study](windows.md) gives paired counts and uncertainty. Without a shot selector, the standard replay checks each method's recorded failures. Add `--all-shots` to include successes. Full-archive checks can take much longer than the [small demos](../../demos/README.md).

### Choose the right reader

The two oldest studies contain aggregate measurements. The 18 later archives pair `report.json` with `shots.npz`. The archive reader checks the SHA-256 digest before opening the samples. Replay verifies recorded decisions with the installed implementation. Measuring historical throughput requires separate runs of the original software.

| Archive under `results/` | Inspect or replay | Draw from the saved report |
|---|---|---|
| [BB-36 co-design](codesign.md), [v0.2 timings](throughput.md) | Read the JSON summaries. Per-shot inputs were not saved. | See the original figures on each page. |
| [ablation_v030](damping.md) including bb72, [adaptive_v040](adaptive.md), [accuracy_v050](accuracy.md), [guarded_v060](guarded.md), [posterior_v070](posterior.md) | `getqldpc-ablation replay` | `getqldpc-ablation plot` |
| [calibrated_v080](calibration.md), [transfer_v090](transfer.md), [memory_v100](memory.md) including low, [refined_v110](windows.md) including crossings | `getqldpc-ablation replay` | `getqldpc-ablation plot` |
| [refined_v110/windows](windows.md) | `compare_windows.py --replay` | `getqldpc-ablation plot` |
| [continuous_v120](continuous.md) and its bb288 confirmation | `compare_continuous.py --replay`, adding `--confirm` for BB-288 | `getqldpc-ablation plot` |
| [continuous_v120/long](continuous.md#long-continuous-streams) | `continuous_memory.py --replay` | `getqldpc-ablation plot` |
| [continuous_v120/scaling](continuous.md#threshold-and-effective-distance) and its followup | `compare_scaling.py --replay`, adding `--followup` for the second grid | `getqldpc-ablation plot` |

See the [sliding-window commands](windows.md#stream-a-shot-or-reproduce-the-experiments) and [continuous-study commands](continuous.md#stream-a-record-and-reproduce-the-results) for complete script paths and flags. To draw the primary scaling figure without resampling or refitting, use the plotting command below. To recompute the statistics from the saved counts, use the second command. Each writes to a new directory under `runs/`, keeping the original report and figures intact.

```bash
uv run getqldpc-ablation plot --input-dir results/continuous_v120/scaling
uv run python benchmarks/compare_scaling.py --analyze --input-dir results/continuous_v120/scaling
```

## Repeating a historical comparison

1. Find the study and the required control versions in the table above. Use separate checkouts for the experiment and its controls. The final section of each study page uses that study's original checkout. Some older scripts reject other versions.
2. Build each trusted control with `uv build --wheel` from its original source. Copy the resulting wheel from `dist/` to the root of the experiment checkout. The v0.2 timing study requires an external v0.1.1 wheel, which this Git history cannot supply.
3. In the experiment checkout, run `uv sync --python 3.12` and follow the page's final commands. Keep each run in a new directory under `runs/`. Older releases can overwrite existing files and do not provide the current archive protection.
4. Record the exact commit, wheel hashes, package versions, CPU affinity, worker count and seeds. Sampling can vary with Stim builds and CPU features. For timing, use an idle host and the same processor allocation for both versions. Keep setup and JIT compilation outside warm timing calls.

For example, the v1.2 study uses the v1.1 wheel. From the current repository root, create two sibling working trees and build the control.

```bash
git worktree add --detach ../getqldpc-v110 2a9301f
git worktree add --detach ../getqldpc-v120 43bbdb7
cd ../getqldpc-v110
uv build --wheel --out-dir ../getqldpc-v120
cd ../getqldpc-v120
uv sync --python 3.12
```

Continue with the [v1.2 study commands](continuous.md#repeat-the-experiment-in-v120). A new run measures a fresh realization of the protocol. Keep the archived outcome and its uncertainty visible when reporting a replication.
