# Command-line guide

[Home](../README.md) · [Python API](api.md) · [Study index](studies/README.md)

Run from the repository root. In an installed environment, omit `uv run`. Use `getqldpc --help` and `getqldpc-ablation --help` to inspect available arguments.

## Choose what to run

| Task | Example |
|---|---|
| One preset, fixed circuit | `uv run getqldpc --decoder relay --code bb_18 --p-values 0.002 --max-shots 32` |
| Compare presets on the same fixed circuit | `uv run getqldpc --decoder memory --decoder refined --code bb_36 --p-values 0.002 --max-shots 256` |
| Joint search and three pipelines | `uv run getqldpc --code bb_36` |
| Joint search plus a historical preset | `uv run getqldpc --code bb_36 --refined` |
| Generate a small ablation | `uv run getqldpc-ablation run --code bb_18 --seeds 1 --shots-per-seed 32 --extra-d7 0` |
| Stream check rounds | `uv run python demos/stream.py` |

With `--decoder`, the schedule is the deterministic baseline from `build_naive_baseline_schedule` (depth 12 for the built-in BB codes). Each requested preset uses this one projective circuit. Optimization budgets do not apply. See [decoder names](api.md#decoder-presets). Individual comparisons may reach the error target at different shot counts. For paired inference use a [fixed-budget study](studies/damping.md).

Without `--decoder`, the search produces two baseline comparisons and one optimized circuit–decoder pair. Each additional historical flag adds a decoder on the optimized schedule. These flags and coherent preparation cannot be combined with `--decoder`. The `--adaptive` flag selects a BP/LSD preset. Window adaptation belongs to the [streaming plan](api.md#window-plans).

## Output and replay

A new run creates a unique directory below `runs/` and prints its resolved path. An explicit `--output-dir` may already contain unrelated files. An existing output name stops the command before computation unless you pass `--overwrite`. The checkout's `results/` tree stays protected even with that flag.

- The main command saves JSON point estimates, a Markdown table, a PNG figure and run details including arguments, package versions and schedule information. The fixed-schedule stem ends in `_fixed`. Its details use `_run.json`. A joint search records `_optimization_trace.json` instead. Main-command aggregates do not contain per-shot data.
- An ablation saves `report.json`, `shots.npz` and a figure. Replay reads only. Plotting can also use reports without resampling. For new commands prefer `--input-dir SOURCE` and optionally `--output-dir DESTINATION`. Existing `--output-dir SOURCE` replay syntax remains valid. Legacy plot calls using that single flag write beside an unpublished report, or to a new run when the source is published.
- The [study matrix](studies/README.md#choose-the-right-reader) lists special replay scripts for windows, streams and scaling. The plotting command accepts all 18 published shot archives.

```bash
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 2109
uv run getqldpc-ablation plot --input-dir results/continuous_v120/long
uv run python benchmarks/compare_scaling.py --analyze --input-dir results/continuous_v120/scaling
```

The last command recomputes the fits from recorded counts. Its separate report and image are derived outputs. Keep the source directory for the checksummed shot arrays.

## Main command options

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :---: | :--- |
| `--code` | `bb_18`, `bb_36`, `bb_72`, `bb_90`, `bb_144`, `bb_288`, `hgp_58`, `hgp_98` | `bb_36` | Target QLDPC benchmark code preset |
| `--encoding-mode` | `projective`, `coherent_verified` | `projective` | Fault-tolerant state preparation paradigm (projective stabilizer init vs. sparse coherent unitary + verification) |
| `--basis` | `Z`, `X` | `Z` | Logical state preparation and transversal readout basis (`Z` for $\lvert 0\rangle_L^{\otimes k}$, `X` for $\lvert +\rangle_L^{\otimes k}$) |
| `--rounds` | Positive integer | `3` | Number of fault-tolerant syndrome extraction (or post-encoding verification) rounds |
| `--noise-model` | `si1000`, `uniform`, `phenomenological`, `code_capacity` | `si1000` | Circuit-level or abstract noise model |
| `--p-values` | Float list | `0.001 0.0015 0.002 0.003 0.004` | Physical gate error-rate grid for LER curves and effective-distance $d_{\mathrm{eff}}$ regression |
| `--stage1-budget` | Positive integer | `48` | Number of Stage-1 topological short-cycle & Zobrist trap SA evaluations |
| `--stage2-trials` | Positive integer | `6` | Number of Stage-2 candidate decoder hyperparameter trials |
| `--adaptive` | Flag | Off | Also evaluate Adaptive Relay-LSD on the selected schedule and report BP risk and LSD diagnostics |
| `--accuracy` | Flag | Off | Also evaluate v0.5.0 Relay-LSD with logical-class review, selective damping and bounded OSD |
| `--guarded` | Flag | Off | Also evaluate v0.6.0 Relay-LSD and report how many fast BP changes were withheld |
| `--posterior` | Flag | Off | Also evaluate v0.7.0 Relay-LSD using logical-class probabilities on fast BP exits and OSD lists |
| `--calibrated` | Flag | Off | Also evaluate v0.8.0 Relay-LSD with calibrated risk estimates and selective OSD expansion |
| `--transfer` | Flag | Off | Also evaluate v0.9.0 Relay-LSD using cross-size risk and a common OSD search budget |
| `--memory` | Flag | Off | Also evaluate v1.0.0 Memory Relay-LSD on BB-36/72/90/144/288. Set `--rounds` separately. |
| `--refined` | Flag | Off | Add v1.1.0 Refined Relay-LSD on BB-36/72/90/144/288. BB-288 uses the BB-144 risk fit. For adaptive windows use the [streaming API](studies/continuous.md#stream-a-record-and-reproduce-the-results). |
| `--workers` | Positive integer | `1` | CPU workers for batch decoding in validation and benchmarking. Batches of 64 shots or fewer run on one worker. |
| `--val-shots` | Positive integer | `1000` | Common-random-number validation shots per Stage-2 candidate |
| `--max-shots` | Positive integer | `4000` | Maximum Monte Carlo shots per physical error-rate point in final evaluation |
| `--target-errors` | Positive integer | `100` | Adaptive early-stopping threshold (stops a high-noise point early once target logical errors are collected) |
| `--decoder` | Preset name, repeatable | Off | Run only the selected presets on a fixed projective schedule. |
| `--overwrite` | Flag | Off | Replace named files only in an unpublished directory. |
| `--output-dir` | Path | New `runs/<id>/` | Output directory for reports (`.md` / `.json`), optimization traces, and comparison plots (`.png`) |
| `--seed` | Integer | `2026` | Master seed. Keep dependency versions, the workload and hardware fixed for comparisons. |

## Longer experiments

```bash
# Recipe A: Benchmark IBM BB-[[72,12,6]] high-rate code under SI1000 circuit-level noise
uv run getqldpc --code bb_72 --encoding-mode projective --noise-model si1000 --rounds 3 --p-values 0.001 0.0015 0.002 0.003 --stage1-budget 48 --max-shots 4000

# Recipe B: Benchmark pivot-sparsified coherent unitary encoding + fault-tolerant verification
uv run getqldpc --code bb_36 --encoding-mode coherent_verified --basis Z --rounds 2 --p-values 0.001 0.002 0.003 --max-shots 3000

# Recipe C: Benchmark non-circulant HGP-[[58,16,3]] edge-coloring layer ordering & decoder co-design
uv run getqldpc --code hgp_58 --encoding-mode projective --noise-model uniform --rounds 3 --p-values 0.001 0.002 0.003
```
