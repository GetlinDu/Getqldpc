<p align="center">
  <img src="docs/assets/logo.png" alt="Getqldpc" width="780" />
</p>

# Getqldpc

**Design quantum LDPC syndrome-extraction circuits, decode their detector records, and test which changes help.**

Getqldpc connects a circuit built in Stim to its detector error model (DEM), then evaluates the circuit schedule and decoder together. You can also hold a circuit fixed, replay an individual failure, or feed one measurement round at a time to a streaming decoder.

[Run a demo](demos/README.md) · [Python API](docs/api.md) · [CLI](docs/cli.md) · [Architecture](docs/architecture.md) · [Research studies](docs/studies/README.md)

## First record

Use Python 3.11–3.13. From a terminal with Git and `uv` installed, run

```bash
git clone https://github.com/GetlinDu/Getqldpc.git
cd Getqldpc
uv run python demos/quickstart.py
```

With an activated virtual environment you can instead run `python -m pip install -e .` and then `python demos/quickstart.py` from the checkout. The first call compiles Numba kernels and can take longer.

The example simulates one BB-36 record, decodes its 108 detector bits and checks that the estimated faults reproduce the input. Look for **Syndrome verified** and compare the four predicted logical bits with the simulated ones. Different fault patterns can explain the same detector record. A matching syndrome alone does not establish logical success.

## Pick an experiment

Each [demo](demos/README.md) runs independently from the repository root. The scripts explain which quantities they compute and which come from archived measurements.

| Question | Command | What to inspect |
|---|---|---|
| Can a different CNOT order reduce logical hazards? | `uv run python demos/codesign.py` | Recomputed depth, four-cycles and four-fault counts |
| Do parallel workers agree? | `uv run python demos/throughput.py` | New batch predictions and historical timing ratios |
| When does a correction help or hurt? | `uv run python demos/replay.py` | One rescue and one new error in the same BB-144 experiment |
| Can I process an open-ended stream? | `uv run python demos/stream.py` | Round input, committed prefixes and terminal readout |
| Did a wider window or a retry help? | `uv run python demos/windows.py` | Four paired policies on 6,656 saved records |
| Do the curves justify a threshold? | `uv run python demos/scaling.py` | Fit diagnostics and a rejected common-threshold model |

## One result and its cost

For 12 rounds of projective Z preparation and syndrome extraction under SI1000 noise, adaptive windows with retries reduced the pooled block failure rate from **22.43% to 20.25%** against fixed width six. The paired change was −2.18 percentage points (95% CI −2.85 to −1.51). Warm decoding time rose from **6.93 to 9.97 ms per record** on the study machine.

![Paired changes in failure rate, window size and decoding time for BB-36 through BB-288](results/continuous_v120/comparison.png)

Width adaptation alone showed no clear gain. Fixed width six with retries had the fewest pooled failures, and its difference from adaptive width with retries was inconclusive. The [full study](docs/studies/continuous.md) describes the timing boundary, sample mix and separate BB-288 confirmation. The [demo](demos/windows.py) recomputes the comparisons from the archived predictions.

## Run your own comparison

Evaluate only the selected decoders on one fixed projective schedule. This small run checks the workflow. Estimating rare logical failures requires a larger sample.

```bash
uv run getqldpc --code bb_36 --decoder bp-osd --decoder relay --p-values 0.002 0.003 --max-shots 128
```

For the two-stage circuit and decoder search, omit `--decoder`. The [CLI guide](docs/cli.md) covers simulation budgets, historical presets and output files.

```bash
uv run getqldpc --code bb_36 --rounds 3 --refined
```

New runs get separate directories under `runs/`. Published [results](results/) stay read-only. Use `--input-dir` to inspect a saved experiment without resampling.

```bash
uv run getqldpc-ablation replay --input-dir results/refined_v110 --cell 17 --shot 282
uv run getqldpc-ablation plot --input-dir results/continuous_v120
```

## Explore the project

- [Architecture and models](docs/architecture.md) covers eight code presets, four noise models, circuit verification, DEM analysis and decoder stages.
- [Python API](docs/api.md) shows how to bring your own graph, inspect diagnostics and choose between full-history and streaming plans.
- [Study index](docs/studies/README.md) links the experimental protocols, limitations, original revisions, plots and recorded data.
- [Development and verification](docs/development.md) explains how to run tests, check an installed wheel and extend the package.

**Version 1.3.0** reorganizes the research interface and protects existing results. The numerical decoding rules are unchanged. See [release notes](docs/changes.md).

## Reuse

Released under the [Apache License 2.0](LICENSE). When reporting a result, cite the [repository](https://github.com/GetlinDu/Getqldpc), the exact revision and the relevant study. Include the code, noise model, physical error rates, round count, decoder settings and timing protocol.
