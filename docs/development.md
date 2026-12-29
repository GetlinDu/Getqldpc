# Development and verification

[Home](../README.md) · [Architecture](architecture.md) · [Release notes](changes.md)

## Local checks

Use Python 3.11–3.13. From a checkout with `uv`, run

```bash
uv sync --python 3.12 --extra dev
uv run pytest --strict-markers -m "not archive and not benchmark"
uv run pytest --strict-markers -m archive
uv run pytest --strict-markers -m benchmark
uv run pytest --strict-markers
git diff --exit-code -- results
```

The first test group can run without published experiments. It includes numerical regressions, so allow for Numba compilation. The archive group checks links, data, plots and saved decisions. The benchmark group runs live measurements and checks their contracts. The full suite includes all groups by default. Run concurrent suites with distinct pytest `--basetemp` paths.

## Installed wheel

Build with `uv build --wheel`. In a clean virtual environment install the built wheel, then run `getqldpc --help` and `getqldpc-ablation --help` from outside the checkout. Verify that the installed version matches the wheel metadata. The following small example exercises the public interface without repository data.

```python
from importlib.metadata import version
import getqldpc as q

assert version("getqldpc") == q.__version__
assert q.load_code("bb_36").n == 36
assert q.decoder_config("refined", distance=6).refine_recovery
```

The wheel contains the Python package and both commands. Demos, archived results, tests and historical benchmark drivers live in the [source checkout](https://github.com/GetlinDu/Getqldpc). To run the complete suite against the wheel, install pytest in the isolated environment and invoke that environment's Python directly from the checkout.

## Research archives

Use [getqldpc.archive](../src/getqldpc/archive.py) for shared input and output. A new shot archive has a `schema_version` of 1, a `study` identifier supplied by its producer, package versions, study parameters, and the SHA-256 digest of `shots.npz`. Reports through v1.2.0 have no schema version. Missing and unsupported study types produce a CLI diagnostic, with a compatibility case for the original untagged ablation format. Per-study fields and array shapes are checked by the corresponding replay routine.

```python
from pathlib import Path
from getqldpc import archive

source = Path("results/refined_v110")
report = archive.load_report(source)
with archive.open_archive(source, report) as shots:
    print(report["study"], len(report["cells"]), len(shots.files))
```

The Windows and Linux builds of SciPy can differ in the last few bits of a McNemar probability. For paired summary replay, `archive.summaries_match` compares only `p_value` with relative tolerance `1e-12` and zero absolute tolerance. Zero is distinct from any nonzero probability. Keys, paired counts, deltas and interval limits must still match exactly. The computation of the statistic is unchanged.

The v1.1 crossing bootstrap used NumPy 2.5.5. NumPy 2.4.6 draws a different multinomial sample with the same seed. The tests check each environment against a separate calculation from its local draws and verify the saved bootstrap directly with the original NumPy version. The recorded detector arrays and decoder outputs are independent of this statistical resampling.

The checksum detects a mismatched shot file. It does not validate the provenance of an externally supplied experiment. Use trusted historical packages when rerunning a comparison.

## Adding a study

1. Keep the numerical method in the library. Use the shared preset table in [api.py](../src/getqldpc/api.py) for named choices. Do not change the meaning of an existing preset.
2. Define the comparison, controls, sampling unit, seeds, budget and timing boundary. Validate destinations with [prepare_output](../src/getqldpc/outputs.py) before sampling. Save a fresh directory per measured run and keep the raw arrays separate from derived figures.
3. Store new paired data with `archive.save_report(output_dir, report, arrays)`. Record the source revision, environment, settings and control wheel hashes for published comparisons. Use `archive.open_archive` for checked reads. Include both positive and negative replay cases.
4. Document the [study](studies/README.md), its limitations and any special replay entry point. Add a compact [demo](../demos/README.md) for a new user-facing capability. Check that it succeeds outside the repository working directory once installed.
5. Run the full suite, check the built wheel and verify the published files have not changed. A deliberate new publication should have its own reviewed paths under `results/`.
