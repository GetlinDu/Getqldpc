# Decoder Performance in v0.2.0

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/711bea0e3d857722861666a9d1511feaaf4584fa)

<p align="center">
  <img src="../../results/decoder_v020.png" alt="BB-36 decoder time and peak traced allocations for v0.1.1 and v0.2.0 with one and four workers" width="960" />
</p>

On BB-36 at `p = 0.002`, v0.2.0 delivered **1.24× the throughput with one worker** and **4.34× with four workers** compared with v0.1.1. All three configurations produced identical logical predictions on all 9,216 sampled shots. BP iteration totals, convergence counts and cluster sizes also matched. The last column counts logical failures against Stim's simulated observables for each configuration.

| Physical error rate | v0.1.1, 1 worker (µs/shot) | v0.2.0, 1 worker (µs/shot) | Speedup | v0.2.0, 4 workers (µs/shot) | Speedup | Block failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 392.3 | 326.6 | 1.20× | 91.0 | 4.31× | 0 / 3,072 |
| 0.002 | 953.1 | 768.9 | 1.24× | 219.7 | 4.34× | 30 / 3,072 |
| 0.003 | 1806.7 | 1413.1 | 1.28× | 386.5 | 4.67× | 81 / 3,072 |

The decoder processes 64 shots per block and retains posterior vectors only for shots that need post-processing. It reuses BP scratch space, updates the residual syndrome through sparse adjacency lists and unpacks only the columns used in the OSD sweep. In a separate 1,024-shot run at `p = 0.002` with seed 25221, peak allocations tracked by `tracemalloc` fell from **33.25 MiB** to **0.54 MiB** with one worker and **1.49 MiB** with four. This measures allocations during decoding only. Total process memory also includes the input, graph, runtime and native allocations outside the tracer.

The default is one worker. Use `--workers 4` or `decoder.decode_batch(syndromes, workers=4)` to run independent blocks concurrently. Reports separate decoding time (`decode_us_per_shot`) from the full sampling and evaluation loop (`us_per_shot`). The new `shot_max_cluster_p99` includes a zero for every shot that needed no elimination.

Use [the throughput demo](../../demos/throughput.py) with `uv run python demos/throughput.py` to compare local predictions at both worker counts and recompute the ratios from the archived timings.

## Measurement protocol

- **Workload** — BB-36, projective Z preparation, three rounds, SI1000 noise. Both versions used the [archived schedule and decoder settings](../../results/bb_36_projective_si1000_optimization_trace.json), including four-cycle damping of 0.12. The timing comparison excludes tuning.
- **Method** — Each noise point used three seeds and 1,024 shots per seed. Each decoder processed the same pre-sampled inputs three times per seed after warm-up. The table reports median wall time per shot over nine batch timings, including worker startup. The script rotates execution order and checks each timed result against v0.1.1.
- **Machine** — Intel Core i9-14900KF on Windows 11, process restricted to logical CPUs 0, 2, 4 and 6 (mask `0x55`), Python 3.12.13, Numba 0.68.1, NumPy 2.5.5, Stim 1.16.0. Timing varies with hardware and system load.

## Repeat the experiment in v0.2.0

Use a separate [v0.2.0 · `711bea0`](https://github.com/GetlinDu/Getqldpc/tree/711bea0e3d857722861666a9d1511feaaf4584fa) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

The recorded [raw timings](../../results/decoder_v020.json) and [figure](../../results/decoder_v020.png) are available without the baseline wheel. This Git history has no standalone v0.1.1 commit. Repeating the timed comparison requires a trusted, separately obtained v0.1.1 wheel.

The historical scripts write directly to tracked result files when invoked as commands. To keep the originals intact, run the following Python in the v0.2.0 project root with the wheel at the path shown. It calls the original [comparison](https://github.com/GetlinDu/Getqldpc/blob/711bea0e3d857722861666a9d1511feaaf4584fa/benchmarks/compare_decoder.py) and [drawing function](https://github.com/GetlinDu/Getqldpc/blob/711bea0e3d857722861666a9d1511feaaf4584fa/benchmarks/plot_decoder_comparison.py) with a fresh destination.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.compare_decoder import compare, load_baseline
from benchmarks.plot_decoder_comparison import draw

out = Path("runs/throughput")
out.mkdir(parents=True, exist_ok=False)
trace = Path("results/bb_36_projective_si1000_optimization_trace.json")
with TemporaryDirectory() as tmp:
    old = load_baseline(Path("getqldpc-0.1.1-py3-none-any.whl"), Path(tmp))
    data = compare(old, json.loads(trace.read_text(encoding="utf-8")))
(out / "decoder_v020.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
draw(data, out / "decoder_v020.png")
```
