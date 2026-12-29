# Benchmark Results on BB-36 under SI1000 Circuit-Level Noise

[Study index](README.md) · [Demos](../../demos/README.md) · [Original source](https://github.com/GetlinDu/Getqldpc/tree/92bec246a274a42631582318b67e9975c246737e)

<p align="center">
  <img src="../../results/bb_36_projective_si1000.png" alt="Getqldpc Circuit-Decoder Co-Design Benchmark on BB-[[36,4,6]]" width="960" />
</p>

The tables below summarize the [v0.1.0 benchmark](../../results/bb_36_projective_si1000.md) with three rounds of projective preparation and syndrome extraction under `SI1000` noise. The archived report undercounted $W_4$. Recounting the same merged DEMs with v0.1.1 gives **1,512 baseline quartets and 0 optimized quartets** at $p=0.00175$. The Monte Carlo data below come from the original run. Run `uv run python demos/codesign.py` in the current checkout to recount the topology and inspect the saved rates.

## Spacetime DEM Topology and Fitted Effective Distance Comparison

| Evaluation Pipeline | CNOT Depth | Merged DEM Hyperedges | Total DEM 4-Cycles | Probability-Weighted $C_4$ Score | Fitted Effective Distance $d_{\mathrm{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Circuit + Flooding `BP-OSD` | 12 | 3,492 | 935,262 | `8.14e-02` | **3.99** (distance collapse) |
| Baseline Circuit + Flooding `BP-LSD` | 12 | 3,492 | 935,262 | `8.14e-02` | **3.88** (distance collapse) |
| **Co-Designed Circuit + `Cycle-Relay-LSD`** | **7 (-41.7%)** | **3,726** | **365,832 (-60.9%)** | **`4.58e-02`** | **6.17** |

The co-designed fit used three noise points after excluding the lowest point with only two failures. The two baselines each retained four points. Both the circuit and decoder changed across pipelines. The fitted slope alone cannot establish the circuit distance.

## Low-Noise Accuracy and Tail-Complexity Comparison (`p = 0.001` & `p = 0.002`)

| Evaluation Pipeline | Physical Error Rate $p$ | Block LER (95% Wilson CI) | Pure `O(\|E\|)` BP Convergence | Mean Iterations | p99 / Max Elimination Matrix Columns |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline + Flooding `BP-OSD` | `0.0010` | `1.93e-02` (`[1.50e-02, 2.49e-02]`) | 78.30% | 8.81 | `3492 / 3492` |
| Baseline + Flooding `BP-LSD` | `0.0010` | `2.27e-02` (`[1.79e-02, 2.86e-02]`) | 78.30% | 8.81 | `203 / 3492` |
| **Co-Designed + `Cycle-Relay-LSD`** | **`0.0010`** | **`6.67e-04`** (`[1.83e-04, 2.43e-03]`) | **98.70%** | **4.26** | **`25 / 27`** |
| Baseline + Flooding `BP-OSD` | `0.0020` | `7.90e-02` (`[6.80e-02, 9.16e-02]`) | 56.25% | 15.90 | `3492 / 3492` |
| Baseline + Flooding `BP-LSD` | `0.0020` | `8.55e-02` (`[7.40e-02, 9.86e-02]`) | 56.25% | 15.90 | `196 / 255` |
| **Co-Designed + `Cycle-Relay-LSD`** | **`0.0020`** | **`8.67e-03`** (`[5.92e-03, 1.27e-02]`) | **95.53%** | **9.45** | **`140 / 204`** |

## Repeat the experiment in v0.1.0

Use a separate [v0.1.0 · `92bec24`](https://github.com/GetlinDu/Getqldpc/tree/92bec246a274a42631582318b67e9975c246737e) checkout. Follow the [environment and wheel instructions](README.md#repeating-a-historical-comparison) and choose a fresh run directory.

This original release used the command name `get-qldpc`. Its [recorded measurements](../../results/bb_36_projective_si1000.json) and [optimization trace](../../results/bb_36_projective_si1000_optimization_trace.json) support inspection. They do not contain a per-shot archive. The trace records 40 first-stage steps and six decoder trials on the first candidate. The command uses those budgets with fresh sampling and the historical counting code. The original seed and software environment are not fully specified in the trace. Use the [co-design demo](../../demos/codesign.py) for a quick comparison of the saved results.

```bash
uv run get-qldpc --code bb_36 --encoding-mode projective --noise-model si1000 --rounds 3 --stage1-budget 40 --stage2-trials 6 --p-values 0.001 0.0015 0.002 0.003 --max-shots 3000 --output-dir runs/bb36
```
