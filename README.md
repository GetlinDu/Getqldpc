<p align="center">
  <img src="docs/assets/logo.png" alt="Getqldpc" width="880" />
</p>

# Getqldpc · Fault-Tolerant QLDPC Circuit Synthesis & Low-Complexity Decoder Co-Design Framework

**`Getqldpc`** is an end-to-end research framework for **Quantum Low-Density Parity-Check (QLDPC) fault-tolerant encoding/syndrome-extraction circuit synthesis and degeneracy-breaking low-complexity message-passing decoder co-design**, aimed at simultaneously **suppressing logical error rates (LER), eliminating effective circuit-distance collapse, and reducing worst-case linear-algebraic decoding latency**.

Rather than treating fault-tolerant gate scheduling and belief-propagation decoding as isolated stages, `Getqldpc` searches over parallel CNOT schedule manifolds and sparse coherent encoding pivot spaces that strictly satisfy Heisenberg ancilla non-entanglement invariants. Using the **low-weight hook logical trap spectrum (64-bit Zobrist $W_1\text{–}W_4$ census)** and **probability-weighted 4-cycle distribution** of the spacetime Detector Error Model (DEM) hypergraph as an analytical bridge, it performs two-stage closed-loop joint optimization together with a **cycle-aware horizontally layered serial `Cycle-Relay-LSD` decoder**.

<p align="center">
  <img src="results/decoder_v020.png" alt="BB-36 decoder time and peak traced allocations for v0.1.1 and v0.2.0 with one and four workers" width="960" />
</p>

See the [v0.2.0 decoder comparison](#7-decoder-performance-in-v020) for the CPU, workload and raw timings.

---

## Table of Contents

1. [Core Architecture and Functional Modules](#1-core-architecture-and-functional-modules)
   - [1.1 Bit-Packed GF(2) Symplectic Algebra and Structured QLDPC Codes](#11-bit-packed-gf2-symplectic-algebra-and-structured-qldpc-codes)
   - [1.2 Dual-Mode Fault-Tolerant Encoding and Syndrome Schedule Synthesizer](#12-dual-mode-fault-tolerant-encoding-and-syndrome-schedule-synthesizer)
   - [1.3 Spacetime DEM Short-Cycle Spectrum and 64-Bit Zobrist Logical Trap Analyzer](#13-spacetime-dem-short-cycle-spectrum-and-64-bit-zobrist-logical-trap-analyzer)
   - [1.4 Cycle-Aware Horizontally Layered Serial Cycle-Relay-LSD Decoder](#14-cycle-aware-horizontally-layered-serial-cycle-relay-lsd-decoder)
   - [1.5 Two-Stage Closed-Loop Co-Design and Evaluation Engine](#15-two-stage-closed-loop-co-design-and-evaluation-engine)
2. [Repository Structure](#2-repository-structure)
3. [Installation and Quick Start](#3-installation-and-quick-start)
4. [Command-Line Interface Reference](#4-command-line-interface-reference)
5. [Python API Usage Example](#5-python-api-usage-example)
6. [Benchmark Results on BB-36 under SI1000 Circuit-Level Noise](#6-benchmark-results-on-bb-36-under-si1000-circuit-level-noise)
7. [Decoder Performance in v0.2.0](#7-decoder-performance-in-v020)

---

## 1. Core Architecture and Functional Modules

### 1.1 Bit-Packed GF(2) Symplectic Algebra and Structured QLDPC Codes

Implemented in `gf2.py` and `codes.py`:

- **64-Bit Word-Packed Acceleration (Bit-Packed `uint64` + `Numba` JIT)**:
  - Packs binary parity-check matrices into 64-column machine words with SWAR 64-bit hardware Hamming weight (`popcount_uint64`) and an arbitrary column-priority ordered Gaussian elimination kernel `rref_packed_ordered`—accelerating row-XOR throughput by orders of magnitude and directly powering both Ordered Statistics Decoding (OSD) and localized cluster solving.
  - Provides exact `GF(2)` matrix rank (`rank_gf2`), right nullspace basis (`nullspace_gf2`), full-rank matrix inversion (`invert_gf2`), linear solver (`solve_gf2`), and quotient-space basis extraction (`quotient_basis_gf2`).
- **Canonical Symplectic Logical Basis Extraction & Coset Weight Reduction (`compute_css_logicals`)**:
  - For any CSS code satisfying $H_X H_Z^T = 0 \pmod 2$, automatically extracts quotient spaces $\ker(H_Z)/\mathrm{rowspan}(H_X)$ and $\ker(H_X)/\mathrm{rowspan}(H_Z)$, applying the `GF(2)` inverse of the symplectic Gram matrix $M = \tilde{L}_X \tilde{L}_Z^T$ to construct paired canonical logical operators $(L_X, L_Z)$ satisfying $L_X L_Z^T = I_k \pmod 2$.
  - **Randomized Information-Set Coset Weight Reduction (`reduce_coset_weight_gf2`)**: Compresses logical operator Hamming weights within stabilizer cosets without breaking $L_X L_Z^T = I_k \pmod 2$, alongside a randomized information-set distance upper-bound estimator (`estimate_distance_upper_bound`).
- **Structured QLDPC Code Families & 7 Built-in Benchmark Presets**:
  - Supports **Bivariate Bicycle (BB)** codes over $\mathbb{F}_2[C_\ell \times C_m]$ for arbitrary group-algebra polynomials $A(x,y), B(x,y)$, **Hypergraph Product (HGP)** codes from arbitrary classical parity-check pairs $(H_1, H_2)$, and 1D circulant **Generalized Bicycle (GB)** codes.

| Preset Key (`--code`) | Code Name | Parameters `[[n, k, d]]` | Check Counts `(m_X, m_Z)` | Max Check Weight | Primary Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bb_18` | `BB-[[18,4,4]]` | `[[18, 4, 4]]` | `(9, 9)` | 6 | Fast unit testing & $W_3/W_4$ hook-error demonstration |
| `bb_36` | `BB-[[36,4,6]]` | `[[36, 4, 6]]` | `(18, 18)` | 6 | Medium-scale closed-loop co-design & distance recovery |
| `bb_72` | `BB-[[72,12,6]]` | `[[72, 12, 6]]` | `(36, 36)` | 6 | IBM *Nature* 2024 high-rate biplanar benchmark code |
| `bb_90` | `BB-[[90,8,10]]` | `[[90, 8, 10]]` | `(45, 45)` | 6 | Distance-10 hook-error resilience benchmark |
| `bb_144` | `BB-[[144,12,12]]-Gross` | `[[144, 12, 12]]` | `(72, 72)` | 6 | Flagship IBM Gross code high-rate fault-tolerant memory |
| `hgp_58` | `HGP-Hamming-[[58,16,3]]` | `[[58, 16, 3]]` | `(21, 21)` | 7 | General non-circulant CSS edge-coloring schedule benchmark |
| `hgp_98` | `HGP-Circulant-[[98,18,4]]` | `[[98, 18, 4]]` | `(49, 49)` | 6 | Circulant HGP scaling & coherent encoding benchmark |

---

### 1.2 Dual-Mode Fault-Tolerant Encoding and Syndrome Schedule Synthesizer

Implemented in `encoding.py`. Fault-tolerant quantum state preparation and syndrome extraction require both **suppressing hook-error propagation** and **preventing spurious X/Z ancilla entanglement during interleaved CNOT scheduling**:

1. **Exact Heisenberg Symplectic Commutativity Verifier (`SyndromeSchedule.verify`)**:
   - Verifies that every non-zero parity-check edge is scheduled once and each data/ancilla qubit participates in at most one two-qubit gate per tick;
   - Enforces the exact **ancilla non-entanglement necessary and sufficient condition** under Heisenberg operator propagation: for every X/Z check pair $(i, j) \in [m_X] \times [m_Z]$,

     $$
     \lvert \lbrace q \in \mathrm{supp}(H_{X,i}) \cap \mathrm{supp}(H_{Z,j}) : t_X(i,q) < t_Z(j,q) \rbrace \rvert \equiv 0 \pmod{2}
     $$

     Any invalid shallow schedule violating this parity invariant (such as naive depth-6 half-sector alternation) is deterministically rejected.
2. **Schedule Manifold Generators**:
   - **Depth-7 Interleaved BB Schedule Manifold (`get_universal_bb_depth7_schedules`)**: Exhaustively enumerates all **8,496** valid depth-7 interleaved CNOT schedules satisfying qubit exclusivity and global commutativity for weight-6 Bivariate Bicycle codes (reducing CNOT depth and idle decoherence by 41.7% relative to un-interleaved depth-12 sequential schedules).
   - **Kőnig Optimal Bipartite Edge Coloring (`bipartite_edge_coloring`)**: Uses alternating Kempe-chain augmentation to partition arbitrary CSS Tanner graphs into the theoretical minimum $\Delta$ parallel gate layers.
3. **Two Fault-Tolerant Encoding Compilation Paradigms**:
   - **Paradigm A — Projective Fault-Tolerant State Preparation (`projective`)**: Initializes physical qubits in product states $|0\rangle^{\otimes n}$ (`Z` basis) or $|+\rangle^{\otimes n}$ (`X` basis), projects onto the logical codespace across $R$ scheduled stabilizer measurement rounds with spacetime difference detectors, and concludes with transversal readout.
   - **Paradigm B — Pivot-Sparsified Coherent Unitary Encoding + Verification (`coherent_verified`)**: Exploits stabilizer generator gauge freedom via randomized/heuristic column-pivot search to synthesize an echelon basis $G_X$ (or $G_Z$) minimizing non-pivot bipartite degree (Kőnig depth), total CNOT count, and hook spread simultaneously. Because control pivots $P$ and target non-pivots $P^c$ are strictly disjoint, all encoding CNOTs commute and activate **deterministic round-0 detectors across both X and Z stabilizers simultaneously**.
4. **Four Built-in Physical and Theoretical Noise Models (`NoiseModelConfig`)**:

| Noise Model (`--noise-model`) | Two-Qubit Gate (`CX`) | Single-Qubit / Active Idle | Reset / Measurement (`R`/`M`/`RX`/`MX`) | Data Idle During Readout |
| :--- | :---: | :---: | :---: | :---: |
| `si1000` (Superconducting 1000 ns) | `DEPOLARIZE2(p)` | `DEPOLARIZE1(0.1p)` | `2p` | `DEPOLARIZE1(2p)` |
| `uniform` (Uniform circuit depolarizing) | `DEPOLARIZE2(p)` | `DEPOLARIZE1(p)` | `p` | `DEPOLARIZE1(p)` |
| `phenomenological` (Spacetime phenomenological) | None | `p` injected per round | `p` | None |
| `code_capacity` (Ideal-measurement code capacity) | None | Single pre-round injection `p` | None | None |

---

### 1.3 Spacetime DEM Short-Cycle Spectrum and 64-Bit Zobrist Logical Trap Analyzer

Implemented in `dem_analysis.py`. Acting as the structural bridge between Stim quantum circuits and message-passing decoders, `DEMHypergraph` compiles exported Detector Error Models into merged parity-check hypergraphs $H_{\mathrm{DEM}} \in \mathbb{F}_2^{M \times N}$:

- **Exact Bernoulli-XOR Fault Merging & Irreducible Ambiguity Floor**: Merges microscopic gate faults sharing identical detector and observable signatures via $p_1(1-p_2) + p_2(1-p_1)$, while classifying conflicting observable flips under MAP rule and recording irreducible same-syndrome ambiguity (`w2_ambiguity_prob`) and silent weight-1 logical error probability (`w1_logical_prob`).
- **`O(N w^2)` Probability-Weighted 4-Cycle Spectrum (`_compute_cycle4_spectrum_numba`)**: Computes global 4-cycle counts, prior-weighted 4-cycle score $\sum p_{e_1} p_{e_2}$, and **per-hyperedge local 4-cycle participation vector $c_4(e)$** in sub-millisecond runtime.
- **Low-weight logical fault census** uses 64-bit Zobrist signatures to find candidate triples and quartets, then verifies the full detector and observable vectors. `analyze_dem_topology` counts all $W_3$ and $W_4$ combinations in the merged DEM by default. Stage 1 limits $W_4$ screening to 380 columns and records `w4_faults_considered` and `w4_truncated`. The baseline and shortlisted circuits receive a full count before Stage 2. A truncated search with no hits returns `None` for the distance estimate. A full search with no hits reports 5 as a lower bound in the merged DEM.

---

### 1.4 Cycle-Aware Horizontally Layered Serial Cycle-Relay-LSD Decoder

Implemented in `decoder.py`. To overcome both **symmetric degenerate split-belief oscillations** and the **`O(N^3)` cubic latency bottleneck** of global OSD, `Getqldpc` implements a three-stage progressive decoding pipeline (alongside standard parallel `Flooding BP-OSD` and `Flooding BP-LSD` baselines):

1. **Cycle-Aware Edge-Adaptive Normalized Min-Sum**:
   Ingests the per-edge 4-cycle participation count $c_4(e)$ from `DEMHypergraph` to attenuate positive feedback selectively in short-cycle clusters:

   $$
   \alpha_e = \frac{\alpha_{\mathrm{NMS}}}{1 + \beta_{C_4}\ln\bigl(1 + c_4(e)\bigr)}
   $$

   Locally tree-like regions ($c_4(e) = 0$) retain high message gain for rapid convergence, whereas dense 4-cycle neighborhoods ($c_4(e) \gg 1$) automatically damp overconfident loop amplification.
2. **Strict `O(|E|)` Horizontally Check-Layered Serial Updates + Disordered Memory Relay**:
   - Processes check nodes in ascending degree order with immediate in-place `posterior[j]` updates in two linear passes per check (`2 * nnz` operations—identical work to parallel flooding BP, while breaking symmetric 4-cycle exchange degeneracy on the very first sweep);
   - If the initial leg does not converge, short **Disordered Memory Relay** legs sample node-wise memory mixing weights (spanning negative-memory intervals such as `[-0.20, 0.65]`) to perturb prior anchors $L^{\mathrm{anchor}}_j = (1 - \gamma_j) L^{\mathrm{prior}}_j + \gamma_j L^{\mathrm{post}}_j$, dislodging trapped oscillating variables so **`>95%–99%` of shots converge in strictly linear `O(|E|)` complexity**.
3. **Boundary-Isolated Localized Cluster Elimination (`OSD-CS` / LSD)**:
   - Invoked only on the rare shots remaining unconverged after relay legs: grows disjoint connected fault clusters outward from unsatisfied residual detectors $s_{\mathrm{res}} = s \oplus H \hat{e}_{\mathrm{BP}}$ ordered by BP posterior uncertainty, merging clusters via union-find whenever any boundary detector is shared (guaranteeing zero parity disturbance outside each cluster);
   - Solves each compact cluster (typically tens of columns rather than thousands) with bit-packed `OSD-CS` scored against exact physical channel log-likelihoods $\sum e_j \ln\frac{1-p_j}{p_j}$.

| Configuration Factory | Message Schedule | Cycle-Aware $\beta_{C_4}$ | Disordered Relay | Post-Processing Complexity | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `make_baseline_bposd_config()` | Parallel Flooding | Disabled (`0.0`) | Disabled (`0` legs) | Global matrix `O(N^3)` | High-latency global OSD baseline |
| `make_baseline_bplsd_config()` | Parallel Flooding | Disabled (`0.0`) | Disabled (`0` legs) | Local clusters `O(Σ \|V_c\|^3)` | Standard localized statistics baseline |
| `make_codesigned_relay_lsd_config()` | **Horizontal Serial** | **Tuned, including zero** | **Enabled (Multi-Leg)** | **Local clusters** | **Co-designed low-complexity decoder** |

---

### 1.5 Two-Stage Closed-Loop Co-Design and Evaluation Engine

Implemented in `codesign.py` and `benchmark.py`:

- **Stage 1 — Topology & Logical-Trap Surrogate Simulated Annealing (SA)**:
  Explores valid commuting schedule manifolds (and coherent pivot spaces in `coherent_verified` mode) via algebraic neighborhood moves and global layer transitions, minimizing a composite surrogate of $W_1\text{–}W_4$ logical trap probabilities, weighted 4-cycle score, and circuit depth to retain topologically diverse Top-$K$ Pareto candidate circuits.
- **Stage 2 — Common-Random-Number (CRN) Joint Circuit–Decoder Optimization**:
  Evaluates Top-$K$ candidate circuits jointly with decoder hyperparameter tuples $(\alpha_{\mathrm{NMS}}, d_{\mathrm{BP}}, \beta_{C_4}, N_{\mathrm{relay}})$ on variance-reduced common syndrome realizations under the joint objective:

  $$
  \mathcal{L}_{\mathrm{joint}} = \mathrm{LER}_{\mathrm{val}} + \lambda_{\mathrm{conv}}(1 - R_{\text{pure-BP}}) + \lambda_{\mathrm{iter}}\frac{\bar{I}_{\mathrm{BP}}}{I_{\max}} + \lambda_{\mathrm{clust}}\frac{S^{\mathrm{shot}}_{p99}}{N_{\mathrm{DEM}}}
  $$

  where $S^{\mathrm{shot}}_{p99}$ is the 99th-percentile per-shot elimination cluster size across all validation shots (recording `0` for shots resolved in pure `O(|E|)` message passing). The optimizer selects the pair with the lowest validation loss. With at least two trials per circuit, it compares four-cycle damping values of 0.12 and 0 using identical syndromes, relay weights and other parameters. This comparison fits within the existing trial budget. A single trial retains the previous preset.
- **Publication-Grade Statistical & Complexity Benchmarking**:
  - Adaptive early-stopping Monte Carlo sampling with exact **Wilson 95% binomial confidence intervals**;
  - Inverse-variance weighted log–log regression of **effective error-correction distance** ($d_{\mathrm{eff}} = 2 \cdot \frac{d \ln \mathrm{LER}}{d \ln p}$ for even-distance codes, and $d_{\mathrm{eff}} = 2 \cdot \frac{d \ln \mathrm{LER}}{d \ln p} - 1$ for odd-distance codes) in the low-noise regime to diagnose error floors or distance collapse;
  - Full **tail-complexity telemetry** (pure-BP convergence rate, mean iterations, `mean / p95 / p99 / max` cluster column counts, and per-shot microsecond latency), exporting JSON reports, Markdown tables, and 300-DPI three-panel figures.

---

## 2. Repository Structure

```text
Getqldpc/
├── pyproject.toml                  # Package build metadata, dependencies, and getqldpc CLI entry point
├── LICENSE                         # Apache-2.0 open-source license
├── README.md                       # Architecture reference and mathematical documentation
├── docs/
│   └── assets/
│       └── logo.png                # Getqldpc brand banner
├── src/
│   └── getqldpc/
│       ├── __init__.py             # Top-level public Python API exports
│       ├── gf2.py                  # Numba uint64 bit-packed GF(2) algebra, symplectic logicals & coset reduction
│       ├── codes.py                # BB / HGP / GB structured QLDPC constructors & 7 benchmark presets
│       ├── encoding.py             # Heisenberg commutativity verifier, edge coloring/depth-7 schedules & Stim compilers
│       ├── dem_analysis.py         # Spacetime DEM hypergraph extraction, 4-cycle spectrum & 64-bit Zobrist census
│       ├── decoder.py              # Cycle-aware horizontally layered serial Cycle-Relay-LSD & BP-OSD decoders
│       ├── codesign.py             # Two-stage closed-loop co-design optimizer (JointCircuitDecoderOptimizer)
│       ├── benchmark.py            # Multi-rate Monte Carlo evaluation, Wilson CIs, d_eff fitting & plotting
│       └── cli.py                  # getqldpc command-line interface entry point
├── tests/
│   ├── test_getqldpc_suite.py      # Algebra, commutativity and end-to-end co-design
│   ├── test_decoder_batch.py       # Batch, worker and single-shot equivalence
│   ├── test_local_postprocessing.py  # Sparse residuals, cluster selection and OSD windows
│   ├── test_dem_census.py          # W3/W4 counts, probabilities and screening limits
│   ├── test_optimizer_regressions.py  # Decoder trial budgets and coherent baseline consistency
│   └── test_v020_optimizations.py  # Serial BP invariance, native LSD, census & CLI regressions
├── benchmarks/                     # Version comparison and README plotting scripts
└── results/                        # Pre-computed benchmark reports, optimization traces & comparison figures
    ├── decoder_v020.json
    ├── decoder_v020.png
    ├── bb_36_projective_si1000.md
    ├── bb_36_projective_si1000.json
    ├── bb_36_projective_si1000_optimization_trace.json
    └── bb_36_projective_si1000.png
```

---

## 3. Installation and Quick Start

One-step setup via [`uv`](https://docs.astral.sh/uv/) (or standard `pip` inside a Python 3.11–3.13 virtual environment) is recommended:

```bash
git clone https://github.com/GetlinDu/Getqldpc.git
cd Getqldpc

# 1. Create a Python 3.12 virtual environment and install dependencies + pytest
uv sync --python 3.12 --extra dev

# 2. Run the full test suite
uv run pytest -v

# 3. Run the BB-[[36,4,6]] projective circuit-decoder co-design benchmark
uv run getqldpc --code bb_36 --encoding-mode projective --noise-model si1000 --rounds 3 --p-values 0.001 0.0015 0.002 0.003 --max-shots 3000 --output-dir results/my_run
```

Using standard `venv` + `pip`:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
getqldpc --help
```

---

## 4. Command-Line Interface Reference

Invoke the full pipeline via `uv run getqldpc` (or `getqldpc` inside an activated virtual environment):

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :---: | :--- |
| `--code` | `bb_18`, `bb_36`, `bb_72`, `bb_90`, `bb_144`, `hgp_58`, `hgp_98` | `bb_36` | Target QLDPC benchmark code preset |
| `--encoding-mode` | `projective`, `coherent_verified` | `projective` | Fault-tolerant state preparation paradigm (projective stabilizer init vs. sparse coherent unitary + verification) |
| `--basis` | `Z`, `X` | `Z` | Logical state preparation and transversal readout basis (`Z` for $\lvert 0\rangle_L^{\otimes k}$, `X` for $\lvert +\rangle_L^{\otimes k}$) |
| `--rounds` | Positive integer | `3` | Number of fault-tolerant syndrome extraction (or post-encoding verification) rounds |
| `--noise-model` | `si1000`, `uniform`, `phenomenological`, `code_capacity` | `si1000` | Circuit-level or abstract noise model |
| `--p-values` | Float list | `0.001 0.0015 0.002 0.003 0.004` | Physical gate error-rate grid for LER curves and effective-distance $d_{\mathrm{eff}}$ regression |
| `--stage1-budget` | Positive integer | `48` | Number of Stage-1 topological short-cycle & Zobrist trap SA evaluations |
| `--stage2-trials` | Positive integer | `6` | Number of Stage-2 candidate decoder hyperparameter trials |
| `--workers` | Positive integer | `1` | CPU workers for batch decoding in validation and benchmarking. Batches of 64 shots or fewer run on one worker. |
| `--val-shots` | Positive integer | `1000` | Common-random-number validation shots per Stage-2 candidate |
| `--max-shots` | Positive integer | `4000` | Maximum Monte Carlo shots per physical error-rate point in final evaluation |
| `--target-errors` | Positive integer | `100` | Adaptive early-stopping threshold (stops a high-noise point early once target logical errors are collected) |
| `--output-dir` | Path string | `results` | Output directory for reports (`.md` / `.json`), optimization traces, and comparison plots (`.png`) |
| `--seed` | Integer | `2026` | Master deterministic random seed for 100% reproducibility |

### Common Experimental Recipes

```bash
# Recipe A: Benchmark IBM BB-[[72,12,6]] high-rate code under SI1000 circuit-level noise
uv run getqldpc --code bb_72 --encoding-mode projective --noise-model si1000 --rounds 3 --p-values 0.001 0.0015 0.002 0.003 --stage1-budget 48 --max-shots 4000 --output-dir results

# Recipe B: Benchmark pivot-sparsified coherent unitary encoding + fault-tolerant verification
uv run getqldpc --code bb_36 --encoding-mode coherent_verified --basis Z --rounds 2 --p-values 0.001 0.002 0.003 --max-shots 3000 --output-dir results

# Recipe C: Benchmark non-circulant HGP-[[58,16,3]] edge-coloring layer ordering & decoder co-design
uv run getqldpc --code hgp_58 --encoding-mode projective --noise-model uniform --rounds 3 --p-values 0.001 0.002 0.003 --output-dir results
```

---

## 5. Python API Usage Example

In addition to the CLI, `getqldpc` can be imported directly in research scripts to define custom group-algebra codes, compile `Stim` fault-tolerant circuits, or run standalone `Cycle-Relay-LSD` decoding:

```python
import numpy as np
from getqldpc import (
    CoDesignConfig,
    CoDesignedQLDPCDecoder,
    DEMHypergraph,
    JointCircuitDecoderOptimizer,
    NoiseModelConfig,
    build_bivariate_bicycle_code,
    compile_projective_encoding_circuit,
)

# 1. Construct a custom Bivariate Bicycle code (e.g., [[72, 12, 6]]: ell=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2)
code = build_bivariate_bicycle_code(
    ell=6,
    m=6,
    a_terms=[(3, 0), (0, 1), (0, 2)],
    b_terms=[(0, 3), (1, 0), (2, 0)],
    name="Custom-BB-72",
    nominal_distance=6,
)
print(code.summary())

# 2. Run two-stage joint fault-tolerant circuit & low-complexity decoder optimization
optimizer = JointCircuitDecoderOptimizer(
    code,
    CoDesignConfig(
        encoding_mode="projective",
        basis="Z",
        rounds=3,
        noise_model="si1000",
        reference_p=0.002,
        stage1_budget=40,
        stage2_decoder_trials=6,
        validation_shots=1000,
    ),
)
result = optimizer.run()
print("Co-design summary:", result.summary_dict())

# 3. Compile a noisy Stim circuit with the co-designed schedule and decode syndrome batches
circuit = compile_projective_encoding_circuit(
    code,
    result.optimized_schedule,
    rounds=3,
    basis="Z",
    noise=NoiseModelConfig(p=0.0015, model="si1000"),
)
dem_graph = DEMHypergraph.from_stim_dem(
    circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
)
decoder = CoDesignedQLDPCDecoder(dem_graph, config=result.optimized_decoder_config)

sampler = circuit.compile_detector_sampler(seed=42)
dets, obs = sampler.sample(shots=2000, separate_observables=True)
preds, telemetry = decoder.decode_batch(dets.astype(np.uint8), workers=4)

block_ler = float(np.mean(np.any(preds != obs.astype(np.uint8), axis=1)))
print(f"Block LER = {block_ler:.4e}")
print(f"Pure O(|E|) BP convergence rate = {100 * telemetry.pure_bp_convergence_rate:.2f}%")
print(f"Localized cluster size percentiles = {telemetry.cluster_percentiles()}")
```

---

## 6. Benchmark Results on BB-36 under SI1000 Circuit-Level Noise

<p align="center">
  <img src="results/bb_36_projective_si1000.png" alt="Getqldpc Circuit-Decoder Co-Design Benchmark on BB-[[36,4,6]]" width="960" />
</p>

The tables below summarize the [v0.1.0 benchmark](results/bb_36_projective_si1000.md) with three rounds of projective preparation and syndrome extraction under `SI1000` noise. The archived report undercounted $W_4$. Recounting the same merged DEMs with v0.1.1 gives **1,512 baseline quartets and 0 optimized quartets** at $p=0.00175$. The Monte Carlo data below come from the original run.

### 6.1 Spacetime DEM Topology and Fitted Effective Distance Comparison

| Evaluation Pipeline | CNOT Depth | Merged DEM Hyperedges | Total DEM 4-Cycles | Probability-Weighted $C_4$ Score | Fitted Effective Distance $d_{\mathrm{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Circuit + Flooding `BP-OSD` | 12 | 3,492 | 935,262 | `8.14e-02` | **3.99** (distance collapse) |
| Baseline Circuit + Flooding `BP-LSD` | 12 | 3,492 | 935,262 | `8.14e-02` | **3.88** (distance collapse) |
| **Co-Designed Circuit + `Cycle-Relay-LSD`** | **7 (-41.7%)** | **3,726** | **365,832 (-60.9%)** | **`4.58e-02`** | **6.17 (full nominal distance 6 restored)** |

### 6.2 Low-Noise Accuracy and Tail-Complexity Comparison (`p = 0.001` & `p = 0.002`)

| Evaluation Pipeline | Physical Error Rate $p$ | Block LER (95% Wilson CI) | Pure `O(\|E\|)` BP Convergence | Mean Iterations | p99 / Max Elimination Matrix Columns |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline + Flooding `BP-OSD` | `0.0010` | `1.93e-02` (`[1.50e-02, 2.49e-02]`) | 78.30% | 8.81 | `3492 / 3492` |
| Baseline + Flooding `BP-LSD` | `0.0010` | `2.27e-02` (`[1.79e-02, 2.86e-02]`) | 78.30% | 8.81 | `203 / 3492` |
| **Co-Designed + `Cycle-Relay-LSD`** | **`0.0010`** | **`6.67e-04`** (`[1.83e-04, 2.43e-03]`) | **98.70%** | **4.26** | **`25 / 27`** |
| Baseline + Flooding `BP-OSD` | `0.0020` | `7.90e-02` (`[6.80e-02, 9.16e-02]`) | 56.25% | 15.90 | `3492 / 3492` |
| Baseline + Flooding `BP-LSD` | `0.0020` | `8.55e-02` (`[7.40e-02, 9.86e-02]`) | 56.25% | 15.90 | `196 / 255` |
| **Co-Designed + `Cycle-Relay-LSD`** | **`0.0020`** | **`8.67e-03`** (`[5.92e-03, 1.27e-02]`) | **95.53%** | **9.45** | **`140 / 204`** |

---

## 7. Decoder Performance in v0.2.0

On BB-36 at `p = 0.002`, v0.2.0 delivered **1.24× the throughput with one worker** and **4.34× with four workers** compared with v0.1.1. All three configurations produced identical logical predictions on all 9,216 sampled shots. BP iteration totals, convergence counts and cluster sizes also matched. The last column counts logical failures against Stim's simulated observables for each configuration.

| Physical error rate | v0.1.1, 1 worker (µs/shot) | v0.2.0, 1 worker (µs/shot) | Speedup | v0.2.0, 4 workers (µs/shot) | Speedup | Block failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 392.3 | 326.6 | 1.20× | 91.0 | 4.31× | 0 / 3,072 |
| 0.002 | 953.1 | 768.9 | 1.24× | 219.7 | 4.34× | 30 / 3,072 |
| 0.003 | 1806.7 | 1413.1 | 1.28× | 386.5 | 4.67× | 81 / 3,072 |

The decoder processes 64 shots per block and retains posterior vectors only for shots that need post-processing. It reuses BP scratch space, updates the residual syndrome through sparse adjacency lists and unpacks only the columns used in the OSD sweep. In a separate 1,024-shot run at `p = 0.002` with seed 25221, peak allocations tracked by `tracemalloc` fell from **33.25 MiB** to **0.54 MiB** with one worker and **1.49 MiB** with four. This measures allocations during decoding only. Total process memory also includes the input, graph, runtime and native allocations outside the tracer.

The default is one worker. Use `--workers 4` or `decoder.decode_batch(syndromes, workers=4)` to run independent blocks concurrently. Reports separate decoding time (`decode_us_per_shot`) from the full sampling and evaluation loop (`us_per_shot`). The new `shot_max_cluster_p99` includes a zero for every shot that needed no elimination.

### Measurement and reproduction

- **Workload** — BB-36, projective Z preparation, three rounds, SI1000 noise. Both versions used the [archived schedule and decoder settings](results/bb_36_projective_si1000_optimization_trace.json), including four-cycle damping of 0.12. The timing comparison excludes tuning.
- **Method** — Each noise point used three seeds and 1,024 shots per seed. Each decoder processed the same pre-sampled inputs three times per seed after warm-up. The table reports median wall time per shot over nine batch timings, including worker startup. The script rotates execution order and checks each timed result against v0.1.1.
- **Machine** — Intel Core i9-14900KF on Windows 11, process restricted to logical CPUs 0, 2, 4 and 6 (mask `0x55`), Python 3.12.13, Numba 0.68.1, NumPy 2.5.5, Stim 1.16.0. Timing varies with hardware and system load.

Run the [comparison](benchmarks/compare_decoder.py) from the v0.2.0 checkout with a trusted v0.1.1 wheel, then [render the figure](benchmarks/plot_decoder_comparison.py). These commands replace the [raw timings](results/decoder_v020.json) and [figure](results/decoder_v020.png) in your checkout.

```bash
uv run python benchmarks/compare_decoder.py --baseline /path/to/getqldpc-0.1.1-py3-none-any.whl
uv run python benchmarks/plot_decoder_comparison.py
```
