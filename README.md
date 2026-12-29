<p align="center">
  <img src="docs/assets/logo.png" alt="Getqldpc" width="880" />
</p>

# Getqldpc · Fault-Tolerant QLDPC Circuit Synthesis & Low-Complexity Decoder Co-Design Framework

**`Getqldpc`** is an end-to-end research framework for **Quantum Low-Density Parity-Check (QLDPC) fault-tolerant encoding/syndrome-extraction circuit synthesis and degeneracy-breaking low-complexity message-passing decoder co-design**, aimed at simultaneously **suppressing logical error rates (LER), eliminating effective circuit-distance collapse, and reducing worst-case linear-algebraic decoding latency**.

Rather than treating fault-tolerant gate scheduling and belief-propagation decoding as isolated stages, `Getqldpc` searches over parallel CNOT schedule manifolds and sparse coherent encoding pivot spaces that strictly satisfy Heisenberg ancilla non-entanglement invariants. Using the **low-weight hook logical trap spectrum (64-bit Zobrist $W_1\text{–}W_4$ census)** and **probability-weighted 4-cycle distribution** of the spacetime Detector Error Model (DEM) hypergraph as an analytical bridge, it performs two-stage closed-loop joint optimization together with a **cycle-aware horizontally layered serial `Cycle-Relay-LSD` decoder**.

**New in v1.2.0** — [Continuous decoding and BB-288](#17-continuous-decoding-and-finite-size-scaling-in-v120) adds adaptive lookahead, optional reverse-order recovery and a streaming API that can start before the final round is known. The 12-round adaptive decoder with retries reduced block failures by **9.7%** versus v1.1 W6, at **43.9% higher decoding time**. The four-way comparison below separates the effects of changing width and retrying.

<p align="center">
  <img src="results/continuous_v120/comparison.png" alt="Paired logical failures, adaptive width use and decode time at fixed and adaptive window widths for four BB codes" width="1150" />
</p>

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
8. [Four-Cycle Damping in v0.3.0](#8-four-cycle-damping-in-v030)
9. [Adaptive Decoding in v0.4.0](#9-adaptive-decoding-in-v040)
10. [Decoder Accuracy in v0.5.0](#10-decoder-accuracy-in-v050)
11. [Fast BP Corrections and Damping in v0.6.0](#11-fast-bp-corrections-and-damping-in-v060)
12. [Logical-Class Posteriors in v0.7.0](#12-logical-class-posteriors-in-v070)
13. [Calibrated Decoding in v0.8.0](#13-calibrated-decoding-in-v080)
14. [Cross-Size Risk and Fixed-Budget Search in v0.9.0](#14-cross-size-risk-and-fixed-budget-search-in-v090)
15. [Low-Noise Memory Decoding in v1.0.0](#15-low-noise-memory-decoding-in-v100)
16. [Refined Decoding and Sliding Windows in v1.1.0](#16-refined-decoding-and-sliding-windows-in-v110)
17. [Continuous Decoding and Finite-Size Scaling in v1.2.0](#17-continuous-decoding-and-finite-size-scaling-in-v120)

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
- **Structured QLDPC Code Families & 8 Built-in Benchmark Presets**:
  - Supports **Bivariate Bicycle (BB)** codes over $\mathbb{F}_2[C_\ell \times C_m]$ for arbitrary group-algebra polynomials $A(x,y), B(x,y)$, **Hypergraph Product (HGP)** codes from arbitrary classical parity-check pairs $(H_1, H_2)$, and 1D circulant **Generalized Bicycle (GB)** codes.

| Preset Key (`--code`) | Code Name | Parameters `[[n, k, d]]` | Check Counts `(m_X, m_Z)` | Max Check Weight | Primary Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bb_18` | `BB-[[18,4,4]]` | `[[18, 4, 4]]` | `(9, 9)` | 6 | Fast unit testing & $W_3/W_4$ hook-error demonstration |
| `bb_36` | `BB-[[36,4,6]]` | `[[36, 4, 6]]` | `(18, 18)` | 6 | Medium-scale closed-loop co-design & distance recovery |
| `bb_72` | `BB-[[72,12,6]]` | `[[72, 12, 6]]` | `(36, 36)` | 6 | IBM *Nature* 2024 high-rate biplanar benchmark code |
| `bb_90` | `BB-[[90,8,10]]` | `[[90, 8, 10]]` | `(45, 45)` | 6 | Distance-10 hook-error resilience benchmark |
| `bb_144` | `BB-[[144,12,12]]-Gross` | `[[144, 12, 12]]` | `(72, 72)` | 6 | Flagship IBM Gross code high-rate fault-tolerant memory |
| `bb_288` | `BB-[[288,12,18]]` | `[[288, 12, 18]]` | `(144, 144)` | 6 | Held-out transfer and continuous memory |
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

   Variables with $c_4(e)=0$ retain the original NMS gain. Positive damping reduces the gain on other variables. The [ablation study](#8-four-cycle-damping-in-v030) tests how this affects convergence and logical accuracy.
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
  - Adaptive early-stopping Monte Carlo sampling with **Wilson 95% binomial confidence intervals**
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
│       ├── codes.py                # BB / HGP / GB structured QLDPC constructors & 8 benchmark presets
│       ├── encoding.py             # Heisenberg commutativity verifier, edge coloring/depth-7 schedules & Stim compilers
│       ├── dem_analysis.py         # Spacetime DEM hypergraph extraction, 4-cycle spectrum & 64-bit Zobrist census
│       ├── decoder.py              # Cycle-aware horizontally layered serial Cycle-Relay-LSD & BP-OSD decoders
│       ├── codesign.py             # Two-stage closed-loop co-design optimizer (JointCircuitDecoderOptimizer)
│       ├── benchmark.py            # Multi-rate Monte Carlo evaluation, Wilson CIs, d_eff fitting & plotting
│       ├── ablation.py             # Fixed-budget circuit × decoder study and recorded-shot replay
│       ├── ablation_stats.py       # Paired risk differences, intervals, tests and Holm correction
│       ├── ablation_plot.py        # Error-rate heatmaps and paired intervals
│       ├── adaptive_plot.py        # Adaptive timing, accuracy and BP screening comparison
│       ├── bp_review.py            # Bounded same-syndrome search and logical-class scoring
│       ├── shortlist.py            # Prior-adjusted column selection and packed OSD
│       ├── accuracy_plot.py        # Three-version timing and accuracy comparison
│       ├── guarded_plot.py         # Fast review outcomes and isolated damping effects
│       ├── posterior.py            # Local BP candidates and logical-class probabilities
│       ├── posterior_osd.py        # Class masses on a packed OSD list
│       ├── posterior_plot.py       # Three-version accuracy and timing comparison
│       ├── adaptive_list.py        # Initial OSD risk and selective list expansion
│       ├── calibrated_plot.py      # Held-out code and noise comparison
│       ├── transfer.py             # Cross-size and distance-conditioned risk, OSD expansion and retries
│       ├── scaling.py              # Finite-size crossings and effective distance fits
│       ├── transfer_plot.py        # SI1000 curves, paired outcomes and risk diagnostics
│       ├── memory_plot.py          # Error changes and timing by syndrome round count
│       ├── memory_risk_plot.py     # Predicted and observed initial-list risk on BB-144
│       ├── refinement.py           # Reverse BP and two alternative OSD rankings
│       ├── refined_plot.py         # Paired outcomes and scaling comparisons
│       ├── window.py               # Streaming detector blocks and committed observable frames
│       ├── continuous.py           # Reusable local models, adaptive lookahead and prefix commits
│       ├── finite_size.py          # Joint binomial scaling model and fit diagnostics
│       ├── continuous_plot.py      # Window ablation and fixed-round scaling figures
│       └── cli.py                  # getqldpc command-line interface entry point
├── tests/
│   ├── test_ablation.py            # Sampling, decoder controls and offline replay
│   ├── test_ablation_stats.py      # Published intervals and sparse paired counts
│   ├── test_adaptive_*.py          # Residual feedback, local budgets, risk metrics and replay
│   ├── test_accuracy_*.py          # Three-version study, adaptive controls and consistency
│   ├── test_guarded_*.py           # Review thresholds, alternative evidence and paired controls
│   ├── test_posterior_*.py         # Class probabilities, OSD enumeration and study checks
│   ├── test_calibrated_*.py        # Calibration, expansion, held-out transfer and replay
│   ├── test_transfer_*.py          # Transfer risks, sampling, budgets, replay and CLI
│   ├── test_memory_*.py            # Distance calibration, ranking retries and multi-round replay
│   ├── test_refined_*.py           # Independent recovery, scaling, timings and archive checks
│   ├── test_window.py              # Causal commits, boundary consistency and full-width equivalence
│   ├── test_continuous*.py         # Streaming, global parity, retries and archive integrity
│   ├── test_finite_size.py         # Synthetic crossings, rejected fits and likelihood intervals
│   ├── test_rank_speed.py          # Sparse pivot updates and class table limits
│   ├── test_bb36_timing.py         # Three-version timing protocol
│   ├── test_ordered_rref.py        # Packed elimination with arbitrary column order
│   ├── test_scaling.py             # Log-link fits, sparse data and crossing guards
│   ├── test_serial_gain.py         # Fixed-gain and sparse residual equivalence
│   ├── test_bp_review.py           # Alternative logical classes, prior mass and ties
│   ├── test_shortlist.py           # Reachability, word boundaries and column selection
│   ├── test_shot_trace.py          # Per-shot diagnostics across worker counts
│   ├── test_getqldpc_suite.py      # Algebra, commutativity and end-to-end co-design
│   ├── test_decoder_batch.py       # Batch, worker and single-shot equivalence
│   ├── test_local_postprocessing.py  # Sparse residuals, cluster selection and OSD windows
│   ├── test_dem_census.py          # W3/W4 counts, probabilities and screening limits
│   ├── test_optimizer_regressions.py  # Decoder trial budgets and coherent baseline consistency
│   └── test_v020_optimizations.py  # Serial BP invariance, native LSD, census & CLI regressions
├── benchmarks/                     # Version comparison, plotting and Relay seed checks
└── results/                        # Pre-computed benchmark reports, optimization traces & comparison figures
    ├── ablation_v030/              # BB-36 experiment and BB-72 transfer check
    ├── adaptive_v040/              # Calibration, held-out timings, failure analysis and replay data
    ├── accuracy_v050/              # Version comparison, ablations and independent fast BP check
    ├── guarded_v060/               # Fast BP decisions, damping controls and paired shots
    ├── posterior_v070/             # Calibration, paired outcomes and probability diagnostics
    ├── calibrated_v080/            # Frozen fit, paired shots, risk diagnostics and expansion ablation
    ├── transfer_v090/              # Cross-size sweep, equal-budget rankings and scaling estimates
    ├── memory_v100/                # Low-noise fixed and distance-scaled runs, paired shots and risk scores
    ├── refined_v110/               # SI1000 sweep, BB-36 timings, streaming frames and replay data
    ├── continuous_v120/            # Matched 12-round decoding, long streams and BB-288 scaling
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
| `--refined` | Flag | Off | Add v1.1.0 Refined Relay-LSD on BB-36/72/90/144/288. BB-288 uses the BB-144 risk fit. For adaptive windows use the [streaming API](#174-stream-a-record-and-reproduce-the-results). |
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
| **Co-Designed Circuit + `Cycle-Relay-LSD`** | **7 (-41.7%)** | **3,726** | **365,832 (-60.9%)** | **`4.58e-02`** | **6.17** |

The historical fit used three noise points after excluding the lowest point with only two failures. The fitted slope alone cannot establish the circuit distance.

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

<p align="center">
  <img src="results/decoder_v020.png" alt="BB-36 decoder time and peak traced allocations for v0.1.1 and v0.2.0 with one and four workers" width="960" />
</p>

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

---

## 8. Four-Cycle Damping in v0.3.0

**Does the four-cycle penalty improve Relay-LSD?** Across eight BB-36 schedules and two noise levels, none of the 16 paired comparisons showed a significant reduction in block logical error rate (LER) after Holm correction. At `p = 0.003`, two schedules showed significant increases. Mean BP iterations rose on all 16 cells. Keep zero damping in the validation grid and evaluate each schedule on held-out samples.

<p align="center">
  <img src="results/ablation_v030/comparison.png" alt="BB-36 block error rates for eight schedules and six decoders, with paired intervals for the effect of four-cycle damping" width="1050" />
</p>

### 8.1 Crossed experiment

The [BB-36 comparison figure](results/ablation_v030/comparison.png) shows a complete matrix of 96 settings. The baseline has 12 CNOT layers. The seven depth-7 schedules include the [archived BB-36 order](results/decoder_v020.json), the earlier pilot control (pool index 8015) and five additional orders drawn without replacement from the 8,496 legal schedules. The `D7-` suffix is a zero-based pool index. The study fixes schedules and decoder parameters before sampling.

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

**Statistical scope.** The [full report](results/ablation_v030/report.json) gives Wilson intervals for individual LERs and pointwise Newcombe method 10 intervals for paired differences. Exact two-sided McNemar tests compare discordant failures. On Pilot D7, 143 shots failed only with C₄ and 85 only with Off. Holm correction covers the 16 primary comparisons together. A separate family covers the 32 comparisons of C₄ against Mean and Shuffle. None of those 32 passed the 0.05 threshold. The pointwise intervals can exclude zero even when a corrected test is inconclusive. Lack of significance does not establish equivalence.

An exploratory inverse-variance Cochran Q test compares the damping effects across the seven depth-7 schedules. Adjusting across both noise levels gives p = 0.291 at `p = 0.002` and p = 0.04998 at `p = 0.003`. The second result is borderline. The code skips this approximation if any schedule has fewer than ten discordant shots in either direction. Inference is conditional on the fixed Relay weights and the single stratified permutation.

**Relay seed check.** The pilot's apparent benefit on order 8015 did not repeat. Holding the new shots fixed, [reusing the three earlier Relay seeds](results/ablation_v030/relay_seeds.json) gave 23, 43 and 50 more failures with C₄. On the archived order the differences were +21, −5 and +22. These repeated decodes reuse inputs and do not add independent shots.

### 8.2 Transfer to BB-72

A separate [BB-72 run](results/ablation_v030/bb72/report.json) used the same three fixed orders with 4,096 shots each at `p = 0.003`. Damping increased LER on the archived and pilot orders by 0.708 and 0.610 percentage points, respectively. Holm-adjusted p-values across these three tests were 0.000245 and 0.00525. This check covers one noise level and one basis.

<p align="center">
  <img src="results/ablation_v030/bb72/comparison.png" alt="BB-72 transfer check on the baseline, archived and pilot schedules" width="1000" />
</p>

### 8.3 Replay and reproduction

The [BB-36 archive](results/ablation_v030/shots.npz) and [BB-72 archive](results/ablation_v030/bb72/shots.npz) contain the bit-packed detector inputs, true observables and predictions, plus each exit stage, BP iteration count and maximum cluster size. Replay checks the archive checksum, rebuilds the graph and re-decodes the recorded inputs without resampling. The full failure replay verified **36,032 BB-36 and 4,922 BB-72 decoder failures**. Multiple methods can fail on the same shot.

For BB-36 C₄, 191 failures exited after initial BP, 325 after Relay and 2,667 after post-processing. This breakdown describes where difficult cases ended. It does not attribute the errors to that stage.

```bash
# Re-decode all recorded failures. Add --all-shots to include successes.
uv run getqldpc-ablation replay --output-dir results/ablation_v030 --workers 8
uv run getqldpc-ablation replay --output-dir results/ablation_v030/bb72 --workers 8

# Pilot D7, p = 0.003. Off succeeds on shot 39 and C4 succeeds on shot 145.
uv run getqldpc-ablation replay --output-dir results/ablation_v030 --cell 10 --shot 39
uv run getqldpc-ablation replay --output-dir results/ablation_v030 --cell 10 --shot 145

# Repeat the experiments in fresh directories. The run command also plots the figure.
uv run getqldpc-ablation run --workers 12 --output-dir results/my_ablation
uv run python benchmarks/check_relay_seeds.py --workers 10 --output-dir results/my_ablation
uv run getqldpc-ablation run --code bb_72 --extra-d7 0 --p-values 0.003 --seeds 4 --shots-per-seed 1024 --seed 723020 --workers 8 --output-dir results/my_ablation/bb72
uv run getqldpc-ablation plot --output-dir results/my_ablation
```

Cell and shot indices start at zero. Filter by `--method c4` to replay one decoder. In Python, `decoder.decode_batch(syndromes, trace=True)` adds ordered `shot_stages` (0 for BP, 1 for Relay, 2 for post-processing) and `shot_iterations` to the usual telemetry. Tracing defaults to off. Each report records the package versions, schedules, seeds and settings. Fresh sampling may vary across platforms and Stim versions.

---

## 9. Adaptive Decoding in v0.4.0

**When to use it.** The adaptive preset reduced batch decoding time in all five held-out cases. The strongest accuracy control, v0.3.0 Relay-LSD with four-cycle damping off, had fewer failures in four cases. Keep that control when selecting a schedule. Use `--adaptive` to add the new decoder to a benchmark without changing the optimizer or its search budget.

<p align="center">
  <img src="results/adaptive_v040/comparison.png" alt="Matched decoding times, changes in block logical error rate with paired intervals, and BP risk recall and precision across five circuits" width="1050" />
</p>

### 9.1 What changes during decoding

- **Dynamic four-cycle damping.** Each serial BP leg starts at the ordinary NMS gain of 0.85. Every three sweeps the decoder counts unsatisfied checks. The first checkpoint establishes a reference. A checkpoint that fails to beat the best count triggers one sweep with the cycle-weighted gain from [Section 1.4](#14-cycle-aware-horizontally-layered-serial-cycle-relay-lsd-decoder), using β = 0.06. A second consecutive stall hands off to the next Relay leg or LSD. Improvement clears the stall. The original iteration caps remain in place.
- **BP convergence screening.** A valid syndrome can still give the wrong logical bits. Screen Relay exits and initial BP exits taking at least 10 iterations. For the accepted hard decision $x$, flag a prior cost $\sum_j x_j L_j \geq \sum_j p_j L_j$, where $p_j$ is the DEM prior and $L_j$ its log-likelihood ratio. Only evaluation uses the observed logical bits. The flag never changes a prediction.
- **Adaptive LSD budget.** For local matrices with up to 64 columns, repeatedly solve checks with one unknown. A proven conflict requires further cluster growth. A fully determined and consistent assignment gives the unique solution. Both outcomes skip Gaussian elimination. Every unresolved or larger matrix retains the full OSD search, with the usual global fallback.

```python
from getqldpc import CoDesignedQLDPCDecoder, make_adaptive_relay_lsd_config

# Reuse dem_graph and dets from Section 5.
cfg = make_adaptive_relay_lsd_config()
decoder = CoDesignedQLDPCDecoder(dem_graph, cfg, seed=403000)
try:
    pred, stats = decoder.decode_batch(dets, workers=8, trace=True)
    print(stats.shot_bp_risk, stats.shot_damped_sweeps)
    print(stats.local_eliminations, stats.local_solves_skipped)
finally:
    decoder.close()
```

Set `cycle4_damping=0` with a positive window for early handoff alone, or `cycle4_window=0` for static gain. Set `bp_risk_threshold=0` to disable screening and `adaptive_lsd=False` for full local elimination. The CLI writes diagnostics to Markdown and the per-point `adaptive_diagnostics` JSON field. Routine CLI timing includes the trace needed for screening metrics.

### 9.2 Paired comparison with v0.3.0

The [calibration sweep](results/adaptive_v040/calibration.json) tested ten window and gain combinations on 4,096 BB-36 shots at `p = 0.003` on the archived order. The selected setting had 96 failures, compared with 110 with damping off. We froze it before generating **40,960 new shots**. Each row below uses four independent batches of 2,048 shots, shared across methods. All runs use projective Z preparation, three rounds of SI1000 noise, depth 7, BP message damping 0.20 and the same four Relay legs. The schedules come from [the v0.3.0 study](#8-four-cycle-damping-in-v030).

| Code and schedule | p | v0.3 off | v0.3 fixed β = 0.12 | Handoff only | Adaptive | Δ LER, percentage points [95% CI] | Holm p | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BB-36 Archived | 0.002 | 51 | 56 | 56 | 58 | +0.085 [−0.046, +0.223] | 0.743 | 1.27× |
| BB-36 Archived | 0.003 | 206 | 227 | 205 | 228 | +0.269 [+0.032, +0.511] | 0.158 | 1.33× |
| BB-36 Pilot | 0.003 | 255 | 268 | 257 | 247 | −0.098 [−0.365, +0.168] | 1.000 | 1.27× |
| BB-36 D7-290 | 0.003 | 228 | 275 | 231 | 246 | +0.220 [−0.047, +0.490] | 0.494 | 1.35× |
| BB-72 Archived | 0.003 | 132 | 144 | 128 | 134 | +0.024 [−0.158, +0.208] | 1.000 | 1.29× |

Counts are block failures out of 8,192. Δ is adaptive minus v0.3 off. The [comparison figure](results/adaptive_v040/comparison.png) shows pointwise paired Newcombe intervals. Exact two-sided McNemar tests use Holm correction across the five cases. The five comparisons against handoff only form a second family. Neither family had an adjusted p-value below 0.05. This does not establish equivalence. Across this particular mix of cases, off had 872 failures (2.129%), fixed damping 970 (2.368%), handoff only 877 (2.141%) and adaptive 913 (2.229%).

**Where the savings came from.** Mean BP iterations fell from 13.36 to 10.51 with early handoff and to 10.22 with pulses. The full preset shortened 18,317 BP legs and applied 29,721 damped sweeps on 9,977 shots. Relative to handoff alone, pulses rescued 158 shots and introduced 194 failures. The larger part of the iteration reduction came from handing off early.

**Elimination budget.** A fifth control, `full_lsd`, used the same dynamic BP with screening and peeling disabled. Peeling skipped 4,667 of 11,129 local eliminations (41.9%) and reduced the total columns sent to local elimination from 311,077 to 280,044 (10.0%). Both paths used 33 global fallbacks. The logical predictions, exit stages, iteration counts, damped sweeps and maximum cluster sizes matched on every shot. The counts measure the amount of work. The timing below covers the entire decoder.

**Timing protocol.** The [version comparison](benchmarks/compare_adaptive.py) loads both reference configurations from the actual v0.3.0 wheel. We measured warm `decode_batch` calls with tracing disabled on an Intel Core i9-14900KF running Windows 11, with eight workers on logical CPUs 0, 2, …, 14. Each of four batches ran twice in opposite orders. Speedup divides the median of the eight v0.3 off times by the corresponding adaptive median. Sampling, compilation and correctness checks were outside the timer. The [report](results/adaptive_v040/report.json) includes every timing, the baseline wheel digest, settings, versions and paired counts. These are batch throughput measurements on one host.

### 9.3 Failure mechanisms and replay

The [exit analysis](results/adaptive_v040/failures.json) separates **wrong BP convergence** from **failure after post-processing**. Compared with v0.3 off, adaptive rescued 189 shots and introduced 230 failures. Of the latter, 212 exited through post-processing. Even when both paths reached post-processing, 140 shots improved and 152 regressed. An exit labels where the decoder finished. It cannot establish which operation caused the error.

| Adaptive exit | Shots | Logical failures | Risk flags | Failures flagged |
|---|---:|---:|---:|---:|
| Initial BP | 32,259 | 99 | 668 | 15 |
| Relay BP | 4,562 | 114 | 3,363 | 110 |
| Post-processing | 4,139 | 700 | — | — |

Among the 36,821 BP and Relay exits, 213 were logically wrong (0.58%). The screen caught 125 of them (**58.7% recall**) with 3,906 false alarms (**3.10% precision**). Of 88 misses, 84 converged before iteration 10. Flags help prioritize replay, but most flagged outputs were correct. Early incorrect convergence and the 700 post-processing failures remain open problems.

The [shot archive](results/adaptive_v040/shots.npz) adds per-shot risk flags and pulse counts to the v0.3 replay data. In cell 1, shot 776 is a flagged Relay failure after 41 iterations. Shot 37 is an unflagged initial BP failure after three iterations. Pulses change the outcome from success to failure on shot 101 and from failure to success on shot 584 compared with handoff alone.

```bash
# Try the extra pipeline on a newly optimized circuit.
uv run getqldpc --adaptive --code bb_36 --workers 8 --output-dir results/my_run

# Replay the 4,545 recorded failures across five configurations, or inspect one shot.
uv run getqldpc-ablation replay --output-dir results/adaptive_v040 --workers 8
uv run getqldpc-ablation replay --output-dir results/adaptive_v040 --cell 1 --shot 776
uv run getqldpc-ablation plot --output-dir results/adaptive_v040
uv run python benchmarks/analyze_adaptive.py --output-dir results/adaptive_v040

# Repeat the study in a new folder using a trusted v0.3.0 wheel.
uv run python benchmarks/calibrate_adaptive.py --workers 8 --output-dir results/my_adaptive
uv run python benchmarks/compare_adaptive.py --baseline getqldpc-0.3.0-py3-none-any.whl --workers 8 --output-dir results/my_adaptive
uv run python benchmarks/analyze_adaptive.py --output-dir results/my_adaptive
```

The comparison uses the frozen preset independently of any new calibration result. Replay uses stored samples and requires only v0.4.0. Fresh Stim samples and throughput can vary across environments.

---

## 10. Decoder Accuracy in v0.5.0

**Can we reduce logical errors while keeping the throughput gain?** On 40,960 fresh matched shots, the v0.5.0 preset produced 692 block failures (1.689%), compared with 835 (2.039%) on v0.3.0 and 856 (2.090%) on v0.4.0. The relative reductions were **17.1% and 19.2%** for this mix of circuits. Every case ran faster. Three of the five cases had significantly fewer failures against both references after correction for multiple testing.

<p align="center">
  <img src="results/accuracy_v050/comparison.png" alt="Block logical error rate, median batch decoding time per shot and paired 95% intervals for v0.5.0 against v0.3.0 and v0.4.0" width="1100" />
</p>

### 10.1 What the decoder checks

1. **Fast BP convergence.** A correction can reproduce the measured syndrome and still predict the wrong logical bits. The decoder looks for three or four active, high-prior faults in a connected component of degree-three DEM columns. It searches for disjoint replacements of equal or smaller weight with exactly the same detector parity. It sums relative prior odds within each logical class, including the original solution. A different class must win outright to change the decision. Ties retain the original correction. No observed logical label enters the decoder.
2. **Selective four-cycle damping.** Every two sweeps, compare the number of unsatisfied checks with the best count in the current leg. Only a strict rise on the first stalled checkpoint triggers a single damped sweep (β = 0.03). A flat count does not trigger a pulse. Two consecutive stalls hand off to the next leg or post-processing. The preset allows two Relay legs.
3. **Bounded post-processing.** Rank DEM columns by posterior LLR plus prior LLR. Try packed OSD-CS on the 256 lowest-scoring columns, retaining every detector row and using the original prior cost for candidate selection. The pair search covers the first 64 free columns. If the selected columns cannot span the syndrome, fall back to adaptive LSD. The same logical-class review also applies to Relay and post-processing outputs.

The [review implementation](src/getqldpc/bp_review.py) restricts the prior LLR to within 1.4 of the graph minimum and limits each eligible detector to eight selected neighbors. It skips oversized searches. These choices keep the review local and can miss other logical classes. A flag means that a competing class exists. A change can help or hurt.

### 10.2 Three-version experiment

The v0.4.0 archives informed development. A separate [5,120-shot calibration](results/accuracy_v050/calibration.json) compared seven schedules for BP updates. The selected setting and its no-pulse control tied at 107 failures. The selected setting took 37,422 iterations versus 37,554. We froze the preset before the final experiment.

Each row uses **8,192 shots** from four new Stim seeds. All six configurations see the same four batches. These are projective Z-basis circuits with three rounds of SI1000 noise and depth-7 schedules. The [comparison script](benchmarks/compare_accuracy.py) loads the actual v0.3.0 zero-damping decoder and v0.4.0 adaptive decoder from wheels. Fresh inputs explain why their counts differ from Section 9.

| Code and schedule | p | v0.3 failures | v0.4 failures | v0.5 failures | Speedup vs v0.3 / v0.4 | Holm p vs v0.3 / v0.4 |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 Archived | 0.002 | 47 | 43 | 32 | 1.70× / 1.39× | 0.0803 / 0.135 |
| BB-36 Archived | 0.003 | 220 | 230 | 169 | 1.98× / 1.53× | 5.84e−6 / 1.62e−8 |
| BB-36 Pilot | 0.003 | 230 | 226 | 183 | 1.99× / 1.61× | 0.00105 / 0.00210 |
| BB-36 D7-290 | 0.003 | 210 | 230 | 206 | 2.06× / 1.64× | 0.793 / 0.135 |
| BB-72 Archived | 0.003 | 128 | 127 | 102 | 1.91× / 1.58× | 0.00517 / 0.0153 |

The [figure](results/accuracy_v050/comparison.png) shows pointwise 95% paired Newcombe intervals for v0.5.0 minus each reference. Exact two-sided McNemar tests use Holm correction over ten version comparisons. The [report](results/accuracy_v050/report.json) includes every timing, package version, wheel digest, decoder configuration and paired failure count.

**Timing.** We warmed each decoder on all samples, rotated the starting version by batch and reversed the order on the second pass. The figure shows the median of eight timed `decode_batch` calls per version and case, divided by the batch size. Timing includes candidate review, with tracing off. It excludes graph construction, sampling, compilation and correctness checks. The host used Windows 11, an Intel Core i9-14900KF and eight workers on logical CPUs 0, 2, …, 14. Results measure throughput on this host. Mean BP iterations per shot fell from 13.26 on v0.3.0 and 10.10 on v0.4.0 to 6.67.

### 10.3 Where the improvement came from

The three controls below keep the other v0.5.0 settings fixed. Gains overlap and cannot be added together. The 15 per-case control comparisons form a separate Holm family.

| Control | Control failures | Rescued by v0.5 | Introduced by v0.5 | Cases with adjusted p < 0.05 |
|---|---:|---:|---:|---:|
| Skip the same-syndrome review | 709 | 36 | 19 | 0 / 5 |
| Disable pulses, retain early handoff | 738 | 143 | 97 | 0 / 5 |
| Replace the shortlist and wider OSD search with order-8 LSD | 850 | 220 | 62 | 4 / 5 |

The strongest evidence favors the **post-processing change**. The shortlist solved 5,929 of 5,969 post-processing cases and 40 required LSD. The effect of the damping pulses alone remains uncertain. The new preset used 17,688 damped sweeps, down from 29,157 on v0.4.0.

**Fast BP** means initial BP acceptance before iteration 10. Among 30,990 such decisions, the unreviewed decoder made 75 logical errors. Of 48 flags, 25 were true errors (52.1% precision, 33.3% recall). Review rescued 12 shots and introduced six failures, leaving 69. The Relay-only count went from 59 to 61. Keep these small discordant counts in mind when interpreting the overall improvement.

An [independent fast BP check](results/accuracy_v050/fast_bp.json) used another 262,144 shots at `p = 0.003`, equally split between the three BB-36 schedules and BB-72 Archived. Of 189,484 fast exits, the review flagged 415 and identified 208 of the original 528 errors (**50.1% precision, 39.4% recall**). Across 106 revised decisions it rescued 56, introduced 46 failures and left four wrong under both decisions. Fast BP failures fell to 518. The effect varied by schedule. No individual comparison passed Holm correction across the four tests. These samples are separate from the three-version comparison.

| Fast BP sample | Fast exits | Errors before → after review | Rescued / introduced |
|---|---:|---:|---:|
| BB-36 Archived | 49,580 | 132 → 129 | 15 / 12 |
| BB-36 Pilot | 48,993 | 82 → 83 | 14 / 15 |
| BB-36 D7-290 | 47,681 | 156 → 157 | 14 / 15 |
| BB-72 Archived | 43,230 | 158 → 149 | 13 / 4 |

### 10.4 Use and reproduce the results

```python
from getqldpc import CoDesignedQLDPCDecoder, make_accuracy_relay_lsd_config

# Reuse dem_graph and dets from Section 5.
dec = CoDesignedQLDPCDecoder(dem_graph, make_accuracy_relay_lsd_config(), seed=503000)
try:
    pred, stats = dec.decode_batch(dets, workers=8, trace=True)
    print(stats.review_ambiguous, stats.review_changed, stats.shortlist_solved)
    print(stats.shot_review_ambiguous, stats.shot_review_changed)
finally:
    dec.close()
```

The [archive](results/accuracy_v050/shots.npz) supports offline replay with v0.5.0. Cell 0, shot 2434 is a successful correction after six iterations. Shot 4526 is a harmful change after two. Compare `accuracy` and `unreviewed` on both. `--accuracy` adds the preset to the normal optimizer output and leaves the existing search space unchanged.

```bash
uv run getqldpc --code bb_36 --adaptive --accuracy --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/accuracy_v050 --cell 0 --shot 2434
uv run getqldpc-ablation replay --output-dir results/accuracy_v050 --cell 0 --shot 4526
uv run getqldpc-ablation replay --output-dir results/accuracy_v050 --workers 8 --all-shots
uv run getqldpc-ablation plot --output-dir results/accuracy_v050
```

For new timings, build trusted wheels from the [v0.3.0 source](https://github.com/GetlinDu/Getqldpc/tree/26b8952d2e107914b41ff10bb1cc291993c3246b) and [v0.4.0 source](https://github.com/GetlinDu/Getqldpc/tree/f4a91073a0d8e383a204a876e4ad2ac0e3a27fcb) with `uv build --wheel` in separate checkouts. Put both wheels in the v0.5.0 project root. Calibration records the search separately. The comparison and fast BP check use the frozen v0.5.0 preset. Fresh sampling can vary across Stim versions and CPU architectures.

```bash
uv run python benchmarks/calibrate_accuracy.py --workers 8 --output-dir results/my_accuracy
uv run python benchmarks/compare_accuracy.py --v030 getqldpc-0.3.0-py3-none-any.whl --v040 getqldpc-0.4.0-py3-none-any.whl --workers 8 --output-dir results/my_accuracy
uv run python benchmarks/check_fast_bp.py --workers 8 --output-dir results/my_accuracy
```

---

## 11. Fast BP Corrections and Damping in v0.6.0

The new `--guarded` preset made **75% fewer harmful changes** on 327,680 fresh paired shots. It also passed up 43 successful corrections. Block logical failures went from **5,724 (1.7468%) to 5,722 (1.7462%)**. This experiment supports using the guard when avoiding a harmful change matters. It does not establish an overall accuracy gain.

<p align="center">
  <img src="results/guarded_v060/comparison.png" alt="Harmful and successful fast BP changes, batch decoding time and paired effect of four-cycle damping on five BB circuits" width="1100" />
</p>

### 11.1 Which decisions change?

The guarded preset intervenes only when initial BP finishes in fewer than ten iterations and the [v0.5 review](#10-decoder-accuracy-in-v050) proposes a logical change. It keeps the same syndrome, BP trajectory, Relay weights and post-processing settings. It can veto an existing proposal. It never adds a new one.

**The decision rule.** The [review code](src/getqldpc/bp_review.py) considers both the original hard decision and the leading alternative. For each, pair a fault unique to that decision with a fault shared by both. Look for substitutions of one or two inactive columns that preserve both detector parity and logical bits. These additional representations contribute their relative prior odds to that class. The pair check is skipped above 32 shared faults. The proposed class must outweigh its strongest competitor by a factor **strictly greater than 1.10** after this adjustment. This is a local score. It does not enumerate the full posterior.

**Development data.** We reused the 262,144 shots from the [v0.5 fast BP study](results/accuracy_v050/fast_bp.json) for [calibration](results/guarded_v060/calibration.json). The original 106 revisions rescued 56 shots and introduced 46 failures. The 1.10 threshold alone gave 27 rescues and 12 harmful changes. Adding the pair check gave 34 and 11. We froze that rule before testing it on new samples.

### 11.2 Held-out comparison

Each row uses 65,536 shots with projective Z preparation, three rounds of SI1000 noise and depth-7 schedules. Each of four Relay seeds receives four independent 4,096-shot batches. All methods share the same inputs and weights within each block. The [comparison](benchmarks/compare_guarded.py) loads v0.5.0 from its wheel. The [report](results/guarded_v060/report.json) records versions, seeds, settings, per-batch results and timing samples.

Pairs show **v0.5.0 / v0.6.0**. Changes, harmful changes and rescues refer to fast exits only. Failures and time cover all shots.

| Code and schedule | p | Fast exits | Changes | Harmful | Rescued | All failures | µs per shot |
|:--|--:|--:|--:|--:|--:|--:|--:|
| BB-36 Archived | 0.002 | 58,104 | 8 / 0 | 5 / 0 | 3 / 0 | 310 / 308 | 51.5 / 49.0 |
| BB-36 Archived | 0.003 | 49,538 | 32 / 10 | 17 / 4 | 14 / 5 | 1,345 / 1,341 | 85.1 / 80.5 |
| BB-36 Pilot | 0.003 | 48,875 | 33 / 14 | 14 / 5 | 19 / 9 | 1,508 / 1,509 | 105.4 / 102.5 |
| BB-36 D7-290 | 0.003 | 47,800 | 38 / 10 | 16 / 4 | 22 / 6 | 1,498 / 1,502 | 94.2 / 89.9 |
| BB-72 Archived | 0.003 | 43,088 | 19 / 7 | 8 / 2 | 10 / 5 | 1,063 / 1,062 | 285.2 / 271.8 |
| **Total** | | **247,405** | **130 / 41** | **60 / 15** | **68 / 25** | **5,724 / 5,722** | |

**How to read the counts.** A harmful revision changes a correct fast BP output to a wrong one. A rescue changes a wrong output to the correct one. The denominator for the harmful share includes all revisions, including changes from one wrong output to another. With zero revisions the share is undefined. The [review analysis](results/guarded_v060/review.json) also reports the chance of harming an originally correct fast exit, Wilson intervals and a threshold-only control.

Across 246,765 originally correct fast exits, the guard reduced the risk of introducing an error from **0.0243% to 0.0061%**. Among actual revisions, the harmful share fell from **60/130 (46.2%, 95% CI 37.8–54.7%)** to **15/41 (36.6%, 23.6–51.9%)**. These estimates are imprecise. Of 89 withheld decisions, 45 avoided a failure, 43 lost a rescue and one remained wrong. The exact paired test for the net change on fast exits gave p = 0.915. No individual circuit had a significant change in overall block error rate.

**What did the pair check add?** Using only the 1.10 threshold rescued 17 shots and harmed 12. The pair check raised those counts to 25 and 15, leaving 630 fast errors compared with 635 for the threshold alone and 640 before any review.

**Throughput.** Median batch time per shot was 2.7–5.4% lower with v0.6.0 in this run. This small difference may reflect host variability. The [figure](results/guarded_v060/comparison.png) shows median microseconds per shot on an Intel Core i9-14900KF running Windows 11 with eight workers on logical CPUs 0, 2, …, 14. Each Relay block first warmed all methods. The first batch then ran twice with the method order reversed on the second pass and the starting position rotated across blocks. Each median covers eight `decode_batch` calls with tracing off. Sampling, decoder setup, compilation and result checks are excluded.

### 11.3 Does dynamic four-cycle damping help independently?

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

### 11.4 Reproduce and inspect a decision

```python
from getqldpc import CoDesignedQLDPCDecoder, make_guarded_relay_lsd_config

# Reuse dem_graph and dets from Section 5.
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

The [shot archive](results/guarded_v060/shots.npz) stores detector events, logical outcomes, predictions and traces. In cell 1 the guard prevented an error on shot 13802 (ratio 1.0738) and missed a rescue on shot 2064 (ratio 1.0820). Both fell just below the same cutoff. The replay commands below check all recorded failures and then inspect these two decisions.

```bash
uv run getqldpc --code bb_36 --accuracy --guarded --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/guarded_v060 --workers 8
uv run getqldpc-ablation replay --output-dir results/guarded_v060 --cell 1 --shot 13802
uv run getqldpc-ablation replay --output-dir results/guarded_v060 --cell 1 --shot 2064
uv run getqldpc-ablation plot --output-dir results/guarded_v060
```

For a new comparison, build a trusted wheel from the [v0.5.0 source](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) with `uv build --wheel` in a separate checkout. Put that wheel in the v0.6.0 project root. The following commands write to a fresh directory. New samples and timings may vary by environment.

```bash
uv run python benchmarks/calibrate_guarded.py --workers 8 --output-dir results/my_guarded
uv run python benchmarks/compare_guarded.py --v050 getqldpc-0.5.0-py3-none-any.whl --workers 8 --output-dir results/my_guarded
uv run python benchmarks/analyze_guarded.py --output-dir results/my_guarded
```

---

## 12. Logical-Class Posteriors in v0.7.0

Across 327,680 paired BB-36 and BB-72 shots, the posterior preset reduced block logical failures from **5,668 on v0.5.0 and 5,650 on v0.6.0 to 5,497**. Compared with v0.6.0, it rescued 19 more fast BP errors and introduced five fewer. Most of the overall gain came from post-processing.

<p align="center">
  <img src="results/posterior_v070/comparison.png" alt="Three-version comparison of fast BP rescues, harmful changes, total block failures and decoding times" width="1100" />
</p>

### 12.1 How the decoder scores a logical class

Different fault patterns can explain the same detector events. Let $S$ be the list of distinct patterns consistent with the observed syndrome, $L(e)$ the logical bits of pattern $e$, and $c_j$ the prior log odds of no fault versus a fault in DEM column $j$. Under the independent merged-column model, the decoder estimates

$$
\widehat P(\ell\mid s,S) =
\frac{\sum_{e\in S:\,L(e)=\ell} \exp(-\sum_j c_j e_j)}
     {\sum_{e\in S} \exp(-\sum_j c_j e_j)}.
$$

All weights use the physical priors. BP scores guide the search. The probability is conditional on the candidates the search found. Omitted patterns and circuit correlations can affect it.

- **[Fast BP](src/getqldpc/posterior.py)** runs only on initial BP exits before iteration 10. The search now admits two likely degree-three faults plus a third fault crossing the component boundary. It also retains the local three- and four-column search. For competing logical classes it expands each candidate with a syndrome-preserving pair substitution, removes duplicate physical solutions, and selects the highest-weight pattern in the winning class. A change requires the **best alternative class** to have probability **strictly above 0.54**. Other BP and Relay exits retain the v0.5 review.
- **[OSD](src/getqldpc/posterior_osd.py)** sums class weights on a 256-column shortlist over zero, single and pair assignments to free columns, plus triples among the first 20 free columns. If the representative costs more than 1.5 times the expected prior cost, a [second ranking](src/getqldpc/shortlist.py) triples the prior term in column selection and caps the pair window at 48. The lower-cost representative wins across lists, so overlapping lists do not get added together. More than 64 observables triggers the original minimum-cost OSD path. The legacy local review still runs after post-processing.
- **[Serial BP](src/getqldpc/decoder.py)** reuses the two outgoing magnitudes per check on uniform-gain sweeps. Batch decoding computes residual parity from active fault columns. The comparison checks that stages, iteration counts, damping counts and maximum cluster sizes match the controls on every shot.

**Development data.** We used the [v0.6 archive](results/guarded_v060) to develop the search, threshold and retry policy. On 247,405 fast exits, a [cutoff sweep](results/posterior_v070/calibration.json) gave 34 rescues and 19 harmful changes at 0.54 versus 27 and 15 at 0.55. We chose 0.54 to retain seven more rescues for four additional harms, then froze the settings for the following comparison.

### 12.2 Held-out results

The [benchmark](benchmarks/compare_posterior.py) loads the v0.5.0 and v0.6.0 presets from their wheels. Each case has 65,536 new shots with Z-basis projective preparation, three SI1000 rounds and a depth-7 schedule. Four Relay seeds each receive four independent batches of 4,096. Every decoder receives the same events and Relay weights within each block. The [full report](results/posterior_v070/report.json) includes wheel hashes, seeds, settings, per-case statistics and timing samples.

Values in each row are in release order, **v0.5.0 / v0.6.0 / v0.7.0**. Block failures and time cover all exits.

| Code and schedule | p | Block failures | Fast rescues | Fast harms | µs per shot |
|:--|--:|--:|--:|--:|--:|
| BB-36 Archived | 0.002 | 322 / 318 / 308 | 5 / 2 / 4 | 8 / 1 / 0 | 50.5 / 51.0 / 42.9 |
| BB-36 Archived | 0.003 | 1,309 / 1,307 / 1,273 | 10 / 5 / 10 | 11 / 4 / 4 | 82.2 / 81.8 / 70.0 |
| BB-36 Pilot | 0.003 | 1,494 / 1,492 / 1,416 | 11 / 5 / 5 | 16 / 8 / 4 | 106.9 / 107.2 / 91.1 |
| BB-36 D7-290 | 0.003 | 1,511 / 1,503 / 1,475 | 13 / 1 / 3 | 21 / 1 / 3 | 93.2 / 92.2 / 79.8 |
| BB-72 Archived | 0.003 | 1,032 / 1,030 / 1,025 | 11 / 7 / 17 | 12 / 6 / 4 | 292.3 / 290.7 / 248.4 |

**Fast BP.** A flag means that a competing logical class was found. We compare the decision against an unreviewed decoder on exactly the same fast exits. A rescue turns a wrong decision into a correct one. A harmful change turns a correct decision into a wrong one. Revisions also include wrong-to-wrong changes.

| Version | Flagged errors / flags | Error coverage | Rescues | Harmful / revised | Harm per correct exit | Block failures | Block LER |
|:--|--:|--:|--:|--:|--:|--:|--:|
| v0.5.0 | 216 / 421 | 36.2% | 50 | 68 / 120 (56.7%) | 0.0275% | 5,668 | 1.7297% |
| v0.6.0 | 216 / 421 | 36.2% | 20 | 20 / 40 (50.0%) | 0.0081% | 5,650 | 1.7242% |
| v0.7.0 | 257 / 597 | 43.1% | 39 | 15 / 54 (27.8%) | 0.0061% | 5,497 | 1.6776% |

Of 247,577 fast exits, 596 were wrong before review. The broader search flagged 41 more true errors, but flag precision fell from 51.3% to 43.0%. The decision threshold accepted 54 changes. Of these, 39 helped and 15 hurt (harmful share 27.8%, Wilson 95% CI 17.6–40.9%). v0.5.0 rescued 11 more than v0.7.0 but introduced 53 more errors. On D7-290, both v0.6.0 and v0.7.0 broke even on fast exits.

**Probability check.** On the 597 flagged fast exits, the mean estimated probability of a wrong original decision was 40.9%, compared with 43.0% observed (Brier score 0.205). In the highest risk band, 23 of 27 were wrong. The [reliability analysis](results/posterior_v070/reliability.json) excludes exits without a competing class. This small, selected sample cannot establish calibration across all shots.

**Where the overall difference comes from.** Compared with v0.6.0, fast BP accounted for **24** of the **153** fewer failures. Post-processing accounted for **129** across 47,835 post exits. Relative to v0.5.0 the split was 42 and 129. The post-processing result combines class scoring, the triple window and the retry rule. It does not isolate any one of them.

| Comparison | Relative LER reduction | Paired LER change in percentage points (95% CI) | Holm-adjusted p |
|:--|--:|--:|--:|
| v0.7.0 vs v0.5.0 | 3.02% | −0.0522 [−0.0662, −0.0383] | 3.41 × 10⁻¹³ |
| v0.7.0 vs v0.6.0 | 2.71% | −0.0467 [−0.0597, −0.0338] | 1.27 × 10⁻¹² |

We use paired Newcombe intervals and two-sided exact McNemar tests. Holm adjustment covers the two pooled comparisons separately from the ten case-level comparisons. Only BB-36 Archived at p = 0.003 and BB-36 Pilot improved significantly against both references at 0.05. On BB-72, v0.7.0 had five fewer failures than v0.6.0, with no significant difference. The pooled results apply to this fixed mix of cases.

**Timing.** Median decoding time per shot fell by 14.3–15.2% versus v0.5.0 and 13.4–16.0% versus v0.6.0 across the five cases. Each value is the median across eight warm, untraced `decode_batch` calls on an Intel Core i9-14900KF with Windows 11 and eight workers on logical CPUs 0, 2, …, 14. The first batch of each Relay block runs twice, reversing the order on the second pass and rotating the starting version across blocks. The timer excludes sampling, setup, JIT compilation and verification. Timings describe batch throughput on one machine.

### 12.3 Reproduce and inspect the results

Use `--posterior` to add this preset to a standard optimization run. The defaults are unchanged. To inspect the decision, reuse the inputs from Section 5.

```python
from getqldpc import CoDesignedQLDPCDecoder, make_posterior_relay_lsd_config

cfg = make_posterior_relay_lsd_config()
decoder = CoDesignedQLDPCDecoder(dem_graph, cfg, seed=707000)
try:
    pred, trace = decoder.decode_batch(dets, workers=8, trace=True)
    print(trace.review_changed, trace.review_withheld)
    print(trace.shot_fast_error_probability[:10])
    print(trace.shot_fast_alternative[:10])
finally:
    decoder.close()
```

`shot_fast_error_probability` sums all alternative classes. `shot_fast_alternative` gives the largest individual alternative. Both are zero when no competing class was scored. In this preset `review_withheld` counts fast alternatives above 0.5 that missed the cutoff. In cell 1, v0.7.0 corrected shot 58750 (alternative probability 0.9597) and harmed shot 19267 (0.7730). Both are included below.

```bash
uv run getqldpc --code bb_36 --accuracy --guarded --posterior --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/posterior_v070 --workers 8
uv run getqldpc-ablation replay --output-dir results/posterior_v070 --cell 1 --shot 58750
uv run getqldpc-ablation replay --output-dir results/posterior_v070 --cell 1 --shot 19267
uv run getqldpc-ablation plot --output-dir results/posterior_v070
```

For fresh samples, build trusted wheels in separate checkouts of [v0.5.0](https://github.com/GetlinDu/Getqldpc/tree/746e60603351b07463a2d1d2e327f57a2b875cdd) and [v0.6.0](https://github.com/GetlinDu/Getqldpc/tree/064b0536dd19e212a250aeaafd41eafa90e4c867) with `uv build --wheel`. Place both wheels in the v0.7.0 checkout. The following commands write to a new directory. Sampler output can vary across Stim builds. The [stored shots](results/posterior_v070/shots.npz) allow replay without resampling.

```bash
uv run python benchmarks/calibrate_posterior.py --workers 8 --output-dir results/my_posterior
uv run python benchmarks/compare_posterior.py --v050 getqldpc-0.5.0-py3-none-any.whl --v060 getqldpc-0.6.0-py3-none-any.whl --workers 8 --output-dir results/my_posterior
uv run python benchmarks/analyze_posterior.py --output-dir results/my_posterior
```

---

## 13. Calibrated Decoding in v0.8.0

<p align="center">
  <img src="results/calibrated_v080/comparison.png" alt="Paired block logical error rates, 95% intervals for changes and decoding times across eight BB code and noise settings" width="1150" />
</p>

### 13.1 What changes a decision

A list can assign nearly all its mass to one logical class and still miss a cheaper explanation outside the list. v0.8.0 estimates the probability that the current class is wrong **before** changing the decision. The [fit](benchmarks/calibrate_risk.py) uses only the [v0.7.0 archive](results/posterior_v070) of BB-36 and BB-72 under SI1000. We froze the [coefficients](results/calibrated_v080/calibration.json) and the 0.12 expansion cutoff before the comparison. The decoder needs only the syndrome, graph and BP state at inference time.

- **Fast BP.** On 597 exits with a competing class, we fit an inverse temperature of 0.732309. For BP error mass $r$, [the review](src/getqldpc/posterior.py) uses $\sigma(0.732309\,\mathrm{logit}(r))$, preserving relative weights among alternatives. A change still requires one alternative above 0.54.
- **First OSD list.** On 47,579 solved lists, we fit $q=\sigma(-1.387942+0.249340\,\mathrm{logit}(1-P_{\max})+1.103424z)$. Here $P_{\max}$ is the winning class mass on the initial list. The representative's prior cost is standardized as $z=(C-\sum_j p_j c_j)/\sqrt{\sum_j p_j(1-p_j)c_j^2}$ using the independent DEM priors $p_j$ and costs from Section 12. Both fits clip logit inputs to $[10^{-6},1-10^{-6}]$.
- **[Candidate expansion](src/getqldpc/adaptive_list.py).** Start with 256 columns. Expand once if the syndrome is unreachable, $q\geq0.12$, or the representative costs more than 1.5 times the expected prior cost. The new limit is the larger of 384 and the detector count plus 96, capped at the fault count. Pair and triple windows grow from 64 and 20 to 80 and 32. Expensive cases also get the prior-heavy ranking from v0.7.0. Keep the lowest-cost representative among list winners without pooling overlapping lists. Unresolved shots fall back to LSD. With more than 64 observables the decoder uses the previous minimum-cost OSD path.
- **Runtime.** Serial BP clips magnitudes while preserving signs. The [OSD kernel](src/getqldpc/posterior_osd.py) skips patterns whose weight is below $e^{-40}$ times the best weight seen. It uses a lower bound on pivot cost to avoid scanning uncompetitive patterns. When all prior costs are equal and positive, it looks up cost by Hamming weight and precomputes each free column's logical effect.

### 13.2 Transfer across codes and noise models

The [paired comparison](benchmarks/compare_calibrated.py) runs the actual v0.7.0 wheel and v0.8.0 on identical detector events and Relay weights. All eight cases use projective Z preparation, three rounds and the archived depth-7 schedule. Each case uses four Relay seeds, with independent Stim batches of 1,024 shots. Sampler and Relay seeds are disjoint from the fit. BB-90 and BB-144 are unseen code sizes. Uniform, phenomenological and code-capacity noise are unseen models. In the latter two models, data depolarization occurs every round with measurement noise or once with perfect measurements, respectively. Compare versions **within a row** because the physical rates have different meanings across models.

| Code and noise | p | Shots | Failures v0.7 → v0.8 | Rescued / introduced | Holm p | µs per shot v0.7 → v0.8 |
|:--|--:|--:|--:|--:|--:|--:|
| BB-36 SI1000 | .003 | 32,768 | 658 → 637 | 32 / 11 | **.0131** | 83.1 → 73.5 |
| BB-72 SI1000 | .003 | 16,384 | 263 → 261 | 4 / 2 | .688 | 271.4 → 199.9 |
| BB-90 SI1000 | .004 | 16,384 | 493 → 478 | 28 / 13 | .138 | 547.9 → 408.3 |
| BB-144 SI1000 | .004 | 16,384 | 259 → 253 | 10 / 4 | .375 | 1,186.6 → 854.4 |
| BB-72 uniform | .003 | 16,384 | 105 → 100 | 5 / 0 | .250 | 251.7 → 185.2 |
| BB-144 uniform | .004 | 16,384 | 131 → 126 | 6 / 1 | .375 | 1,088.6 → 771.1 |
| BB-144 phenomenological | .04 | 16,384 | 461 → 442 | 27 / 8 | **.0131** | 119.5 → 121.1 |
| BB-144 code capacity | .09 | 16,384 | 1,362 → 1,340 | 23 / 1 | **.000024** | 35.6 → 37.1 |

**Accuracy.** In this fixed mix of 147,456 shots, v0.8.0 corrected 135 failures and introduced 40 compared with v0.7.0. Block LER fell from **2.5309% to 2.4665%** (3,732 → 3,637 failures, **2.55% relative reduction**). The paired difference was −0.0644 percentage points (Newcombe 95% CI −0.0824 to −0.0468). BB-144 accounted for 52 of the 95 fewer failures, with 2,213 → 2,161 across its four models. The pooled results depend on this mix of codes and noise rates.

All eight point estimates favored v0.8.0. Only **BB-36 SI1000, BB-144 phenomenological and BB-144 code capacity** reached 0.05 after Holm correction of the eight two-sided exact McNemar tests. The BB-144 circuit-level results show a clear timing gain with limited evidence for an accuracy gain. This experiment covers one schedule, one basis and a single rate per case.

**Speed.** The shot-weighted mean of per-case medians fell from **407.5 to 302.7 µs** (−25.7%). Each of the six circuit-level cases took 11.6–29.2% less time. BB-144 took 1.4% longer under phenomenological noise and 4.1% longer under code-capacity noise. In the latter case the graph has only 144 fault columns, so expansion widens the search on an already complete column set. After adding the equal-prior shortcut, we reran all eight cases and checked that every archived prediction and risk estimate was byte-identical. All timings shown here come from that final run.

**Timing.** The [report](results/calibrated_v080/report.json) records wheel hash, software versions, seeds, settings and all eight timings per row. Each measurement is a warm, untraced `decode_batch` call on the first 1,024 shots of a Relay block, run in both orders. We report the median wall time divided by batch size. This measures throughput on one Intel Core i9-14900KF with eight workers pinned as a group to logical CPUs 0, 2, …, 14. Sampling, graph setup, compilation and checks are excluded.

### 13.3 Calibration and expansion checks

The [held-out diagnostics](results/calibrated_v080/diagnostics.json) compare each risk estimate with the **original** decision's error indicator. Lower Brier scores and natural-log losses are better. Log loss floors the probability of the observed outcome at $10^{-15}$. Each row covers only the cases for which an estimate exists.

| Pre-decision group | Scored | Wrong | Brier raw → calibrated | Log loss raw → calibrated |
|:--|--:|--:|--:|--:|
| Fast BP with a competitor | 131 | 53 | 0.18054 → 0.17904 | 0.52858 → 0.52279 |
| Solved first OSD list | 45,129 | 2,054 | 0.03092 → 0.02374 | 0.41008 → 0.08790 |

First-list Brier score improved in seven cases. On BB-144 uniform it worsened from 0.00031 to 0.00105. No fast BP exit on BB-90 or BB-144 produced a competing class, so fast BP calibration remains unverified at those sizes. Across 84,212 fast exits, v0.8.0 missed one correction that v0.7.0 made. On BB-72 SI1000 (cell 1, shot 2053) the best alternative dropped from 0.5532 to 0.5390, just below the 0.54 cutoff.

**Where the 95 fewer errors came from.** Post-processing accounted for 96 fewer failures, offset by that one fast BP miss. Only **7,896** lists expanded (5.35% of all shots, 16.81% of post-processing exits). Compared with v0.7.0, 1,855 initially infeasible lists yielded 40 rescues and 18 new errors. The other 6,041 expansions yielded 95 rescues and 21 new errors.

**Isolated cutoff check.** We [replayed](benchmarks/ablate_expansion.py) the affected shots with the cutoff raised to 1, retaining expansion for infeasible and high-cost lists. Relative to this control, the 0.12 cutoff triggered [974 extra searches](results/calibrated_v080/expansion.json), rescuing 25 failures and introducing five. BB-144 phenomenological noise accounted for 16 of those 20 net rescues. This check measures the value of additional risk-triggered searches. It does not compare different scoring rules at equal compute.

### 13.4 Reproduce and inspect

Pass `--calibrated` or use `make_calibrated_relay_lsd_config()`. The default pipeline is unchanged. Setting `expansion_threshold=0.` keeps calibration and disables expansion. With `trace=True`, `shot_expanded` marks a wider search. `shot_probe_raw_risk` and `shot_probe_risk` score the first OSD list and use −1 for unavailable estimates. `shot_probe_label` packs the pre-decision logical bits with observable 0 in the low bit for scored fast BP or OSD cases up to 64 observables.

In the BB-144 SI1000 case (cell 3), the initial OSD list reported zero error mass on shots 1760 and 4333. Calibration raised their risks to 0.333 and 0.293. Expansion fixed the first and introduced an error on the second. Both can be inspected with the commands below.

```bash
uv run getqldpc --code bb_36 --posterior --calibrated --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/calibrated_v080 --workers 8
uv run getqldpc-ablation replay --output-dir results/calibrated_v080 --cell 3 --shot 1760
uv run getqldpc-ablation replay --output-dir results/calibrated_v080 --cell 3 --shot 4333
uv run getqldpc-ablation plot --output-dir results/calibrated_v080
```

Use the [archived shots](results/calibrated_v080/shots.npz) for exact input replay. For a fresh run, build the wheel with `uv build --wheel` in a separate [v0.7.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/bfaf27bd52afd8b659d275985d0e7d8fb9d5f59d) and copy it to this checkout. The first command reproduces the fit for inspection. The comparison uses the coefficients frozen in the package. Stim sampling can vary across builds.

```bash
uv run python benchmarks/calibrate_risk.py --workers 8 --output-dir results/my_calibrated
uv run python benchmarks/compare_calibrated.py --v070 getqldpc-0.7.0-py3-none-any.whl --workers 8 --output-dir results/my_calibrated
uv run python benchmarks/analyze_calibrated.py --output-dir results/my_calibrated
uv run python benchmarks/ablate_expansion.py --workers 8 --output-dir results/my_calibrated
```

---

## 14. Cross-Size Risk and Fixed-Budget Search in v0.9.0

<p align="center">
  <img src="results/transfer_v090/comparison.png" alt="BB code error curves, finite-size crossings, effective distance estimates and matched timing changes from v0.8 to v0.9" width="1150" />
</p>

### 14.1 Paired comparison with v0.8.0

The [SI1000 sweep](benchmarks/compare_transfer.py) uses 4,096 shots per setting, with the archived depth-7 schedule, projective Z preparation and three syndrome rounds. BB-36, BB-90 and BB-144 each cover physical error rates of 0.20%, 0.28%, 0.34%, 0.40%, 0.50%, 0.65%, 0.80% and 1.00%. BB-72 contributes a single check at 0.30%. We ran the [v0.8.0 wheel](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) and the new preset on the same shots, using two Relay seeds per setting and four independent 512-shot batches per seed. The [report](results/transfer_v090/report.json) records the wheel digest, configurations, seeds and timings.

| Code | Shots | Failures v0.8 → v0.9 | Rescued / introduced | µs per shot v0.8 → v0.9 |
|:--|--:|--:|--:|--:|
| BB-36 | 32,768 | 6,256 → 6,217 | 258 / 219 | 135.5 → 110.3 |
| BB-72 | 4,096 | 69 → 66 | 5 / 2 | 230.7 → 182.0 |
| BB-90 | 32,768 | 7,592 → 7,522 | 272 / 202 | 517.7 → 421.1 |
| BB-144 | 32,768 | 8,368 → 8,327 | 320 / 279 | 980.2 → 743.5 |
| **All** | **102,400** | **22,285 → 22,132** | **855 / 702** | **531.9 → 415.3** |

**Accuracy depends on the noise range.** For this mix of rates, block LER fell from 21.7627% to 21.6133%, a **0.69% relative reduction**. The paired difference was −0.1494 percentage points (Newcombe 95% CI −0.2250 to −0.0739, two-sided exact McNemar p = 0.000116). No individual setting reached 0.05 after Holm adjustment across 25 tests. The three swept codes had **five more** failures at or below 0.40% (748 → 753, p = 0.733) and **155 fewer** above 0.40% (21,468 → 21,313). The BB-72 check accounted for the other three rescues. All net gains came from post-processing. Fast BP decisions were identical. The high aggregate LER reflects the deliberate inclusion of rates above the observed crossings.

**Speed.** Each timed batch ran in both version orders, alternating the starting version between Relay seeds. Each setting uses the median of four warm, untraced 512-shot calls to `decode_batch`. The table averages those medians by shot count. v0.9.0 used **21.9% less time overall**, with reductions of 13.2–26.7% across the 25 settings. This measures throughput on an Intel Core i9-14900KF with eight workers on logical CPUs 0, 2, …, 14. It excludes sampling, graph construction, basis selection, JIT compilation and verification. Serial BP now updates its two minima with min/max operations while retaining the first index on ties.

### 14.2 Finite-size crossings and effective distance

All three pairs reversed their block-LER ordering between **0.50% and 0.65%**. The [analysis](src/getqldpc/scaling.py) linearly interpolates the difference in block LER against log physical error rate within a unique sign-changing bracket. It flags ambiguity when the pointwise Wilson intervals overlap at a bracket endpoint.

| Pair | Crossing v0.8 | Crossing v0.9 | Paired bootstrap range for the change, percentage points |
|:--|--:|--:|--:|
| BB-36 / BB-90 | 0.560% | 0.569% | [−0.00004, +0.02153] |
| BB-36 / BB-144 | 0.553% | 0.557% | [−0.00101, +0.00979] |
| BB-90 / BB-144 | 0.543% | 0.542% (uncertain) | [−0.01433, +0.01146] |

For each cell, 5,000 paired bootstrap draws resample the four joint failure outcomes. The table shows the 2.5th and 97.5th percentiles of the crossing shift among draws that retained both crossings in the measured bracket (4,999, 5,000 and 4,990 draws respectively). **All ranges include zero.** The finite-size crossings describe this schedule, these code sizes and a fixed round count. They cannot establish an asymptotic threshold or an increase in threshold.

We fit $P_{\mathrm{block}}=A p^s$ by binomial maximum likelihood on the four points through 0.40%, including zero failures. We report $d_{\mathrm{eff}}=2s$ for the even-distance presets, with 95% profile-likelihood intervals.

| Code | v0.8 estimate | v0.9 estimate |
|:--|--:|--:|
| BB-36 | 7.45 [6.41, 8.54] | 7.19 [6.17, 8.27] |
| BB-90 | 10.58 [8.57, 12.79] | 10.67 [8.64, 12.91] |
| BB-144 | 14.44 [11.27, 18.06] | 13.27 [10.40, 16.52] |

These are finite-window slope estimates and can exceed the nominal code distance. BB-144 had zero failures at 0.20% in both versions. Its interval is wide. The data provide no clear evidence of an effective-distance gain.

### 14.3 Transfer of risk estimates

The [training script](benchmarks/calibrate_transfer.py) generated 61,440 independent SI1000 shots on BB-36, BB-72 and BB-90 at five rates (0.25%, 0.40%, 0.60%, 0.80%, 1.00%). The [frozen logistic fit](results/transfer_v090/calibration.json) used the 32,131 solved initial lists. Its features are the log odds of the initial list's error mass, standardized cost, log detector count relative to 108, log expected cost per detector, and active detector count divided by the square root of detector count. We chose the search rule on separate development shots and held **BB-144 out of fitting and strategy selection**. The calibration and comparison use disjoint sampler and Relay seeds.

The [diagnostics](results/transfer_v090/diagnostics.json) score both versions against the same initial logical decision, before changing candidates. Brier score is the mean squared probability error. Expected calibration error (ECE) is the count-weighted mean absolute gap between predicted and observed error rates across ten equal-width probability bins.

- Across 42,236 solved first lists, Brier score fell from **0.20876 to 0.08191** and ECE from **21.03% to 4.65%**.
- On BB-144, Brier score improved from 0.04647 to 0.04111, but ECE rose from 3.46% to 9.17%. The model predicted 14.11% mean risk against 4.94% observed. On the single BB-72 setting, both scores worsened. The new risk estimate can overstate uncertainty on an unseen code size.
- Neither score includes the 13,232 infeasible first lists. Those shots contributed 534 rescues and 437 new errors relative to v0.8.0.

<p align="center">
  <img src="results/transfer_v090/diagnostics.png" alt="First-list probability scores and block failures under three rankings with equal per-shot OSD assignment counts" width="1150" />
</p>

### 14.4 Equal-budget candidate search

The [transfer preset](src/getqldpc/transfer.py) keeps the initial 256-column list. It expands when that list cannot explain the syndrome, its estimated error risk reaches 0.35, or its cost exceeds 1.5 times the expected prior cost. The expanded set includes a cheap full-rank column basis of the detector matrix to preserve the span of every valid syndrome. With $m$ detector rows, the default width is $\max(384,m+96)$ plus $2m$ if the initial list was infeasible, capped at the number of faults. All strategies fill remaining positions by the same BP-plus-prior score.

The [budget comparison](benchmarks/compare_budget.py) changes only pivot and free-column order within that set. With $f$ free columns, the zero, single, pair and triple assignments total

$
1+\min(f,240)+\binom{\min(f,80)}{2}+\binom{\min(f,32)}{3}.
$

We verified equal counts on **every shot**, for a total of **244,426,579** assignments per strategy across **29,357** expansions. This fixes the candidate budget before weight pruning. Actual CPU time can vary with elimination and pruning. The version timing comparison in Section 14.1 is a separate experiment.

| Ranking | Expansion score | Block failures | Difference vs balanced |
|:--|:--|--:|--:|
| `bp` | BP posterior | 22,329 | +197 |
| `balanced` | BP if the initial list solved, prior-heavy otherwise | 22,132 | 0 |
| `prior` | BP posterior plus three times the prior LLR | 22,122 | −10 |

The preset keeps the cheaper representative of the two lists. The [matched outcomes](results/transfer_v090/budget.json) favor the balanced rule over pure BP (exact paired p = 5.55 × 10⁻¹¹). Fixed prior-heavy ranking had the lowest count overall, with a small difference from balanced (p = 0.725). We retained the preset selected before the test. The version comparison combines risk calibration, list construction and ranking, so it cannot isolate the effect of calibration alone.

### 14.5 Reproduce and inspect

Use `--transfer` to add the preset to a normal run or call `make_transfer_relay_lsd_config(strategy="balanced")`. Existing presets remain available. With `trace=True`, `shot_probe_risk` records the risk of the original OSD solution (−1 if unavailable) and `shot_budget_slots` gives the per-shot assignment count on the expanded list. The [paired shots](results/transfer_v090/shots.npz) and [alternative predictions](results/transfer_v090/budget.npz) are archived. In BB-144 at 0.65% (cell 21), shot 6 was rescued and shot 46 was harmed.

```bash
uv run getqldpc --code bb_36 --calibrated --transfer --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/transfer_v090 --workers 8 --all-shots
uv run getqldpc-ablation replay --output-dir results/transfer_v090 --cell 21 --shot 6
uv run getqldpc-ablation replay --output-dir results/transfer_v090 --cell 21 --shot 46
uv run getqldpc-ablation plot --output-dir results/transfer_v090
```

To repeat the experiment, build a trusted wheel with `uv build --wheel` in a separate [v0.8.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/3a72ffedd12d2e0086c10e316e88cc981ec13cf8) and copy it here. The first command reproduces the coefficients for inspection. The decoder uses the frozen values in the package. Stim samples may differ across builds.

```bash
uv run python benchmarks/calibrate_transfer.py --workers 8 --output-dir results/my_transfer
uv run python benchmarks/compare_transfer.py --v080 getqldpc-0.8.0-py3-none-any.whl --workers 8 --output-dir results/my_transfer
uv run python benchmarks/analyze_transfer.py --output-dir results/my_transfer
uv run python benchmarks/compare_budget.py --workers 8 --output-dir results/my_transfer
uv run getqldpc-ablation plot --output-dir results/my_transfer
```

---

## 15. Low-Noise Memory Decoding in v1.0.0

<p align="center">
  <img src="results/memory_v100/comparison.png" alt="Paired logical block errors and decoding times for four BB codes with three rounds and with rounds equal to distance" width="1150" />
</p>

### 15.1 What changed at low noise?

The [paired study](benchmarks/compare_memory.py) compares v0.9.0 Transfer Relay-LSD from the original wheel with v1.0.0 Memory Relay-LSD. Each pair uses the same detector record, logical observables and Relay seed. All 20 settings use the archived depth-7 schedule, projective Z preparation and SI1000 circuit noise. One failure means at least one logical bit was wrong after decoding the **entire syndrome history**. We decode once at the end of the window. The results measure block error over that window and do not estimate a per-round failure probability.

| Syndrome rounds | Physical error rate | Paired shots | Failures v0.9 → v1.0 | Rescued / new | Block LER v0.9 → v1.0 | µs/shot v0.9 → v1.0 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.20% | 32,768 | 58 → 55 | 4 / 1 | 0.177% → 0.168% | 153.7 → 147.8 |
| 3 | 0.30% | 32,768 | 342 → 330 | 14 / 2 | 1.044% → 1.007% | 250.7 → 241.4 |
| 3 | 0.40% | 32,768 | 1,323 → 1,272 | 80 / 29 | 4.037% → 3.882% | 366.4 → 356.1 |
| Distance | 0.20% | 16,384 | 56 → 53 | 3 / 0 | 0.342% → 0.323% | 871.2 → 837.2 |
| Distance | 0.30% | 16,384 | 375 → 359 | 24 / 8 | 2.289% → 2.191% | 1,553.4 → 1,510.6 |
| **All settings** | | **131,072** | **2,154 → 2,069** | **125 / 40** | **1.643% → 1.579%** | **495.7 → 479.8** |

The aggregate relative reduction in block LER was **3.95%**. The absolute change was −0.0648 percentage points (paired 95% CI −0.0845 to −0.0456, two-sided exact McNemar p = 2.20 × 10⁻¹¹). At the lowest physical error rate, 0.20%, there were only eight discordant pairs across both round counts, seven rescues and one new failure (p = 0.0703). The primary study alone was inconclusive at this rate. Fourteen settings had fewer failures and six tied. No individual setting reached 5% significance after Holm correction across the 20 comparisons. The pooled results describe this mixture of codes and rates.

**Independent check at 0.20%.** After seeing the sparse counts, we repeated only the three-round experiment with unchanged settings, eight fresh Relay seeds and 65,536 fresh shots per code. In these [262,144 additional pairs](results/memory_v100/low/report.json), failures fell from **516 to 504** (0.1968% → 0.1923%, 15 rescues and 3 new failures, paired p = 0.00754). This is a **2.33% relative reduction**. BB-36 accounted for nine of the twelve net rescues and was the only code to pass Holm correction across the four replication tests (adjusted p = 0.0469). BB-144 tied at 14 failures. The [replication figure](results/memory_v100/low/comparison.png) and [shots](results/memory_v100/low/shots.npz) are separate from the primary results. Background validation ran during this check, so we use the primary experiment for timing comparisons.

### 15.2 What happens when the number of rounds grows with distance?

The fixed experiment used 8,192 shots per code and noise setting. The second experiment used 4,096 fresh shots per setting, with the round count equal to the nominal distance. The table gives **whole-window failure counts** for that second experiment.

| Code | Rounds | Detectors | Failures at 0.20% v0.9 → v1.0 | Failures at 0.30% v0.9 → v1.0 | µs/shot across both rates v0.9 → v1.0 |
|---|---:|---:|---:|---:|---:|
| BB-36 | 6 | 216 | 30 → 30 | 166 → 159 | 169.1 → 171.0 |
| BB-72 | 6 | 432 | 17 → 17 | 115 → 114 | 413.4 → 411.3 |
| BB-90 | 10 | 900 | 9 → 6 | 62 → 56 | 1,154.0 → 1,122.4 |
| BB-144 | 12 | 1,728 | 0 → 0 | 32 → 30 | 3,112.5 → 2,990.9 |

With rounds equal to distance, failures fell from **431 to 412** (27 rescues and 8 new failures, paired p = 0.00188). Both decoders saw zero failures on BB-144 at 0.20% over 4,096 shots. The Wilson 95% upper limit is 0.094%. A separate comparison at fixed three rounds gave **1,723 to 1,657** failures. The two experiments use different rate mixtures and independent shots. Compare versions within each row. These data alone cannot establish a threshold or isolate a distance effect.

**Timing.** The [report](results/memory_v100/report.json) records the wheel digest, seeds, per-setting configurations and four timings per version per setting. Each version decoded the first 512-shot batch for each of two Relay seeds twice in opposite version orders after warm-up. We averaged per-setting medians by shot count. Measurements used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF and exclude sampling, graph construction, compilation, tracing and verification. Weighted time fell 3.29% at three rounds and 3.16% with rounds equal to distance. Four settings were slower, most visibly BB-36 at three rounds and 0.40% (+8.2%). The implementation defers BP magnitude clipping to the two row minima and skips empty row groups during sparse GF(2) elimination.

### 15.3 BB-144 risk and candidate search

The [calibration script](benchmarks/calibrate_memory.py) uses the archived 102,400 v0.9 shots plus 20,480 new training shots at 0.25% and 0.35%. The [frozen fits](results/memory_v100/calibration.json) use 50,322 solved initial lists grouped by nominal distance 6, 10 and 12. Features are the log odds of the v0.9 and raw risks, log expected fault count per detector and log detector count relative to 108. **BB-144 participates in training.** The evaluation uses independent sampler and Relay seeds on these same code families. The added 12-round training records contained zero errors among 2,510 solved BB-144 lists.

<p align="center">
  <img src="results/memory_v100/risk.png" alt="BB-144 mean predicted probability of a wrong first-list class against observed frequencies and Wilson intervals across three and twelve rounds" width="1150" />
</p>

The [diagnostics](results/memory_v100/diagnostics.json) compare both probability estimates against the same **initial OSD decision before expansion**. Among 14,930 solved BB-144 probes, 13 had the wrong logical class (0.087%, Wilson 95% CI 0.051%–0.149%). Mean predicted risk fell from **3.821% to 0.052%**, leaving a small underestimate. The Brier score fell from 0.007949 to 0.000723. Across all four codes, Brier fell from 0.029443 to 0.023054 on 38,075 matched probes. These conditional probabilities differ from the final block LER, which covers every shot.

The [decoder](src/getqldpc/transfer.py) expands the 256-column list when it is infeasible, when the fitted risk reaches 0.05 or when the solution costs more than 1.5 times the expected prior cost. It reuses the same expanded matrix for up to two additional rankings. Solved probes can trigger a retry at fitted risk 0.15 or raw risk 0.05, and a second at fitted risk 0.35. For infeasible probes, a cheap recovery after the first retry ends the search. Each list votes by logical class. A new representative replaces the current one only at strictly lower prior cost. Overlapping lists never have their probability masses summed.

Both versions expanded the list on 2,863 shots where v1.0 also retried the ranking. These accounted for 90 rescues and 29 new failures. A further 2,479 newly expanded shots contributed 35 rescues and 11 new failures. The 182 skipped expansions produced no changes in failure status. All changes came during post-processing. The total nominal assignment count on expanded lists rose from 46,285,521 to 112,712,674 before pruning. This version comparison combines the new risk model, search policy and faster kernels. It does not isolate calibration as the cause of the LER improvement.

### 15.4 Reproduce the comparison

Select `--memory` to add the preset to a new co-design run. The command-line interface reads the code's nominal distance. Set the round count independently. In Python use `make_memory_relay_lsd_config(distance=code.nominal_distance)`. With `trace=True`, `shot_probe_risk` contains the score before expansion (−1 when unavailable), `shot_memory_retries` counts extra rankings and `shot_budget_slots` sums nominal assignments over the expanded rankings.

```bash
uv run getqldpc --code bb_144 --rounds 12 --transfer --memory --workers 8 --p-values 0.002 0.003 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/memory_v100 --workers 8 --all-shots
uv run getqldpc-ablation replay --output-dir results/memory_v100 --cell 19 --shot 831
uv run getqldpc-ablation replay --output-dir results/memory_v100 --cell 19 --shot 1709
uv run getqldpc-ablation plot --output-dir results/memory_v100
```

In BB-144 at 12 rounds and 0.30% (cell 19), shot 831 was rescued and shot 1709 was a new failure. Both used two retries. Replay uses the [recorded detector and observable data](results/memory_v100/shots.npz) and the configuration, round count and Relay seeds of each setting.

To repeat the simulation, build a trusted wheel with `uv build --wheel` in a separate [v0.9.0 checkout](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) and copy the wheel here. The first command refits the model for inspection. The decoder uses the frozen coefficients in the package. Sampling and timing can vary with the build and hardware.

```bash
uv run python benchmarks/calibrate_memory.py --workers 8 --output-dir results/my_memory
uv run python benchmarks/compare_memory.py --v090 getqldpc-0.9.0-py3-none-any.whl --workers 8 --output-dir results/my_memory
uv run python benchmarks/analyze_memory.py --output-dir results/my_memory
uv run getqldpc-ablation plot --output-dir results/my_memory
uv run python benchmarks/compare_memory.py --v090 getqldpc-0.9.0-py3-none-any.whl --workers 8 --replicate-low --output-dir results/my_memory
uv run getqldpc-ablation replay --output-dir results/my_memory/low --workers 8 --all-shots
```

---

## 16. Refined Decoding and Sliding Windows in v1.1.0

<p align="center">
  <img src="results/refined_v110/scaling.png" alt="Measured SI1000 error curves, finite-size crossings and effective distance profile intervals for v1.0.0 and v1.1.0" width="1150" />
</p>

### 16.1 BB-144 at low noise

At 0.30% physical error, the initial 256-column list could not explain the syndrome for any of the 18 failures in the [v1.0 three-round BB-144 experiment](results/memory_v100/report.json). Risk calibration applies only to solved lists, so it could not address those failures. The [new preset](src/getqldpc/refinement.py) revisits expensive recoveries from an infeasible first list. It uses fresh BP messages in reverse check order to choose a different set of fault columns.

The [main comparison](benchmarks/compare_refined.py) uses fresh sampler and Relay seeds, the v1.0.0 wheel, the archived depth-7 schedule, projective Z preparation, three rounds and SI1000 circuit noise. Each pair shares the detector record, logical truth and Relay seed. One failure means any logical bit was wrong at the end of the record. A rescue is a failure unique to v1.0. A new failure is unique to v1.1.

| BB-144 physical error | Pairs | Failures v1.0 → v1.1 | Rescued / new | Time per shot v1.0 → v1.1 |
|---|---:|---:|---:|---:|
| 0.20% | 32,768 | 9 → 1 | 8 / 0 | 311.6 → 297.1 µs |
| 0.30% | 16,384 | 43 → 13 | 32 / 2 | 530.3 → 494.1 µs |
| **0.20% and 0.30% pooled** | **49,152** | **52 → 14** | **40 / 2** | **384.5 → 362.8 µs** |
| 0.35% | 8,192 | 57 → 22 | 35 / 0 | 590.1 → 569.5 µs |
| 0.40% | 8,192 | 159 → 78 | 84 / 3 | 719.4 → 696.2 µs |

At the two lowest rates, BB-144 block LER fell from **0.1058% to 0.0285%**, a 73.1% relative reduction. The paired change was −0.0773 percentage points (95% CI −0.1072 to −0.0530, two-sided exact McNemar p = 4.11 × 10⁻¹⁰). The 0.20% point alone is sparse. Its Holm-adjusted p-value across the 25 settings was 0.102. The 0.30% point remained significant after adjustment.

**Where the 14 remaining failures came from.** The extra search ran on only 125 of the 49,152 low-noise BB-144 shots (0.25%). It reached 47 of the 52 original failures and corrected 40. Seven remained wrong after the search, five never triggered it and two were newly introduced. This breakdown separates missed cases from unsuccessful recovery.

Across all 151,552 shots, v1.1 rescued **785** and introduced **80** failures. The block failure count fell from 22,074 to 21,369 (−3.19% relative). The [full report](results/refined_v110/report.json) preserves individual comparisons, both configurations, the baseline wheel checksum, timing samples and per-shot budget totals aggregated by setting. BB-72 contributes one control setting and is excluded from scaling fits.

<p align="center">
  <img src="results/refined_v110/comparison.png" alt="Paired changes in block LER and time per shot for BB-36, BB-72, BB-90 and BB-144 across 25 three-round SI1000 settings" width="1150" />
</p>

**Recovery rule.** Let each fault have probability $p_j$ and prior log odds $w_j=\log((1-p_j)/p_j)$. The decoder requests a second ranking only if the first probe was infeasible and the recovered solution costs more than $\sum_j p_j w_j + \sqrt{\sum_j p_j(1-p_j)w_j^2}$. A fresh reverse BP pass uses at most six sweeps, gain 0.60 and damping 0.10. Two OSD searches use the new posterior alone and with one prior term. The full-rank basis remains in the expanded set. At this step, a feasible representative replaces the incumbent only if its computed floating-point cost is strictly lower. Rounding can affect near ties. The estimates from overlapping lists are never added together.

This path ran on 4,694 of 151,552 shots. The nominal expanded-list budget rose from 732.0 to 810.5 million assignments before pruning. The original BP and Relay exits, iteration counts, probe labels and risks matched exactly. With `trace=True`, `shot_refinement_sweeps` records reverse sweeps separately and `shot_budget_slots` includes their OSD searches.

### 16.2 BB-36 timing and the cost of extra searches

The [posterior OSD kernel](src/getqldpc/posterior_osd.py) now visits the set bits in selected reduced columns, computes logical label changes once per free variable and reuses two 64-bit words for 65–128 pivots. It retains the prior addition order for floating-point ties. The serial BP sweep merges two inputs at a time when finding the two smallest message magnitudes. It keeps the earliest minimum on ties and uses a scalar update for odd tails.

In the main sweep, BB-36 took **132.2 → 117.1 µs/shot** across eight rates (−11.4%), with 6,200 → 6,199 failures. BB-144 took 571.7 → 550.6 µs/shot (−3.7%). Its largest time increase was 1.7% at 0.65% physical error. Overall time was **440.0 → 420.1 µs/shot** (−4.5%).

The main sweep used four warm, untraced 512-shot timings per version per setting. Both version orders ran on the first batch of each of two Relay seeds. We weighted per-setting medians by shot count. Because we sampled BB-144 more densely at low noise, this average describes the recorded workload. Both timing studies used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF. Sampling, graph construction, JIT warm-up and validation were outside the timer.

We repeated the [five original BB-36 settings](results/refined_v110/bb36.json) to check the regression in [Section 15](#15-low-noise-memory-decoding-in-v100). The [timing script](benchmarks/time_bb36.py) verifies the v0.9 and v1.0 wheels against their archived predictions. It times all six version orders for each of two Relay seeds, giving 12 measurements per setting and version.

| BB-36 | v0.9 µs/shot | v1.0 µs/shot | v1.1 µs/shot | Change vs v1.0 | Change vs v0.9 |
|---|---:|---:|---:|---:|---:|
| 3 rounds, 0.20% | 30.27 | 29.25 | 26.93 | −7.9% | −11.1% |
| 3 rounds, 0.30% | 54.21 | 55.15 | 50.45 | −8.5% | −6.9% |
| 3 rounds, 0.40% | 81.49 | 86.73 | 79.64 | −8.2% | −2.3% |
| 6 rounds, 0.20% | 125.64 | 119.03 | 112.93 | −5.1% | −10.1% |
| 6 rounds, 0.30% | 197.98 | 194.73 | 183.88 | −5.6% | −7.1% |
| **3 rounds pooled** | 55.32 | 57.04 | 52.34 | −8.2% | −5.4% |
| **6 rounds pooled** | 161.81 | 156.88 | 148.41 | −5.4% | −8.3% |

At three rounds and 0.40%, v1.0 again took longer than v0.9. The v1.1 median was 79.64 µs, below both earlier versions in this run. Small differences can vary with machine load. These measurements describe batched throughput on one CPU.

### 16.3 Finite-size crossings and effective distance

The [scaling figure](results/refined_v110/scaling.png) covers 147,456 shots on the three swept codes. We fit a binomial power law to whole-block LER at 0.20%, 0.30%, 0.35% and 0.40%, retaining zero-failure points. Following [Section 14](#14-cross-size-risk-and-fixed-budget-search-in-v090), the effective distance proxy is twice the fitted log–log slope. Brackets give profile-likelihood 95% intervals.

| Code | Nominal distance | v1.0 proxy | v1.1 proxy | v1.1 with fit restricted to ≤ 0.35% |
|---|---:|---:|---:|---:|
| BB-36 | 6 | 7.02 [5.97, 8.12] | 7.04 [5.99, 8.15] | 6.93 |
| BB-90 | 10 | 12.71 [10.14, 15.56] | 15.78 [12.10, 19.97] | 25.88 |
| BB-144 | 12 | 13.11 [11.51, 14.85] | 17.34 [14.19, 20.92] | 15.93 |

These exponents describe a finite noise range. The BB-90 estimate changes sharply when the fit drops 0.40%, with zero observed failures at 0.20%. An estimate above the nominal distance does not imply a larger algebraic code distance.

We interpolated changes of sign in the LER difference on a log physical error axis. The primary sweep found BB-36/90 crossings at **0.550% → 0.593%** and BB-36/144 at **0.562% → 0.630%**. In each v1.1 bracket, the pointwise Wilson intervals overlap at one or both endpoints. Of 5,000 paired bootstrap draws, 4,899 and 4,059 retained both versions’ crossings in the original 0.50%–0.65% bracket. BB-90/144 reversed order more than once.

An [independent check](results/refined_v110/crossings/report.json) used 2,048 new shots at each of 15 settings from 0.50% to 0.70%. In this grid the BB-36/90 crossing moved from **0.581% to 0.629%** and BB-36/144 from **0.584% to 0.626%**. BB-90/144 crossed at 0.604% and 0.621%. All six estimates have overlapping Wilson intervals at one or both bracket endpoints. These measurements at three rounds do not establish an asymptotic threshold or a threshold shift. Concurrent validation makes this supplementary run suitable for accuracy comparisons only.

<p align="center">
  <img src="results/refined_v110/crossings/comparison.png" alt="Independent SI1000 scan with 95% Wilson intervals for each code and decoder from 0.50 to 0.70 percent" width="1150" />
</p>

### 16.4 Causal multi-round decoding

The [sliding-window decoder](src/getqldpc/window.py) accepts detector blocks in circuit order, including the first boundary and the final data readout. A circuit with $T$ rounds has $T+1$ detector blocks. At width six with a two-block stride, the decoder waits for six blocks, commits faults whose first detector lies in the oldest two blocks, then carries the remaining syndrome into the overlap. It discards provisional right-edge decisions. `flush()` commits the tail and returns the cumulative logical frame.

The [window study](benchmarks/compare_windows.py) uses independent SI1000 records with rounds equal to nominal distance. Each row contains 1,024 shots. The two window sizes commit two blocks at a time using the v1.1 preset. Each result is a whole-record failure count. All four methods share the same shots and decoder seed in each row.

| Code | Rounds | Physical error | v1.0 full | v1.1 full | Width 4 | Width 6 |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 | 6 | 0.30% | 36 | 35 | 47 | 39 |
| BB-36 | 6 | 0.40% | 116 | 115 | 135 | 110 |
| BB-72 | 6 | 0.30% | 30 | 30 | 27 | 33 |
| BB-72 | 6 | 0.40% | 99 | 96 | 104 | 91 |
| BB-90 | 10 | 0.30% | 11 | 9 | 26 | 10 |
| BB-90 | 10 | 0.40% | 98 | 82 | 121 | 70 |
| BB-144 | 12 | 0.30% | 3 | 2 | 3 | 1 |
| BB-144 | 12 | 0.40% | 68 | 49 | 86 | 53 |
| **All 8,192 shots** | | | **461** | **418** | **549** | **407** |

With full histories, v1.1 reduced failures by 9.3% (52 rescued and 9 new, paired p = 1.80 × 10⁻⁸). For streaming, **width 6** was the better of the two tested choices. On BB-144 it limited each solve to 864 detector rows out of 1,728. Width 4 used at most 576 rows but increased the pooled LER by 1.60 percentage points compared with v1.1 full history. For width 6 the difference was −0.13 percentage points (95% CI −0.48 to +0.21, p = 0.487). The [paired data](results/refined_v110/windows/report.json) leave room for either a small benefit or a small penalty.

Each setting uses one Relay seed. The six-round records have seven blocks including the final readout. On BB-36 and BB-72, width 6 therefore makes its first commitment only one block before the end. Its largest local graph still covers 11/12 of the detector rows. Longer streams are needed to evaluate steady-state latency.

Every committed correction was checked against the original detector matrix and observable map. Matching the syndrome alone is insufficient to establish logical success. Insufficient overlap raises an error. On general rank-deficient detector models, a causal commitment can leave a later suffix without a solution even for a globally feasible record. The stream then raises `ValueError` and requires a new stream with a wider window or a full-history decode. It never silently revises earlier decisions.

### 16.5 Stream a shot or reproduce the experiments

Use this example with a projective circuit, its detector graph `dem_graph`, the matching code and a single syndrome in circuit order. A real source can supply each block as soon as it is measured.

```python
import getqldpc as qldpc

sizes = qldpc.projective_round_sizes(code, rounds, basis="Z")
config = qldpc.make_refined_relay_lsd_config(distance=code.nominal_distance)
plan = qldpc.SlidingWindowDecoder(dem_graph, sizes, config, window_size=6, commit_size=2)
try:
    stream = plan.stream()
    offset = 0
    for size in sizes:
        event = stream.push(syndrome[offset:offset + size])
        offset += size
        if event is not None:
            print(event.stop_block, event.fault_ids, event.frame)
    prediction = stream.flush().frame
finally:
    plan.close()
```

`plan.decode_batch(syndromes)` returns logical predictions in input order. For an individual shot, `plan.decode_detailed(syndrome)` also returns the global binary fault vector. Only the streaming interface bounds buffered detector **input** by the window size. The plan is built from a known finite DEM and keeps local decoders and column maps. This experiment does not establish constant total memory usage or real-time hardware latency.

The [main archive](results/refined_v110/shots.npz) and [window archive](results/refined_v110/windows/shots.npz) support replay without resampling. Replay uses the installed decoder with each saved configuration and checks it against the recorded predictions. Repeating the original version comparison requires the baseline wheel. In the main study, cell 17 shot 282 was rescued and shot 2109 was a newly introduced failure.

```bash
uv run getqldpc --code bb_36 --memory --refined --workers 8 --output-dir results/my_run
uv run getqldpc-ablation replay --output-dir results/refined_v110 --workers 8 --all-shots
uv run getqldpc-ablation replay --output-dir results/refined_v110 --cell 17 --shot @POS@
uv run getqldpc-ablation replay --output-dir results/refined_v110 --cell 17 --shot @NEG@
uv run getqldpc-ablation replay --output-dir results/refined_v110/crossings --workers 8 --all-shots
uv run getqldpc-ablation plot --output-dir results/refined_v110
uv run getqldpc-ablation plot --output-dir results/refined_v110/crossings
uv run python benchmarks/compare_windows.py --replay --workers 8 --output-dir results/refined_v110/windows
```

Build the trusted comparison wheels with `uv build --wheel` in separate [v1.0.0](https://github.com/GetlinDu/Getqldpc/tree/eba685e51cdea2055fcde08ded80fc1712b10ed5) and [v0.9.0](https://github.com/GetlinDu/Getqldpc/tree/0c46cc968f9d7d65632995339c2ebd5c6e8dc570) checkouts. Copy the wheels to the project root. For timings, use an idle machine and the same CPU affinity across versions.

```bash
uv run python benchmarks/compare_refined.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --output-dir results/my_refined
uv run python benchmarks/compare_refined.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --check-crossings --output-dir results/my_refined
uv run python benchmarks/time_bb36.py --v090 getqldpc-0.9.0-py3-none-any.whl --v100 getqldpc-1.0.0-py3-none-any.whl --workers 8 --output-dir results/my_refined
uv run python benchmarks/compare_windows.py --v100 getqldpc-1.0.0-py3-none-any.whl --workers 12 --output-dir results/my_refined/windows
```

---

## 17. Continuous Decoding and Finite-Size Scaling in v1.2.0

### 17.1 Which changes improve accuracy?

The [paired experiment](benchmarks/compare_continuous.py) compares the original v1.1.0 wheel at fixed width 6 with three v1.2 policies. Each row uses the same 12-round detector records, logical observables and Relay seed across all four methods. A failure means at least one wrong logical bit at final readout. We used the archived depth-7 schedule, projective Z preparation, SI1000 noise and two independent sampler seeds per setting. A separate pilot at 0.40% informed the retry policy and is excluded from these results.

| Code | Physical error | Records | v1.1 W6 | Adaptive width only | W6 + retry | Adaptive width + retry |
|---|---:|---:|---:|---:|---:|---:|
| BB-36 | 0.35% | 1,536 | 177 | 180 | 136 | 140 |
| BB-36 | 0.50% | 1,536 | 602 | 612 | 533 | 548 |
| BB-72 | 0.35% | 1,024 | 82 | 83 | 63 | 70 |
| BB-72 | 0.50% | 1,024 | 421 | 424 | 398 | 408 |
| BB-144 | 0.35% | 512 | 8 | 10 | 5 | 6 |
| BB-144 | 0.50% | 512 | 149 | 141 | 139 | 130 |
| BB-288 | 0.35% | 256 | 1 | 1 | 1 | 1 |
| BB-288 | 0.50% | 256 | 53 | 51 | 51 | 45 |
| **Total failures** | | **6,656** | **1,493** | **1,502** | **1,326** | **1,348** |

**Accuracy and cost.** Adaptive width with retries reduced block LER from **22.43% to 20.25%** (9.71% relative). It rescued 332 records and introduced 187 failures. The paired change was −2.18 percentage points (95% CI −2.85 to −1.51, two-sided exact McNemar p = 2.00 × 10⁻¹⁰). The weighted time per 12-round record rose from **6.93 to 9.97 ms** (+43.9%). The adaptive plan used width 8 for 7,671 of 30,657 windows, attempted 15,248 retries and changed 6,146 local solutions.

**What the controls show.** Retries account for most of the improvement. Width adaptation alone gave no clear gain over v1.1 (p = 0.688). Fixed W6 with retries had the lowest pooled count, 1,326. Its difference from adaptive width with retries was inconclusive (p = 0.243). BB-36 and BB-72 account for 77% of these records. Both favored fixed W6 with retries by count. The two larger codes favored the adaptive combination by count. Only the two BB-36 primary comparisons survived Holm correction across the eight settings.

**BB-288 check.** Pooling the two BB-288 settings gives 54 → 46 failures on 512 records (p = 0.185). After seeing that result, we repeated the 0.50% setting on [1,024 independent records](results/continuous_v120/bb288/report.json) with two new Relay seeds. The batches gave 125 → 105 and 122 → 116 failures. Together this was **247 → 221** (24.12% → 21.58%, 82 rescued and 56 new). The paired change was −2.54 percentage points (95% CI −4.80 to −0.29, unadjusted p = 0.033). This selected follow-up supports a gain at one noise setting. It does not establish one across noise models or all seed choices.

**Width selection.** Each stream commits two blocks at a time. It counts residual detector events in the first six available blocks after subtracting earlier commitments. At or above $\lceil \mu + 0.5\sigma \rceil$, it waits for eight blocks. The local DEM estimates each detector's odd-parity probability $q_i$. We use $\mu=\sum_i q_i$ and $\sigma^2=\sum_i q_i(1-q_i)$. Detector correlations make this a heuristic. The terminal window consumes the remaining blocks together.

**Retry policy.** Both retry arms use the Refined preset. When post-processing returns a correction whose prior cost is at least the model mean minus half a standard deviation, we try a second decoding of that window. It uses the reverse check order, gain 0.60, damping 0.10 and up to nine BP sweeps. It skips Relay and recursive refinement. The replacement must satisfy the entire local syndrome and reduce prior cost by more than $10^{-9}$. A change in a provisional solution need not change the committed prefix. Every arm was checked against the original global detector and observable matrices on the 12-round records.

**BB-288 transfer.** The new `bb_288` preset uses $\ell=m=12$, $A=x^3+y^2+y^7$ and $B=y^3+x+x^2$. The nominal parameters are `[[288,12,18]]` as listed in [Bravyi et al., Table 3](https://arxiv.org/pdf/2308.07915#page=8). The v1.1 wheel receives the same graph from the new circuit builder with its largest supported calibration, distance 12. The v1.2 distance-18 configuration intentionally reuses those frozen coefficients. BB-288 data did not enter that calibration.

The [comparison figure](results/continuous_v120/comparison.png) shows pointwise paired 95% intervals and warm batch timings. The [report](results/continuous_v120/report.json) includes a Holm correction for the eight primary cell comparisons. Each timing is the median of four calls per method, with both orders on 48 records from each sampler seed. We used eight workers on logical CPUs 0, 2, …, 14 of an Intel Core i9-14900KF. Sampling, plan construction, lazy template initialization, JIT and parity checks ran outside the timer. The average weights each setting by its shot count. These values measure throughput on this workload.

### 17.2 Long continuous streams

The [online decoder](src/getqldpc/continuous.py) builds a reference circuit of at most 11 rounds for the default policy. It reuses local models for preparation, interior rounds and readout. Each stream retains only a syndrome buffer, frame and counters. The plan also holds the shared local decoder matrices. Its size depends on the code and maximum lookahead. Unlike a full-record plan, it needs no matrix proportional to the total number of rounds.

The [long-run study](results/continuous_v120/long/report.json) used eight independent records per code at 0.20% physical error. The simulator sampled each full circuit. The decoder received one block at a time, with a final-round marker before readout. It made **14,291 commits over 28,672 check rounds**. The archive keeps the input, fault IDs, frame after each commit and widths for replay.

| Code | Rounds per record | Detector bits per record | Stream buffer in detector entries | Commits | Failed records |
|---|---:|---:|---:|---:|---:|
| BB-36 | 1,024 | 36,864 | 288 | 4,086 | 4/8 |
| BB-72 | 1,024 | 73,728 | 576 | 4,085 | 2/8 |
| BB-144 | 1,024 | 147,456 | 1,152 | 4,083 | 0/8 |
| BB-288 | 512 | 147,456 | 2,304 | 2,037 | 0/8 |

These runs check bounded buffering and continuity. They give little precision on reliability. Even 0/8 has a Wilson 95% upper limit near 32.4% for whole-record failure. The test does not measure hardware latency, total peak memory or a per-round logical error rate.

### 17.3 Threshold and effective distance

To separate size effects from changes in logical qubit count, we compared BB-72, BB-144 and BB-288, all with $k=12$. This is a separate **three-round, full-history Refined** study. It tests cross-size transfer without window truncation. It cannot establish a threshold for arbitrarily long adaptive streams.

The [primary grid](results/continuous_v120/scaling/report.json) has 135,168 records across 33 settings, with four sampler seeds and two Relay seeds per setting. The low-noise fit uses binomial likelihood for $P_L=A p^s$, including zero counts. Following Section 14, the distance proxy is $2s$. The plot shows 95% profile intervals. At the primary cutoff, BB-288 contributes only 16 failures. Removing 0.40% leaves five, below the reporting minimum. Raising the cutoff to 0.45% changes the BB-288 estimate from 17.52 to 15.07. The intervals describe a fitted slope over that range and do not establish a change in algebraic code distance.

<p align="center">
  <img src="results/continuous_v120/scaling/scaling.png" alt="Measured block error curves and effective distance profiles for three codes with 12 logical qubits" width="1150" />
</p>

The [joint binomial model](src/getqldpc/finite_size.py) fits a common crossing $p_c$ and exponent $\nu$ over the shared critical grid.

$$
\operatorname{logit}(P_L) = a + b (d/12)^{1/\nu} \log(p/p_c).
$$

The model uses nominal distance as the size variable. We require a positive slope, an interior crossing, $0 < 1/\nu < 4$, adequate expected counts, a binomial deviance goodness-of-fit p-value of at least 0.05, and bounded 95% profile intervals. The inference conditions on the chosen Relay seeds. The primary 0.50%–0.70% interval contained no pairwise crossing.

An [independent follow-up](results/continuous_v120/scaling/followup/report.json) used 61,440 fresh records at five higher rates. Interpolation on log physical error gave BB-72/144 at **0.767%**, BB-72/288 at **0.727%** and BB-144/288 at **0.697%**. All three have overlapping pointwise Wilson intervals at one or both bracket endpoints. The common crossing model failed its fit check (deviance 56.05 on 11 degrees of freedom, p = 4.97 × 10⁻⁸). Dropping either endpoint also failed. **We withhold a common threshold and critical exponent.** More code sizes and experiments with rounds growing with distance would help distinguish finite-size corrections from a poor scaling model.

<p align="center">
  <img src="results/continuous_v120/scaling/followup/scaling.png" alt="Independent high-noise sweep with pairwise crossings and three rejected joint scaling fits" width="1150" />
</p>

### 17.4 Stream a record and reproduce the results

This example uses Stim to supply one record. A live source can push detector blocks in measurement order without constructing a full-record graph.

```python
import getqldpc as q

code = q.AVAILABLE_PRESETS["bb_72"]()
schedule = q.build_bb_algebraic_schedule(code, (5, 1, 2, 6, 3, 0), (0, 3, 6, 1, 4, 5))
noise = q.NoiseModelConfig(p=0.0035, model="si1000")
cfg = q.make_refined_relay_lsd_config(distance=code.nominal_distance)
plan = q.ContinuousWindowDecoder(code, schedule, cfg, noise=noise)
rounds = 24
circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=rounds, noise=noise)
record = circuit.compile_detector_sampler(seed=42).sample(1)[0]
sizes = q.projective_round_sizes(code, rounds)
try:
    stream = plan.stream()
    offset = 0
    for i, size in enumerate(sizes[:-1]):
        block = record[offset:offset + size]
        for event in stream.push(block, last=(i == rounds - 1)):
            print(event.stop_block, event.width, event.frame)
        offset += size
    prediction = stream.flush(record[offset:]).frame
finally:
    plan.close()
```

A single push can produce several commits as the window contracts. Each event exposes `fault_ids`, the cumulative `frame`, `retried` and `revised`. When an ending is unannounced, call `flush(readout)` directly. A prefix already committed using a bulk boundary stays fixed. Marking the last check with `last=True` enables the terminal template when the window ends exactly there. A contradictory prefix raises an error. Use a fresh stream for each record. To compare a fixed width of six with retries enabled, pass `min_width=6, max_width=6, retry=True`.

The following commands replay the recorded decisions without resampling. The version comparison uses the installed code with the recorded v1.1 settings during replay. Build a trusted v1.1.0 wheel with `uv build --wheel` in [this checkout](https://github.com/GetlinDu/Getqldpc/tree/2a9301f529c50af72ec2fd8ebf3d87e973678678) to rerun the timed comparison.

```bash
uv run python benchmarks/compare_continuous.py --replay --output-dir results/continuous_v120
uv run python benchmarks/compare_continuous.py --replay --confirm --output-dir results/continuous_v120
uv run python benchmarks/continuous_memory.py --replay --output-dir results/continuous_v120/long
uv run python benchmarks/compare_scaling.py --replay --output-dir results/continuous_v120/scaling
uv run python benchmarks/compare_scaling.py --replay --followup --output-dir results/continuous_v120/scaling
```

Run the studies into a new directory. For timing, use an idle CPU with the same affinity across versions.

```bash
uv run python benchmarks/compare_continuous.py --v110 getqldpc-1.1.0-py3-none-any.whl --workers 8 --output-dir results/my_continuous
uv run python benchmarks/compare_continuous.py --v110 getqldpc-1.1.0-py3-none-any.whl --confirm --workers 8 --output-dir results/my_continuous
uv run python benchmarks/continuous_memory.py --workers 8 --output-dir results/my_continuous/long
uv run python benchmarks/compare_scaling.py --workers 12 --output-dir results/my_continuous/scaling
uv run python benchmarks/compare_scaling.py --workers 12 --followup --output-dir results/my_continuous/scaling
```
