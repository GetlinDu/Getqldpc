# Architecture and physical models

[Home](../README.md) · [Python API](api.md) · [CLI](cli.md) · [Research index](studies/README.md)

A schedule changes the circuit, so it changes both the detector model and what counts as a likely correction. The evaluation unit is a **circuit, noise model and decoder configuration**. When testing a decoder change alone, keep the first two fixed and compare the same detector records and logical labels.

```mermaid
flowchart LR
  C["CSS code"] --> S["Verified CNOT schedule"]
  S --> Q["Stim circuit"]
  N["Noise, basis, rounds"] --> Q
  Q --> G["Detector error model"]
  Q --> R["Detector records"]
  G --> D["Decoder"]
  R --> D
  D --> P["Predicted logical flips"]
  P --> E["Evaluation"]
  Q -->|Logical labels| E
```

| Responsibility | Source | Boundary |
|---|---|---|
| GF(2) and codes | [gf2](../src/getqldpc/gf2.py), [codes](../src/getqldpc/codes.py) | Check matrices and logical operators |
| Circuits and graph analysis | [encoding](../src/getqldpc/encoding.py), [dem_analysis](../src/getqldpc/dem_analysis.py) | Stim circuits, detector adjacency, priors and logical signatures |
| Decoding | [decoder](../src/getqldpc/decoder.py), [shared kernels](../src/getqldpc/_kernels.py), [window](../src/getqldpc/window.py), [continuous](../src/getqldpc/continuous.py) | Predictions and diagnostics. The decoder receives no simulated truth |
| Evaluation | [codesign](../src/getqldpc/codesign.py), [benchmark](../src/getqldpc/benchmark.py), [ablation](../src/getqldpc/ablation.py), [finite_size](../src/getqldpc/finite_size.py) | Search, sampling, paired comparisons, inference and replay |
| Data and user interfaces | [archive](../src/getqldpc/archive.py), [outputs](../src/getqldpc/outputs.py), [api](../src/getqldpc/api.py), [cli](../src/getqldpc/cli.py) | File formats, output checks and named presets |

## 1.1 Codes and binary algebra

`gf2.py` packs 64 columns per word. Ordered elimination, rank, kernel bases and quotient spaces support code construction and post-processing. For a CSS code, the checks satisfy $H_X H_Z^T=0$ over GF(2). Logical operators are paired so that $L_X L_Z^T=I_k$.

`load_code(name)` constructs one of the following presets. Other constructors support bivariate bicycle (BB), generalized bicycle and hypergraph product (HGP) codes. Distances below are nominal inputs. A randomized distance upper bound and a fitted circuit slope answer different questions.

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

## 1.2 Circuits and noise

`SyndromeSchedule.verify` checks that every required edge occurs once and that each tick uses disjoint qubits. For every X/Z check pair, an even number of shared data qubits must encounter the X gate before the Z gate. This condition prevents coupling the two ancillas through the schedule.

For the built-in weight-six BB family, `get_universal_bb_depth7_schedules` enumerates 8,496 schedules. The sequential baseline has 12 CNOT layers. General CSS schedules use bipartite edge coloring. Projective preparation initializes a product state and projects it by measuring stabilizers. Coherent preparation first synthesizes a unitary encoder by pivot selection, then measures verification rounds.

| Noise model | Two-qubit gates | One-qubit gates and active idle | Reset | Measurement | Readout idle |
|---|---|---|---|---|---|
| `si1000` | $p$ | $0.1p$ | $2p$ | $2p$ | $2p$ |
| `uniform` | $p$ | $p$ | $p$ | $p$ | $p$ |
| `phenomenological` | — | Data noise $p$ once per round | — | $p$ | — |
| `code_capacity` | — | Data noise $p$ before the first round | — | — | — |

SI1000 probabilities shown as $2p$ are capped at 0.49. The table summarizes [NoiseModelConfig](../src/getqldpc/encoding.py) and the circuit builders. Select the same noise model when compiling the graph and sampling detector records.

## 1.3 Detector graph

Each DEM column represents a fault with a detector signature, a logical signature and a prior probability. Independent mechanisms with identical signatures merge by odd parity, $p_1(1-p_2)+p_2(1-p_1)$. The topology report measures silent logical events, conflicting logical labels, short cycles and low-weight logical patterns. The census verifies the detector and logical vectors for candidate triples and quartets found using 64-bit signatures.

A stage-one search can screen only 380 columns for quartets. Check `w4_truncated` and `w4_faults_considered`. A truncated search without hits gives no distance estimate. A complete census without hits through weight four gives a lower bound of five in the merged model. The optimizer recounts the baseline and shortlisted circuits in full.

## 1.4 Cycle-Aware Horizontally Layered Serial Cycle-Relay-LSD Decoder

1. Serial normalized min-sum updates the posterior after each check. With four-cycle weighting enabled, the variable gain is

   $$
   \alpha_e = \frac{\alpha_{\mathrm{NMS}}}{1 + \beta_{C_4}\ln(1+c_4(e))}
   $$

   Here $c_4(e)$ counts incident four-cycles. See the [controlled ablation](studies/damping.md) for the measured effect of damping across schedules.

2. After an unconverged initial leg, the Relay stages mix prior and posterior weights and retry message passing. Each sweep is linear in the number of graph edges. The total work depends on the number of sweeps and any subsequent recovery.
3. Localized statistics decoding (LSD) grows clusters from residual checks and solves the restricted systems with ordered statistics decoding (OSD). The full-record implementation also supports global OSD. [Preset choices](api.md#decoder-presets) control review, candidate expansion and recovery.

A finite [sliding window](studies/windows.md) bounds the input buffer but retains a plan for a known history. The [continuous plan](studies/continuous.md) reuses local models at the initial boundary, in the bulk and at readout. It requires repeated projective measurements with faults spanning at most two adjacent detector blocks.

## 1.5 Joint search and measurement

Stage one explores schedules and optional coherent encoder pivots, ranks their detector graphs, and keeps a shortlist. Stage two evaluates decoder configurations on validation data for each circuit. With at least two trials, matched candidates compare damping 0.12 and 0 using the same records and Relay settings. The selected pair minimizes

$$
\mathcal{L}=\mathrm{LER}_{\mathrm{val}}+\lambda_{\mathrm{conv}}(1-R_{\mathrm{pure\ BP}})+\lambda_{\mathrm{iter}}\frac{\bar I}{I_{\max}}+\lambda_{\mathrm{clust}}\frac{S^{\mathrm{shot}}_{p99}}{N_{\mathrm{DEM}}}.
$$

The last term uses each shot's largest elimination cluster, including a zero for pure BP. Final evaluation reports block error rates, Wilson intervals, iterations and cluster tails. The CLI's descriptive effective-distance fit uses up to four low-noise points with at least three errors and a block error rate below 0.5. For log–log slope $t$, it reports $2t$ for even nominal distance and $\max(0, 2t-1)$ for odd distance.

The [finite-size study](studies/continuous.md#threshold-and-effective-distance) separately fits binomial counts and tests whether a common crossing is supported. Its three-round results cannot establish an asymptotic streaming threshold.
