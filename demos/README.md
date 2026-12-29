# Getqldpc demos

[Project home](../README.md) · [Python API](../docs/api.md) · [Full studies and reproducibility](../docs/studies/README.md)

Choose one script from the table. Each runs independently and prints its results to the terminal. The examples leave the published data untouched and require no historical wheels.

Use a checkout of the repository with Python 3.11–3.13. From its root, run `uv run python demos/quickstart.py`. With an activated virtual environment, install once with `python -m pip install -e .` and use the commands below. The first call to a Numba kernel can take extra time to compile.

| Question | Run from the repository root | What runs locally |
|---|---|---|
| [How do I decode one record?](quickstart.py) | `python demos/quickstart.py` | Simulate and decode a BB-36 record |
| [What changed in the circuit?](codesign.py) | `python demos/codesign.py` | Rebuild two schedules and recount graph hazards |
| [Do workers give the same predictions?](throughput.py) | `python demos/throughput.py` | Compare two batch paths and summarize historical timings |
| [Can a correction introduce an error?](replay.py) | `python demos/replay.py` | Re-decode two archived BB-144 records |
| [How do I supply one round at a time?](stream.py) | `python demos/stream.py` | Stream a simulated BB-72 record and check the final frame |
| [Which window policy helped?](windows.py) | `python demos/windows.py` | Recompute paired differences from saved predictions |
| [Do the curves support a threshold?](scaling.py) | `python demos/scaling.py` | Refit two independent grids of measured counts |

The quickstart and stream examples generate their own inputs. Keep the checkout's [results directory](../results/) for the other examples. The [research studies](../docs/studies/README.md) explain how to resample or rerun complete version comparisons.

## Decode one record

The quickstart constructs a BB-36 circuit and a detector error model (DEM). It passes **108 detector bits** to the decoder and predicts **four logical flips**. Look for `Syndrome verified`, which means the inferred faults explain the detector pattern. Compare the predicted flips to the simulated flips separately. Two fault patterns can explain the same syndrome and disagree on a logical bit.

This single record demonstrates the interface. Stim can sample differently across versions and machines. To estimate a block logical error rate, count the fraction of records with at least one incorrect logical bit.

## Compare circuit schedules

The [BB-36 demo](codesign.py) rebuilds the baseline and the saved co-designed schedule at **0.175% SI1000 noise**, with three rounds of projective Z preparation and syndrome extraction. It recomputes the number of four-cycles and the number of undetectable four-fault patterns that flip logical bits ($W_4$) in each merged DEM.

| Schedule | CNOT depth | Four-cycles | Corrected $W_4$ |
|---|---:|---:|---:|
| Baseline | 12 | 935,262 | 1,512 |
| Co-designed | 7 | 365,832 | 0 |

The v0.1.0 report undercounted $W_4$. Use the fresh count above for that metric. The second part of the demo reads the [historical Monte Carlo results](../results/bb_36_projective_si1000.json) at **0.20%**. Block failures were 158/2,000 for baseline BP-OSD and 26/3,000 for the co-designed pipeline. Both the circuit and decoder changed. See the [original comparison](../docs/studies/codesign.md) and [fixed-schedule controls](../docs/studies/damping.md) for the scope of this result.

## Check parallel decoding

The [throughput demo](throughput.py) verifies that one and four workers in the installed version make the same predictions on a fresh 256-record batch. It then derives speedups from [archived raw times](../results/decoder_v020.json) on one machine. At 0.20% noise, v0.2.0 achieved **1.24×** throughput with one worker and **4.34×** with four, both relative to v0.1.1 with one worker. These historical ratios depend on the [hardware and timing protocol](../docs/studies/throughput.md).

![BB-36 batch time and traced allocation comparison for v0.1.1 and v0.2.0](../results/decoder_v020.png)

## Replay a correction and a new error

The [replay demo](replay.py) verifies the shot archive checksum, then runs the installed decoder with the two saved configurations. Inspect the simulated and predicted flips in cell 17 of the [v1.1 experiment](../results/refined_v110/report.json). The cell uses BB-144, three projective Z rounds and 0.30% SI1000 noise.

| Selected shot | Memory | Refined |
|---:|---|---|
| 282 | Failed | Correct |
| 2109 | Correct | Failed |

These examples illustrate both outcomes. Across **all 16,384 records in that cell**, Refined rescued 32 records and introduced two failures. The block error rate fell from 0.2625% to 0.0793%, a paired change of −0.1831 percentage points (95% CI −0.2649 to −0.1171). The [full study](../docs/studies/windows.md) explains why that gain varies across settings.

![Refined versus Memory across 25 settings, with paired intervals and decoding time](../results/refined_v110/comparison.png)

## Stream 24 rounds

The [stream demo](stream.py) uses Stim as a data source. For each check round, `stream.push(block)` can produce zero or more permanent commits. If the last check is known, pass `last=True` on that check. Supply the terminal detector block once to `stream.flush(readout)`. Start a fresh stream for each record.

The demo checks the final frame against `predict` with the same plan and record. The stream buffer holds up to 576 detector entries for this configuration. That count excludes the simulator's record and the plan's shared matrices. See the [long streams experiment](../docs/studies/continuous.md) for larger codes.

## Separate adaptive width from retry

The [window comparison](windows.py) checks the archive checksum and scores all four methods on the same 6,656 twelve-round records. These cover BB-36, BB-72, BB-144 and BB-288 under 0.35% and 0.50% SI1000 noise.

| Method in the output | Policy | Block failures |
|---|---|---:|
| `fixed` | Fixed width 6 | 1,493 |
| `width_only` | Adaptive width without retry | 1,502 |
| `retry_only` | Fixed width 6 plus retry | 1,326 |
| `adaptive` | Adaptive width plus retry | 1,348 |

Adaptive width with retries reduced the pooled failure rate by **2.18 percentage points** against fixed width 6. The archived warm batch time rose **43.9%**, from 6.93 to 9.97 ms per record. Width alone showed no clear gain. The comparison between the two retry policies was also inconclusive. The [figure](../results/continuous_v120/comparison.png) breaks down the settings. BB-36 and BB-72 account for 77% of the records.

## Check a proposed threshold

The [scaling demo](scaling.py) refits counts from **three-round, full-history** Refined decoding. The BB-288 effective distance proxy is 17.52 with a 95% profile interval of 8.45–30.12. Removing the highest fit rate leaves five failures, too few to report a slope. This proxy describes a fitted noise range and cannot establish algebraic code distance.

The [primary grid](../results/continuous_v120/scaling/scaling.png) gives an unbracketed common crossing. The [independent follow-up](../results/continuous_v120/scaling/followup/scaling.png) has three uncertain pairwise crossings, and the joint model fails its goodness-of-fit check. The demo therefore withholds a common threshold and critical exponent. These experiments do not estimate a threshold for a continuous stream.
