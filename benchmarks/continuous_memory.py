"""Exercise long SI1000 streams. Only the sampler uses the full circuit."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import stim

import getqldpc as q
from getqldpc import ablation


CASES = {"bb_36": 1024, "bb_72": 1024, "bb_144": 1024, "bb_288": 512}


def _trace(plan, sizes, syndrome, *, count_retries=False):
    stream = plan.stream()
    events = []
    offset = start = 0
    for seen, size in enumerate(sizes, 1):
        block = syndrome[offset:offset + size]
        offset += size
        terminal = seen == len(sizes)
        commits = (stream.flush(block),) if terminal else stream.push(block, last=seen == len(sizes) - 1)
        for event in commits:
            if (event.start_block != start or event.observed_blocks != seen
                    or not 0 < event.stop_block - start <= event.width <= seen - start <= plan.max_width):
                raise ValueError("Noncontiguous or noncausal commitment")
            start = event.stop_block
            events.append(event)
    if start != len(sizes) or offset != len(syndrome):
        raise ValueError("Stream did not consume the entire record")
    faults = np.concatenate([e.fault_ids for e in events])
    if np.any(np.diff(faults) <= 0):
        raise ValueError("Fault IDs must advance across commits")
    result = dict(
        events=np.array([(e.start_block, e.stop_block, e.observed_blocks, e.width, len(e.fault_ids))
                         for e in events], dtype=np.int64),
        frames=np.packbits([e.frame for e in events], axis=1),
        faults=faults,
    )
    if count_retries:
        result["retry_counts"] = np.array([sum(e.retried for e in events), sum(e.revised for e in events)])
    return result


def _run(cell, workers, archive=None):
    code = q.AVAILABLE_PRESETS[cell["code"]]()
    schedule = q.build_bb_algebraic_schedule(code, *cell["schedule"])
    noise = q.NoiseModelConfig(p=cell["p"], model="si1000")
    sizes = q.projective_round_sizes(code, cell["rounds"])
    prefix = str(cell["index"]) + "_"
    if archive is None:
        circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=cell["rounds"], noise=noise)
        sampler = circuit.compile_detector_sampler(seed=cell["sampler_seed"])
        syn, truth = sampler.sample(cell["shots"], separate_observables=True)
        obs = np.packbits(truth, axis=1)
    else:
        syn = np.unpackbits(archive[prefix + "dets"], count=sum(sizes), axis=1)
        obs = archive[prefix + "obs"]
    plan = q.ContinuousWindowDecoder(code, schedule, q.DecoderConfig(**cell["config"]),
                                     noise=noise, seed=cell["decoder_seed"])
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            traces = list(pool.map(lambda row: _trace(plan, sizes, row), syn))
    finally:
        plan.close()

    pred = np.stack([t["frames"][-1] for t in traces])
    if pred.shape != obs.shape or len(pred) != cell["shots"]:
        raise ValueError("Inconsistent shot or observable count")
    widths = Counter(str(w) for t in traces for w in t["events"][:-1, 3])
    tails = Counter(str(t["events"][-1, 3]) for t in traces)
    summary = dict(
        failures=int(np.any(pred != obs, axis=1).sum()), detectors=sum(sizes),
        min_width=plan.min_width, max_width=plan.max_width, commit_size=plan.commit_size,
        buffer_detectors=plan.max_window_detectors, templates=len(plan._templates),
        reference_rounds=len(plan._reference.offsets) - 2, threshold=plan.threshold, retry=plan.retry,
        commits=sum(widths.values()) + len(traces), widths=dict(widths), terminal_widths=dict(tails),
    )
    out = dict(dets=np.packbits(syn, axis=1), obs=obs, pred=pred)
    out.update({f"{i}_{k}": v for i, trace in enumerate(traces) for k, v in trace.items()})
    return summary, {prefix + key: value for key, value in out.items()}


def measure(directory, workers=8, shots=8, rounds=None, codes=CASES):
    report = dict(study="continuous_memory", getqldpc=q.__version__, stim=stim.__version__,
                  basis="Z", noise="si1000", workers=workers, cells=[])
    data = {}
    for i, name in enumerate(codes):
        code = q.AVAILABLE_PRESETS[name]()
        cfg = q.make_refined_relay_lsd_config(distance=code.nominal_distance)
        cell = dict(index=i, code=name, rounds=rounds or CASES[name], shots=shots, p=.002,
                    schedule=ablation.ARCHIVED, sampler_seed=1260000 + i, decoder_seed=1261000 + i,
                    config=asdict(cfg))
        summary, arrays = _run(cell, workers)
        cell.update(summary)
        report["cells"].append(cell)
        data.update(arrays)
        print(name, cell["rounds"], "rounds", summary, flush=True)
    ablation._save_report(directory, report, data)


def replay(directory, workers=8):
    report = ablation._load_report(directory)
    if report["study"] != "continuous_memory":
        raise ValueError("Expected a continuous memory study")
    checked = 0
    with ablation._open_archive(directory, report) as archive:
        for cell in report["cells"]:
            summary, arrays = _run(cell, workers, archive)
            if any(value != cell[key] for key, value in summary.items()):
                raise ValueError("Stream summary mismatch")
            for key, array in arrays.items():
                np.testing.assert_array_equal(array, archive[key], err_msg=key)
            checked += summary["commits"]
            print(cell["code"], checked, "commits verified", flush=True)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/my_continuous/long"))
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--rounds", type=int, help="Override all durations for a short check")
    parser.add_argument("--code", choices=CASES, help="Run only this code")
    args = parser.parse_args()
    if args.workers < 1 or args.shots < 1 or (args.rounds is not None and args.rounds < 1):
        parser.error("Workers, shots and rounds must be positive")
    if args.replay:
        replay(args.output_dir, args.workers)
    else:
        measure(args.output_dir, args.workers, args.shots, args.rounds, [args.code] if args.code else CASES)
