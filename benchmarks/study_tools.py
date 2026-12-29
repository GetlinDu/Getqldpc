"""Shared baseline loading and stream tracing for the reproduction scripts."""

import importlib.util
import sys
from zipfile import ZipFile

import numpy as np


def load_baseline(wheel, directory, version="0.3.0"):
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("getqldpc/") and name.endswith(".py"):
                archive.extract(name, directory)
    spec = importlib.util.spec_from_file_location(
        "getqldpc_v" + version.replace(".", ""), directory / "getqldpc" / "__init__.py"
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    if package.__version__ != version:
        raise ValueError(f"Expected a v{version} wheel")
    return package


def trace_stream(plan, sizes, syndrome, *, count_retries=False):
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
