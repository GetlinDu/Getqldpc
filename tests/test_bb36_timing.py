"""Check the archived BB-36 timing protocol without timing real decoders."""

from itertools import count, permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import time_bb36

    return time_bb36


@pytest.mark.parametrize("fault", [None, "archive", "unstable"])
def test_two_relay_blocks_warmup_balanced_orders_and_prediction_checks(timing, monkeypatch, fault):
    methods = timing.METHODS
    calls, closed = [], []

    class Decoder:
        def __init__(self, graph, config, seed):
            self.method = config["method"]
            self.seed = seed

        def decode_batch(self, batch, workers):
            assert workers == 8
            calls.append((self.seed, self.method, len(batch)))
            pred = batch ^ self.seed
            if fault == "unstable" and self.method == "refined" and len(batch) == 512:
                pred[0, 0] ^= 1
            return pred, None

        def close(self):
            closed.append((self.seed, self.method))

    package = SimpleNamespace(CoDesignedQLDPCDecoder=Decoder, DecoderConfig=dict)
    configs = {m: dict(method=m) for m in methods}
    syn = np.zeros((2048, 1), dtype=np.uint8)
    syn[512::1024] = 1
    packed = np.packbits(np.concatenate([syn[:1024], syn[1024:] ^ 1]), axis=1)
    data = {"1_transfer_pred": packed, "1_memory_pred": packed.copy()}
    if fault == "archive":
        # A mismatched prediction outside the timed subset must also fail.
        data["1_memory_pred"][1800] ^= 128
    args = (dict(index=1, decoder_seeds=[0, 1]), None, syn, data, dict.fromkeys(methods, package), configs, 8)
    monkeypatch.setattr(timing, "perf_counter_ns", count(0, 512000).__next__)
    if fault:
        with pytest.raises(AssertionError):
            timing._measure(*args)
        assert set(closed) == {c[:2] for c in calls}
        return

    results = timing._measure(*args)
    assert set(timing.ORDERS) == set(permutations(methods))
    expected = []
    for seed, orders in enumerate((timing.ORDERS, timing.ORDERS[::-1])):
        expected.extend((seed, m, 1024) for m in methods)
        expected.extend((seed, m, 512) for order in orders for m in order)
    assert calls == expected
    assert closed == [(seed, m) for seed in (0, 1) for m in methods]
    for m in methods:
        assert results[m] == dict(us_per_shot=1., timings_us_per_shot=[1.] * 12)


def test_aggregate_weights_medians_by_archive_shots(timing):
    cells = [dict(shots=n, decoders={m: dict(us_per_shot=t) for m in timing.METHODS})
             for n, t in ((1024, 40.), (3072, 80.))]
    assert timing._pool(cells) == dict(shots=4096, us_per_shot=dict.fromkeys(timing.METHODS, 70.))
