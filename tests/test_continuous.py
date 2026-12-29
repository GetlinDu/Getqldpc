"""Causal expansion, repeated DEM templates and equivalence to a finite circuit."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from getqldpc import continuous
from getqldpc.ablation import ARCHIVED
from getqldpc.codes import AVAILABLE_PRESETS
from getqldpc.continuous import ContinuousWindowDecoder
from getqldpc.decoder import make_refined_relay_lsd_config
from getqldpc.dem_analysis import DEMHypergraph
from getqldpc.encoding import NoiseModelConfig, build_bb_algebraic_schedule, compile_projective_encoding_circuit
from getqldpc.window import SlidingWindowDecoder, projective_round_sizes


@pytest.fixture(scope="module")
def setup():
    code = AVAILABLE_PRESETS["bb_36"]()
    return code, build_bb_algebraic_schedule(code, *ARCHIVED), make_refined_relay_lsd_config(distance=6)


def _sample(setup, rounds, basis="Z", shots=3):
    code, schedule, _ = setup
    circuit = compile_projective_encoding_circuit(code, schedule, rounds=rounds, basis=basis,
                                                  noise=NoiseModelConfig(p=.003))
    graph = DEMHypergraph.from_stim_dem(circuit.detector_error_model(approximate_disjoint_errors=True))
    return graph, projective_round_sizes(code, rounds, basis), circuit.compile_detector_sampler(seed=426).sample(shots)


def _events(plan, sizes, syndrome, announce=True):
    stream = plan.stream()
    blocks = np.split(syndrome, np.cumsum(sizes)[:-1])
    events = []
    for i, part in enumerate(blocks[:-1]):
        events.extend(stream.push(part, last=announce and i == len(blocks) - 2))
    events.append(stream.flush(blocks[-1]))
    assert [0] + [e.stop_block for e in events] == [e.start_block for e in events] + [len(sizes)]
    np.testing.assert_array_equal(stream.frame, events[-1].frame)
    return events


def _check_global(graph, syndrome, events):
    ids = np.concatenate([event.fault_ids for event in events])
    assert np.all(np.diff(ids) > 0)
    np.testing.assert_array_equal(np.bitwise_xor.reduce(graph.h_dem[:, ids], axis=1), syndrome)
    np.testing.assert_array_equal(np.bitwise_xor.reduce(graph.obs_matrix[:, ids], axis=1), events[-1].frame)
    return ids


@pytest.mark.parametrize("rounds,basis,stride", [(1, "Z", 2), (6, "X", 2), (14, "Z", 2), (13, "X", 1)])
def test_fixed_width_matches_finite_plan_including_global_fault_ids(setup, rounds, basis, stride):
    graph, sizes, shots = _sample(setup, rounds, basis)
    offline = SlidingWindowDecoder(graph, sizes, setup[-1], window_size=6, commit_size=stride)
    plan = ContinuousWindowDecoder(*setup, noise=NoiseModelConfig(p=.003), basis=basis,
                                   min_width=6, max_width=6, commit_size=stride)
    for syn in shots:
        obs, hard = offline.decode_detailed(syn)
        events = _events(plan, sizes, syn)
        np.testing.assert_array_equal(events[-1].frame, obs)
        np.testing.assert_array_equal(_check_global(graph, syn, events), np.flatnonzero(hard))
    plan.close()
    offline.close()


def test_residual_trigger_expands_then_contracts_on_the_same_push(setup):
    graph, sizes, _ = _sample(setup, 6)
    plan = ContinuousWindowDecoder(*setup, noise=NoiseModelConfig(p=.003), min_width=4,
                                   max_width=6, threshold=1)
    # A single early fault triggers expansion. Retiring it leaves an empty
    # residual, so the next four blocks can commit immediately as well.
    syn = graph.h_dem[:, 0].copy()
    stream = plan.stream()
    blocks = np.split(syn, np.cumsum(sizes)[:-1])
    for block in blocks[:-2]:
        assert not stream.push(block)
    left, right = stream.push(blocks[-2], last=True)
    assert (left.width, right.width) == (6, 4)
    assert left.observed_blocks == right.observed_blocks == 6
    _check_global(graph, syn, [left, right, stream.flush(blocks[-1])])
    assert plan.decode_detailed(syn)[1] == (6, 4, 3)
    # If measurement stops while waiting for expansion, include the terminal
    # data readout and solve exactly the available suffix.
    short, sizes, _ = _sample(setup, 5)
    events = _events(plan, sizes, short.h_dem[:, 0])
    assert len(events) == 1 and events[0].width == 6
    _check_global(short, short.h_dem[:, 0], events)
    plan.close()


def test_online_adaptivity_carries_boundary_frame_without_future_measurements(setup):
    graph, sizes, shots = _sample(setup, 18, shots=6)
    original = shots.copy()
    plan = ContinuousWindowDecoder(*setup, noise=NoiseModelConfig(p=.003), min_width=4, max_width=6)
    lo, hi = sum(sizes[:2]), sum(sizes[:6])
    local = graph.h_dem[lo:hi]
    included = ~graph.h_dem[:lo].any(axis=0)
    bias = np.prod(1. - 2. * local[:, included] * graph.priors[included], axis=1)
    q = .5 * (1. - bias)
    assert plan.threshold == np.ceil(q.sum() + .5 * np.sqrt((q * (1. - q)).sum()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        predictions = np.vstack(list(pool.map(plan.decode_batch, np.array_split(shots, 2))))
    for syn, pred in zip(shots, predictions):
        events = _events(plan, sizes, syn)
        _check_global(graph, syn, events)
        _check_global(graph, syn, _events(plan, sizes, syn, announce=False))
        actual, widths = plan.decode_detailed(syn)
        np.testing.assert_array_equal(actual, pred)
        np.testing.assert_array_equal(pred, events[-1].frame)
        assert widths == tuple(e.width for e in events)
        assert set(widths[:-1]) <= {4, 6} and widths[-1] <= 6
    np.testing.assert_array_equal(shots, original)
    plan.close()


def test_unknown_length_stream_reuses_bounded_templates(setup, monkeypatch):
    lengths = []
    original = continuous.compile_projective_encoding_circuit

    def build(*args, **kwargs):
        lengths.append(kwargs["rounds"])
        return original(*args, **kwargs)

    monkeypatch.setattr(continuous, "compile_projective_encoding_circuit", build)
    plan = ContinuousWindowDecoder(*setup, min_width=4, max_width=6, noise=NoiseModelConfig(p=0))
    stream = plan.stream()
    stream.push(np.zeros(18))
    for i in range(1, 512):
        stream.push(np.zeros(36))
        assert stream._buffer.size == 6 * 36
        if i >= 7:
            assert len(plan._templates) == 2
    assert not stream.flush(np.zeros(18)).frame.any()
    assert lengths == [9] and len(plan._templates) == 3
    plan.close()


def test_invalid_inputs_and_infeasible_prefix_are_explicit(setup):
    for kwargs in (dict(min_width=3.5), dict(commit_size=6), dict(threshold=0), dict(max_width=5)):
        with pytest.raises(ValueError):
            ContinuousWindowDecoder(*setup, **kwargs)
    plan = ContinuousWindowDecoder(*setup, min_width=3, max_width=4, noise=NoiseModelConfig(p=0))
    for bad in (np.zeros(17), np.ones((2, 18)), np.zeros(37)):
        with pytest.raises(ValueError, match="complete"):
            plan.decode_detailed(bad)
    with pytest.raises(ValueError, match="complete"):
        plan.decode_batch(np.empty((0, 17)))
    assert plan.decode_batch(np.empty((0, 36))).shape == (0, 4)
    stream = plan.stream()
    with pytest.raises(ValueError, match="boolean"):
        stream.push(np.zeros(18), last="no")
    with pytest.raises(ValueError, match="at least"):
        stream.flush(np.zeros(18))
    with pytest.raises(ValueError, match="binary"):
        stream.push(np.full(18, 2))
    stream.push(np.zeros(18), last=True)
    with pytest.raises(ValueError, match="Last"):
        stream.push(np.zeros(36))
    stream.flush(np.zeros(18))
    with pytest.raises(ValueError, match="flushed"):
        stream.flush(np.zeros(18))
    failed = plan.stream()
    failed.push(np.ones(18))
    for _ in range(2):
        failed.push(np.zeros(36))
    with pytest.raises(ValueError, match="Unsatisfied"):
        failed.push(np.zeros(36))
    with pytest.raises(ValueError, match="failed"):
        failed.flush(np.zeros(18))
    plan.close()
