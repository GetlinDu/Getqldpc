"""Fixed-memory online decoding for repeated projective syndrome extraction."""

from copy import copy
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np
from scipy.sparse import csc_matrix

from .codes import CSSCode
from .decoder import DecoderConfig
from .dem_analysis import DEMHypergraph
from .encoding import NoiseModelConfig, SyndromeSchedule, compile_projective_encoding_circuit
from .window import WindowCommit, _project, projective_round_sizes


@dataclass(frozen=True)
class ContinuousCommit(WindowCommit):
    """A permanent correction. Width counts the detector blocks used to decide it."""

    width: int
    retried: bool
    revised: bool


@dataclass(frozen=True)
class _TemplateSource:
    """Keep the sparse incidence and labels needed by _project, freeing the dense reference matrix."""

    num_observables: int
    obs_matrix: np.ndarray
    priors: np.ndarray
    matrix: csc_matrix
    first: np.ndarray
    last: np.ndarray
    offsets: np.ndarray


def _reverse_decoder(decoder):
    """Share the immutable graph and packed basis, changing only the BP search."""
    other = copy(decoder)
    other.chk_order = decoder._reverse_order
    other.var_alphas = decoder._refine_gain
    other.config = replace(decoder.config, relay_legs=0, bp_max_iter=9, bp_damping=.1,
                           nms_alpha=.6, cycle4_damping=0., cycle4_window=0, cycle4_rebound_only=False,
                           refine_recovery=False)
    return other


def _choose(decoder, reverse, syndrome):
    """Retry expensive post-processing, comparing complete same-window solutions."""
    _, hard, stage, *_ = decoder.decode_detailed(syndrome)
    if reverse is None or stage != 2:
        return hard, False, False
    graph = decoder.dem
    cost = graph.prior_llrs[np.flatnonzero(hard)].sum()
    if cost < decoder._expected_cost - .5 * decoder._cost_scale:
        return hard, False, False
    _, candidate, *_ = reverse.decode_detailed(syndrome)
    ids = np.flatnonzero(candidate)
    if graph.prior_llrs[ids].sum() < cost - 1e-9:
        check = np.bitwise_xor.reduce(graph.h_dem[:, ids], axis=1)
        if np.array_equal(check, syndrome):
            return candidate, True, True
    return hard, True, False


class ContinuousWindowDecoder:
    """Bounded plan for arbitrarily many identical projective measurement rounds.

    A single short circuit provides templates for the initial boundary, bulk,
    and readout. One extra round on either side of a bulk window suffices
    because a fault affects at most two adjacent detector blocks. The first
    two blocks can both have special columns, so bulk templates start at 2.
    A shot ending near preparation uses its own short boundary template.
    Each template is constructed on first use and shared between streams.

    At min_width blocks the residual detector count selects max_width if it
    reaches threshold. The default is ceil(mean + 0.5 * standard deviation)
    for an independent-row approximation to the residual weight, with each
    row's odd probability computed from the local DEM priors. Correlations
    make this a heuristic. Set min_width == max_width for a fixed width.

    Adaptive plans with a Refined configuration also retry costly post-processing
    with reverse check order. Set retry=False to isolate width adaptation. Fixed
    widths preserve the original decoder unless retry=True is explicitly set.

    Push the first and subsequent check rounds, marking the final check
    round last=True when known. Call flush(readout) once with the terminal
    detector block. An unannounced ending keeps any decisions already made
    using a bulk right boundary. The source model needs at most max_width + 3
    check rounds, independent of the total duration.
    """

    def __init__(self, code: CSSCode, schedule: SyndromeSchedule, config: DecoderConfig | None = None,
                 *, noise: NoiseModelConfig | None = None, basis: str = "Z", min_width: int = 6,
                 max_width: int = 8, commit_size: int = 2, threshold: int | None = None,
                 seed: int = 2026, retry: bool | None = None):
        for name, value in (("min_width", min_width), ("max_width", max_width),
                            ("commit_size", commit_size), ("threshold", 1 if threshold is None else threshold)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not commit_size < min_width <= max_width:
            raise ValueError("Require 0 < commit_size < min_width <= max_width")
        self.min_width, self.max_width, self.commit_size = map(int, (min_width, max_width, commit_size))
        refined = config is not None and config.refine_recovery
        if retry is None:
            retry = self.min_width < self.max_width and refined
        if not isinstance(retry, bool) or (retry and not refined):
            raise ValueError("retry must be a boolean and requires a Refined configuration when enabled")
        self.retry = retry
        self._code, self._schedule, self._noise, self._basis = code, schedule, noise, basis
        self._config, self._seed = config, seed
        self._boundary, self._bulk, _ = projective_round_sizes(code, 2, basis)
        self.num_observables = code.k
        self.max_window_detectors = self.max_width * self._bulk
        self._reference = self._model(self.max_width + 3)
        self._templates = {}
        self._lock = Lock()
        self._thresholds = tuple(self._threshold(i) if threshold is None else int(threshold)
                                 for i in range(3))
        self.threshold = self._thresholds[2]

    def _model(self, rounds):
        circuit = compile_projective_encoding_circuit(
            self._code, self._schedule, rounds=rounds, basis=self._basis, noise=self._noise,
        )
        graph = DEMHypergraph.from_stim_dem(circuit.detector_error_model(approximate_disjoint_errors=True))
        matrix = csc_matrix((np.ones(len(graph.var_chks), np.uint8), graph.var_chks, graph.var_ptr),
                            shape=graph.h_dem.shape)
        first = matrix.indices[matrix.indptr[:-1]]
        last = matrix.indices[matrix.indptr[1:] - 1]
        offsets = np.cumsum((0,) + projective_round_sizes(self._code, rounds, self._basis))
        if np.any(np.searchsorted(offsets, last, side="right") - np.searchsorted(offsets, first, side="right") > 1):
            raise ValueError("Continuous decoding requires faults spanning at most two adjacent blocks")
        return _TemplateSource(graph.num_observables, graph.obs_matrix, graph.priors, matrix, first, last, offsets)

    def _threshold(self, start):
        model = self._reference
        lo, hi = model.offsets[[start, start + self.min_width]]
        ids = np.flatnonzero((lo <= model.first) & (model.first < hi))
        rows = model.matrix[:, ids][lo:hi]
        bias = np.ones(hi - lo)
        np.multiply.at(bias, rows.indices, np.repeat(1. - 2. * model.priors[ids], np.diff(rows.indptr)))
        q = .5 * (1. - bias)
        return max(1, int(np.ceil(q.sum() + .5 * np.sqrt(q @ (1. - q)))))

    def _template(self, start, width, last, terminal):
        start = min(start, 2)
        key = (start, width, last, terminal)
        with self._lock:
            if key not in self._templates:
                model = self._reference
                if last or terminal:
                    # Include exactly the observed terminal boundary, if any.
                    if start < 2:
                        model = self._model(start + width - int(terminal))
                    else:
                        readout = len(model.offsets) - 2
                        start = readout - width + int(terminal)
                stop = start + (width if terminal else self.commit_size)
                bounds = model.offsets[[start, stop, start + width]]
                prefix, decoder = _project(model, model.matrix, model.first, model.last,
                                            *bounds, {}, self._config, self._seed)
                self._templates[key] = len(prefix), decoder, _reverse_decoder(decoder) if self.retry else None
            return self._templates[key]

    def close(self):
        for _, decoder, _ in self._templates.values():
            decoder.close()

    def stream(self) -> "ContinuousStream":
        """Create a fresh online decoder state with one bounded syndrome buffer."""
        return ContinuousStream(self)

    def _validate_size(self, size):
        interior = size - 2 * self._boundary
        if interior < 0 or interior % self._bulk:
            raise ValueError("Expected complete projective detector blocks including readout")

    def decode_detailed(self, syndrome: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
        """Decode a complete record, returning its final frame and the widths used."""
        syndrome = np.asarray(syndrome)
        n = self._boundary
        self._validate_size(len(syndrome) if syndrome.ndim == 1 else 0)
        stream = self.stream()
        widths = []
        lo = 0
        for hi in range(n, len(syndrome) - n + 1, self._bulk):
            for event in stream.push(syndrome[lo:hi], last=hi == len(syndrome) - n):
                widths.append(event.width)
            lo = hi
        event = stream.flush(syndrome[-n:])
        return event.frame, (*widths, event.width)

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        """Return the cumulative frame for each input shot."""
        syndromes = np.asarray(syndromes)
        if syndromes.ndim != 2:
            raise ValueError("Expected a two-dimensional batch")
        self._validate_size(syndromes.shape[1])
        predictions = np.empty((len(syndromes), self.num_observables), dtype=np.uint8)
        for i, syndrome in enumerate(syndromes):
            predictions[i] = self.decode_detailed(syndrome)[0]
        return predictions


class ContinuousStream:
    """One shot. State size is independent of the number of preceding rounds."""

    def __init__(self, plan: ContinuousWindowDecoder):
        self._plan = plan
        self._buffer = np.empty(plan.max_window_detectors, dtype=np.uint8)
        self._frame = np.zeros(plan.num_observables, dtype=np.uint8)
        self._start = self._received = self._used = self._fault_offset = 0
        self._last = self._finished = False

    @property
    def frame(self):
        """Return a snapshot containing committed decisions only."""
        return self._frame.copy()

    def _append(self, block, size):
        if self._finished:
            raise ValueError("Cannot continue a failed or flushed stream")
        block = np.asarray(block)
        if block.shape != (size,) or not np.all((block == 0) | (block == 1)):
            raise ValueError(f"Expected a binary block of shape ({size},)")
        self._buffer[self._used:self._used + size] = block
        self._used += size
        self._received += 1

    def _rows(self, width):
        return width * self._plan._bulk - (self._plan._bulk - self._plan._boundary if self._start == 0 else 0)

    def push(self, block: np.ndarray, *, last: bool = False) -> tuple[ContinuousCommit, ...]:
        """Append one check block. A contraction may retire multiple prefixes."""
        if not isinstance(last, (bool, np.bool_)):
            raise ValueError("last must be a boolean")
        if self._last:
            raise ValueError("Last check round already received")
        plan = self._plan
        self._append(block, plan._boundary if self._received == 0 else plan._bulk)
        self._last = last
        events = []
        while self._received - self._start >= plan.min_width:
            available = self._received - self._start
            width = plan.min_width
            if width < plan.max_width:
                count = np.count_nonzero(self._buffer[:self._rows(width)])
                if count >= plan._thresholds[min(self._start, 2)]:
                    width = plan.max_width
            if available < width:
                break
            events.append(self._commit(width, last and available == width, False))
        return tuple(events)

    def flush(self, readout: np.ndarray) -> ContinuousCommit:
        """Append terminal detectors and commit the entire remaining suffix once."""
        if self._received == 0:
            raise ValueError("Expected at least one check round before readout")
        self._append(readout, self._plan._boundary)
        self._finished = True
        return self._commit(self._received - self._start, False, True)

    def _commit(self, width, last, terminal):
        prefix, decoder, reverse = self._plan._template(self._start, width, last, terminal)
        graph = decoder.dem
        hard, retried, revised = _choose(decoder, reverse, self._buffer[:graph.num_detectors])
        active = np.flatnonzero(hard[:prefix])
        for j in active:
            self._buffer[graph.var_chks[graph.var_ptr[j]:graph.var_ptr[j + 1]]] ^= 1
        stop = self._received if terminal else self._start + self._plan.commit_size
        n = self._used if terminal else self._rows(self._plan.commit_size)
        if self._buffer[:n].any():
            self._finished = True
            raise ValueError(f"Unsatisfied syndrome in detector blocks [{self._start}, {stop})")
        self._frame ^= np.bitwise_xor.reduce(graph.obs_matrix[:, active], axis=1)
        self._used -= n
        self._buffer[:self._used] = self._buffer[n:n + self._used]
        # Canonical DEM columns are sorted by detector tuple. Prefix columns
        # are contiguous even when no global matrix has been constructed.
        event = ContinuousCommit(self._start, stop, self._received, self._fault_offset + active,
                                 self.frame, width, retried, revised)
        self._fault_offset += prefix
        self._start = stop
        return event
