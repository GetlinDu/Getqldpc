"""Causal sliding windows for projective memory detector error models."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix

from .codes import CSSCode
from .decoder import CoDesignedQLDPCDecoder, DecoderConfig
from .dem_analysis import DEMHypergraph, _compute_cycle4_spectrum_numba


def projective_round_sizes(code: CSSCode, rounds: int, basis: str = "Z") -> tuple[int, ...]:
    """Return detector counts in circuit order, including the terminal data readout."""
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if basis not in ("X", "Z"):
        raise ValueError("basis must be X or Z")
    nx, nz = len(code.hx), len(code.hz)
    boundary = nx if basis == "X" else nz
    return (boundary,) + (nx + nz,) * (int(rounds) - 1) + (boundary,)


@dataclass(frozen=True)
class WindowCommit:
    """Permanent decisions for [start_block, stop_block), with a cumulative frame."""

    start_block: int
    stop_block: int
    observed_blocks: int
    fault_ids: np.ndarray  # active original DEM columns, never provisional columns
    frame: np.ndarray


@dataclass(frozen=True)
class _Window:
    start: int
    stop: int
    end: int
    prefix_ids: np.ndarray
    decoder: CoDesignedQLDPCDecoder


def _project(graph, incidence, first, last, lo, cut, hi, cache, config, seed):
    """Restrict the sparse DEM to faults first visible in this window."""
    prefix = np.flatnonzero((lo <= first) & (first < cut))
    if np.any(last[prefix] >= hi):
        raise ValueError("Increase window overlap to see the full support of committed faults")
    provisional = np.flatnonzero((cut <= first) & (first < hi))
    ids = np.concatenate((prefix, provisional))
    matrix = incidence[:, ids][lo:hi]
    prior = graph.priors[ids]
    # A right-edge fault remains a constraint on visible rows. Truncation can
    # make provisional masks identical. Combine their independent odd parity
    # probabilities, using the most likely member for provisional logical labels.
    # None of these choices is committed. The next window uses the original DEM.
    clipped = last[provisional] >= hi
    if np.any(clipped):
        affected = first[provisional[clipped]].min()
        seen, keep = {}, np.ones(len(ids), dtype=bool)
        for i in np.flatnonzero(first[ids] >= affected):
            key = matrix.indices[matrix.indptr[i]:matrix.indptr[i + 1]].tobytes()
            j = seen.setdefault(key, i)
            if i != j:
                keep[i] = False
                prior[j] += prior[i] * (1. - 2. * prior[j])
                if graph.priors[ids[i]] > graph.priors[ids[j]]:
                    ids[j] = ids[i]
        matrix, prior, ids = matrix[:, keep], prior[keep], ids[keep]

    obs = np.ascontiguousarray(graph.obs_matrix[:, ids])
    # Repeated bulk windows with identical local incidence, probabilities and
    # logical labels share one read-only decoder, including its packed matrix.
    key = (hi - lo, matrix.indptr.tobytes(), matrix.indices.tobytes(), prior.tobytes(), obs.tobytes())
    if key not in cache:
        ptr = matrix.indptr.astype(np.int64)
        checks = matrix.indices.astype(np.int64)
        edges = np.arange(matrix.nnz, dtype=np.int64)
        h = matrix.toarray()
        matrix.data = edges
        csr = matrix.tocsr()
        cycles, total, score = _compute_cycle4_spectrum_numba(hi - lo, len(ids), ptr, checks, prior)
        local = DEMHypergraph(
            num_detectors=int(hi - lo), num_observables=graph.num_observables, num_faults=len(ids),
            h_dem=h, obs_matrix=obs, priors=prior, prior_llrs=np.log((1. - prior) / prior),
            chk_ptr=csr.indptr.astype(np.int64), chk_edges=csr.indices.astype(np.int64),
            chk_msg_idx=csr.data, var_ptr=ptr, var_chks=checks, var_msg_idx=edges,
            edge_cycle4_counts=cycles, total_4cycles=total, weighted_4cycle_score=score,
            undetected_logical_prob=0., identical_syndrome_ambiguity_prob=0.,
        )
        cache[key] = CoDesignedQLDPCDecoder(local, config, seed)
    return prefix, cache[key]


class SlidingWindowDecoder:
    """Reusable window plan. Each stream holds at most one window of syndrome.

    A window includes `window_size` detector blocks. Commit faults whose first
    detector is in the oldest `commit_size` blocks, then carry their syndrome
    into the overlap. The final window commits all remaining blocks on flush.
    A configuration covering the whole record performs one ordinary solve.
    Inadequate overlap or an unsatisfied prefix raises ValueError. Even a
    globally valid syndrome can have an infeasible suffix if an earlier
    commitment conflicts with later measurements. The decoder never revises
    committed faults or retries a failed stream on the full record.
    """

    def __init__(self, graph: DEMHypergraph, round_sizes, config: DecoderConfig | None = None,
                 *, window_size: int = 4, commit_size: int = 2, seed: int = 2026):
        sizes = tuple(round_sizes)
        if not sizes or any(not isinstance(s, (int, np.integer)) or s <= 0 for s in sizes):
            raise ValueError("round_sizes must contain positive detector counts")
        sizes = tuple(map(int, sizes))
        if sum(sizes) != graph.num_detectors:
            raise ValueError("round_sizes do not cover the DEM detectors")
        if (not all(isinstance(v, (int, np.integer)) for v in (window_size, commit_size))
                or not 0 < commit_size < window_size):
            raise ValueError("Require 0 < commit_size < window_size")
        window_size, commit_size = int(window_size), int(commit_size)
        self.round_sizes = sizes
        self.num_detectors = graph.num_detectors
        self.num_observables = graph.num_observables
        self.num_faults = graph.num_faults
        self._offsets = np.cumsum((0,) + sizes)
        self._windows = []
        if len(sizes) <= window_size:
            decoder = CoDesignedQLDPCDecoder(graph, config, seed)
            self._windows.append(_Window(0, len(sizes), len(sizes), np.arange(graph.num_faults), decoder))
        else:
            incidence = csc_matrix((np.ones(len(graph.var_chks), np.uint8), graph.var_chks,
                                    graph.var_ptr), shape=(graph.num_detectors, graph.num_faults), copy=True)
            # Stim DEMs are canonical. Hand-built incidence lists need not be
            # sorted, and sorting must not change the caller's message indices.
            incidence.sort_indices()
            if not incidence.has_canonical_format or np.any(np.diff(incidence.indptr) == 0):
                raise ValueError("Each DEM fault must have nonempty, distinct detector indices")
            first = incidence.indices[incidence.indptr[:-1]]
            last = incidence.indices[incidence.indptr[1:] - 1]
            start, cache = 0, {}
            while start < len(sizes):
                end = min(start + window_size, len(sizes))
                stop = end if end == len(sizes) else start + commit_size
                prefix, decoder = _project(graph, incidence, first, last, *self._offsets[[start, stop, end]],
                                           cache, config, seed)
                self._windows.append(_Window(start, stop, end, prefix, decoder))
                start = stop
        self.num_windows = len(self._windows)
        self.max_window_detectors = max(w.decoder.dem.num_detectors for w in self._windows)

    def stream(self) -> "WindowStream":
        """Start a new shot, independent of all other streams on this plan."""
        return WindowStream(self)

    def close(self) -> None:
        for w in self._windows:
            w.decoder.close()

    def _decode(self, syndrome, hard=None):
        stream = self.stream()
        for start, stop in zip(self._offsets, self._offsets[1:]):
            event = stream.push(syndrome[start:stop])
            if hard is not None and event is not None:
                hard[event.fault_ids] = 1
        event = stream.flush()
        if hard is not None:
            hard[event.fault_ids] = 1
        return event.frame

    def decode_detailed(self, syndrome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the final observable frame and the committed global fault vector."""
        syndrome = np.asarray(syndrome)
        if syndrome.shape != (self.num_detectors,):
            raise ValueError(f"Expected syndrome with shape ({self.num_detectors},)")
        hard = np.zeros(self.num_faults, dtype=np.uint8)
        return self._decode(syndrome, hard), hard

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        """Return predictions in shot order, without storing batch fault vectors."""
        syndromes = np.asarray(syndromes)
        if syndromes.ndim != 2 or syndromes.shape[1] != self.num_detectors:
            raise ValueError(f"Expected syndromes with shape (shots, {self.num_detectors})")
        result = np.empty((len(syndromes), self.num_observables), dtype=np.uint8)
        for i, syndrome in enumerate(syndromes):
            result[i] = self._decode(syndrome)
        return result


class WindowStream:
    """One causal shot. Push each detector block in order, then flush once."""

    def __init__(self, plan: SlidingWindowDecoder):
        self._plan = plan
        self._buffer = np.empty(plan.max_window_detectors, dtype=np.uint8)
        self._frame = np.zeros(plan.num_observables, dtype=np.uint8)
        self._received = self._index = 0
        self._failed = False

    @property
    def frame(self) -> np.ndarray:
        """Snapshot of the observable frame from all committed prefixes."""
        return self._frame.copy()

    def push(self, block: np.ndarray) -> WindowCommit | None:
        """Consume exactly one block, returning a commit when lookahead is full."""
        if self._failed:
            raise ValueError("Cannot continue a failed stream")
        if self._received == len(self._plan.round_sizes):
            raise ValueError("All detector blocks have already been received")
        w = self._plan._windows[self._index]
        size = self._plan.round_sizes[self._received]
        block = np.asarray(block)
        if block.shape != (size,) or not np.all((block == 0) | (block == 1)):
            raise ValueError(f"Expected a binary block of shape ({size},)")
        offsets = self._plan._offsets
        pos = offsets[self._received] - offsets[w.start]
        self._buffer[pos:pos + size] = block
        self._received += 1
        if self._received == w.end and w.stop < w.end:
            return self._commit(w)
        return None

    def flush(self) -> WindowCommit:
        """Decode the shorter tail including the terminal measurement boundary."""
        if self._failed:
            raise ValueError("Cannot continue a failed stream")
        if self._received != len(self._plan.round_sizes):
            raise ValueError("Cannot flush before receiving all detector blocks")
        if self._index == self._plan.num_windows:
            raise ValueError("Stream already flushed")
        return self._commit(self._plan._windows[self._index])

    def _commit(self, w):
        graph = w.decoder.dem
        residual = self._buffer[:graph.num_detectors]
        _, hard, *_ = w.decoder.decode_detailed(residual)
        active = np.flatnonzero(hard[:len(w.prefix_ids)])
        # Each prefix column has complete detector support inside the window.
        # No later column touches these rows, so checking each retired prefix
        # proves global syndrome consistency without a second full-record solve.
        for j in active:
            residual[graph.var_chks[graph.var_ptr[j]:graph.var_ptr[j + 1]]] ^= 1
        n = self._plan._offsets[w.stop] - self._plan._offsets[w.start]
        if residual[:n].any():
            self._failed = True
            raise ValueError(f"Unsatisfied syndrome in detector blocks [{w.start}, {w.stop})")
        self._frame ^= np.bitwise_xor.reduce(graph.obs_matrix[:, active], axis=1)
        self._buffer[:len(residual) - n] = residual[n:]
        self._index += 1
        return WindowCommit(w.start, w.stop, self._received, w.prefix_ids[active], self.frame)
