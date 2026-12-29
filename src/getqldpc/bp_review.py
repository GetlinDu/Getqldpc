"""Review a BP correction against nearby, syndrome-equivalent logical classes."""

from collections import defaultdict
from itertools import chain, combinations
from math import comb, exp, isclose

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def needs_review(hard, groups, minimum=3):
    """Screen for a shared component before enumerating competing patterns."""
    seen = []
    for j in range(hard.size):
        if hard[j] and groups[j] >= 0:
            group = groups[j]
            seen.append(group)
            if seen.count(group) == minimum:
                return True
    return False


class BPReview:
    """Compare local alternatives by summed independent prior odds per logical class."""

    def __init__(self, graph, *, pair_context=False):
        self.groups = np.full(graph.num_faults, -1, dtype=np.int64)
        self.llr = graph.prior_llrs
        self.columns = {}
        self.logical = {}
        self.adj = defaultdict(list)
        self.context = None
        if graph.num_faults == 0:
            return

        # Select likely degree-three faults. Sparse sets preserve the exact syndrome
        # even when the full graph has more than 64 detectors.
        selected = (np.diff(graph.var_ptr) == 3) & (self.llr <= self.llr.min() + 1.4)
        for j in np.flatnonzero(selected).tolist():
            checks = frozenset(graph.var_chks[graph.var_ptr[j]:graph.var_ptr[j + 1]].tolist())
            self.columns[j] = checks
            self.logical[j] = int.from_bytes(np.packbits(graph.obs_matrix[:, j]), "little")
            for r in checks:
                self.adj[r].append(j)
        self.lookup = {checks: j for j, checks in self.columns.items()}

        # Traverse the incidence graph once. Avoid the dense column intersection graph.
        visited = set()
        group = 0
        for start in self.columns:
            if start in visited:
                continue
            component = [start]
            visited.add(start)
            rows = set()
            for j in component:
                for r in self.columns[j] - rows:
                    rows.add(r)
                    for k in self.adj[r]:
                        if k not in visited:
                            visited.add(k)
                            component.append(k)
            # Dense neighborhoods are outside the bounded search.
            if len(component) >= 4 and all(len(self.adj[r]) <= 8 for r in rows):
                self.groups[component] = group
                group += 1
        if pair_context and group:
            # The graph has one merged column per distinct detector mask.
            det = [int.from_bytes(v, "little") for v in np.packbits(graph.h_dem.T, axis=1, bitorder="little")]
            obs = [int.from_bytes(v, "little") for v in np.packbits(graph.obs_matrix.T, axis=1)]
            self.context = (det, obs, {v: j for j, v in enumerate(det)}, graph.chk_ptr, graph.chk_edges)

    def _pair_mass(self, focus, shared):
        """Relative mass of single pair substitutions preserving both syndrome and logic."""
        det, obs, lookup, ptr, edges = self.context
        active = focus | shared
        extra = 0.0
        for j in sorted(focus):
            for k in sorted(shared):
                mask = det[j] ^ det[k]
                logical = obs[j] ^ obs[k]
                cost = self.llr[j] + self.llr[k]
                single = lookup.get(mask)
                if single is not None and single not in active and obs[single] == logical:
                    extra += exp(cost - self.llr[single])
                # Exactly one of the two replacement columns covers this odd
                # check, so each unordered pair is visited only once.
                pivot = (mask & -mask).bit_length() - 1
                for a in edges[ptr[pivot]:ptr[pivot + 1]]:
                    b = lookup.get(mask ^ det[a])
                    if b is None or a in active or b in active or obs[a] ^ obs[b] != logical:
                        continue
                    extra += exp(cost - self.llr[a] - self.llr[b])
        return extra

    def _alternatives(self, target, size, hard):
        """An odd check must be covered by at least one replacement column."""
        if not target:
            if size == 0:
                yield ()
            return
        if size == 1:
            j = self.lookup.get(target)
            if j is not None and not hard[j]:
                yield (j,)
            return
        if len(target) > 3 * size:
            return
        pivot = min(target)
        for j in self.adj[pivot]:
            if hard[j]:
                continue
            for rest in self._alternatives(target ^ self.columns[j], size - 1, hard):
                # Use the smallest participating column at the pivot exactly once.
                if all(k != j and (k > j or pivot not in self.columns[k]) for k in rest):
                    yield (j,) + rest

    def review(self, hard) -> tuple[bool, bool]:
        """Apply v0.5 review and return (different logical class seen, decision changed)."""
        ambiguous, changed, _ = self.review_scored(hard)
        return ambiguous, changed

    def review_scored(self, hard, min_ratio=1.0) -> tuple[bool, bool, float]:
        """Apply a proposed change only above the requested class-mass ratio.

        The third result is zero for no proposal, otherwise the winning mass
        divided by the runner-up mass, including the original class in the race.
        This local score is not a calibrated probability.
        """
        active = defaultdict(list)
        for j in np.flatnonzero(hard).tolist():
            if self.groups[j] >= 0:
                active[self.groups[j]].append(j)
        # Skip an oversized search entirely to avoid order-dependent partial scores.
        # A fourth column adds at most eight branches at the next pivot.
        if sum(comb(len(c), 3) + 8 * comb(len(c), 4) for c in active.values()) > 256:
            return False, False, 0.0

        mass = {0: 1.0}
        best = {}
        for cols in active.values():
            for original in chain(combinations(cols, 3), combinations(cols, 4)):
                target = frozenset()
                for j in original:
                    target ^= self.columns[j]
                cost = sum(self.llr[j] for j in original)
                # Degree-three replacements have the same parity as the original.
                options = (1, 3) if len(original) == 3 else (0, 2, 4)
                for alt in chain.from_iterable(self._alternatives(target, n, hard) for n in options):
                    flips = original + alt
                    diff = 0
                    for j in flips:
                        diff ^= self.logical[j]
                    weight = exp(cost - sum(self.llr[j] for j in alt))
                    mass[diff] = mass.get(diff, 0.0) + weight
                    if diff not in best or weight > best[diff][0]:
                        best[diff] = weight, flips
        if len(mass) == 1:
            return False, False, 0.0
        winner = max(mass, key=mass.get)
        second = max(value for k, value in mass.items() if k != winner)
        if winner == 0 or isclose(mass[winner], second, rel_tol=1e-8):
            return True, False, 0.0
        weight, flips = best[winner]
        if min_ratio > 1.0 and self.context is not None:
            # Examine only the original and the winning representative. Never
            # propose a new change, including when the v0.5 result was a tie.
            old = {j for j in flips if hard[j]}
            new = set(flips) - old
            shared = set(np.flatnonzero(hard).tolist()) - old
            if len(shared) <= 32:
                mass[0] += self._pair_mass(old, shared)
                mass[winner] += weight * self._pair_mass(new, shared)
                second = max(second, mass[0])
        ratio = mass[winner] / second
        if ratio <= min_ratio:
            return True, False, ratio
        for j in flips:
            hard[j] ^= 1
        return True, True, ratio
