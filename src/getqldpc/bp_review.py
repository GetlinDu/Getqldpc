"""Review a BP correction against nearby, syndrome-equivalent logical classes."""

from collections import defaultdict
from itertools import chain, combinations
from math import comb, exp, isclose

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def needs_review(hard, groups):
    """A component needs at least three active columns. Store only sparse hits."""
    seen = []
    for j in range(hard.size):
        if hard[j] and groups[j] >= 0:
            group = groups[j]
            seen.append(group)
            if seen.count(group) == 3:
                return True
    return False


class BPReview:
    """Compare local alternatives by summed independent prior odds per logical class."""

    def __init__(self, graph):
        self.groups = np.full(graph.num_faults, -1, dtype=np.int64)
        self.llr = graph.prior_llrs
        self.columns = {}
        self.logical = {}
        self.adj = defaultdict(list)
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
        """In place, choose the likeliest member of the winning logical class.

        Return (different logical class seen, logical correction applied).
        """
        active = defaultdict(list)
        for j in np.flatnonzero(hard).tolist():
            if self.groups[j] >= 0:
                active[self.groups[j]].append(j)
        # Skip an oversized search entirely to avoid order-dependent partial scores.
        # A fourth column adds at most eight branches at the next pivot.
        if sum(comb(len(c), 3) + 8 * comb(len(c), 4) for c in active.values()) > 256:
            return False, False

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
            return False, False
        winner = max(mass, key=mass.get)
        if winner == 0 or any(
            isclose(mass[winner], value, rel_tol=1e-8) for k, value in mass.items() if k != winner
        ):
            return True, False
        for j in best[winner][1]:
            hard[j] ^= 1
        return True, True
