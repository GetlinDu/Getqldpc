"""Truncated logical posterior for fast, syndrome-consistent BP exits."""

from collections import defaultdict
from itertools import combinations
from math import comb, exp, fsum, log

import numpy as np

from .bp_review import BPReview


# Fitted by benchmarks/calibrate_risk.py using only the archived v0.7 shots.
FAST_INVERSE_TEMPERATURE = .732309


def calibrated_error(p):
    """Temperature-scale the BP error event, preserving exact ties and endpoints."""
    if p <= 0. or p >= 1.:
        return p
    bounded = min(1. - 1e-6, max(1e-6, p))
    return 1. / (1. + exp(-FAST_INVERSE_TEMPERATURE * log(bounded / (1. - bounded))))


class PosteriorReview(BPReview):
    """Sum the independent DEM prior over distinct local fault patterns.

    Keys are logical XOR differences from the BP decision. All detector and
    observable masks are Python integers, including for graphs wider than 64 bits.
    """

    def __init__(self, graph):
        super().__init__(graph, pair_context=True)
        self.local = {}
        if self.context is None:
            return
        det, _, _, _, _ = self.context
        components = defaultdict(list)
        for j in self.columns:
            if self.groups[j] >= 0:
                components[self.groups[j]].append(j)
        for group, cols in components.items():
            # Bound the pair index on large components. The original degree-three
            # enumeration remains available even without the extra index.
            if len(cols) > 96:
                continue
            mask = 0
            pairs = defaultdict(list)
            for j in cols:
                mask |= det[j]
            for a, b in combinations(cols, 2):
                pairs[det[a] ^ det[b]].append((a, b))
            outside = defaultdict(list)
            for j, bits in enumerate(det):
                if bits & mask and bits & ~mask:
                    outside[bits & ~mask].append(j)
            # Only equal-parity differences can match the XOR of four triples.
            partners = {}
            for j, bits in enumerate(det):
                choices = [(z, bits ^ det[z]) for z in outside.get(bits & ~mask, ())
                           if j != z and (bits ^ det[z]).bit_count() % 2 == 0]
                if choices:
                    partners[j] = choices
            self.local[group] = pairs, partners

    def _seeds(self, active, hard, groups):
        det, _, _, _, _ = self.context
        for group, cols in groups.items():
            if len(cols) < 2:
                continue
            # Two local columns and one general fault can match another pair
            # plus a different fault with exactly the same outside checks.
            if group in self.local:
                pairs, partners = self.local[group]
                for c in active:
                    for z, delta in partners.get(c, ()):
                        if z in active:
                            continue
                        for a, b in combinations(cols, 2):
                            target = det[a] ^ det[b] ^ delta
                            for x, y in pairs.get(target, ()):
                                if x not in active and y not in active:
                                    yield frozenset((a, b, c, x, y, z))
            for count in (3, 4):
                for original in combinations(cols, count):
                    target = frozenset()
                    for j in original:
                        target ^= self.columns[j]
                    for size in range(count % 2, count + 1, 2):
                        for alt in self._alternatives(target, size, hard):
                            yield frozenset(original + alt)

    def _neighbors(self, active, focus):
        """Replace one pair touching a disputed column by one or two faults."""
        det, _, lookup, ptr, edges = self.context
        for j in focus:
            for k in active:
                if j == k or (k in focus and k < j):
                    continue
                mask = det[j] ^ det[k]
                single = lookup.get(mask)
                if single is not None and single not in active:
                    yield (j, k, single)
                pivot = (mask & -mask).bit_length() - 1
                for a in edges[ptr[pivot]:ptr[pivot + 1]]:
                    b = lookup.get(mask ^ det[a])
                    if b is not None and a not in active and b not in active:
                        yield (j, k, int(a), b)

    def estimate(self, hard):
        """Return (class probabilities, representatives) or empty maps on abstention."""
        if self.context is None:
            return {}, {}
        active = set(np.flatnonzero(hard).tolist())
        if len(active) > 32:
            return {}, {}
        groups = defaultdict(list)
        for j in sorted(active):
            if self.groups[j] >= 0:
                groups[self.groups[j]].append(j)
        if sum(comb(len(c), 3) + 8 * comb(len(c), 4) for c in groups.values()) > 256:
            return {}, {}
        seeds = set(self._seeds(active, hard, groups))
        if not seeds:
            return {}, {}
        obs = self.context[1]

        def logical(flips):
            value = 0
            for j in flips:
                value ^= obs[j]
            return value

        if not any(logical(f) for f in seeds):
            return {}, {}
        focus = frozenset().union(*seeds)
        seeds.add(frozenset())
        # A physical solution can be reached from several starting points.
        # Deduplicate flip sets before summing class masses.
        candidates = seeds.copy()
        for f in seeds:
            state = active ^ f
            for move in self._neighbors(state, state & focus):
                candidates.add(f.symmetric_difference(move))
        costs = {}
        best = {}
        for f in sorted(candidates, key=lambda s: (len(s), sorted(s))):
            label = logical(f)
            log_weight = fsum(self.llr[j] if j in active else -self.llr[j] for j in f)
            costs[f] = (label, log_weight)
            if label not in best or log_weight > costs[best[label]][1]:
                best[label] = f
        peak = max(w for _, w in costs.values())
        masses = defaultdict(float)
        for label, w in costs.values():
            masses[label] += exp(w - peak)
        total = fsum(masses.values())
        return {k: v / total for k, v in masses.items()}, best

    def review_posterior(self, hard, threshold, calibrate=False):
        """Apply the best alternative only if it has a strict absolute majority."""
        probs, best = self.estimate(hard)
        if not probs:
            return False, False, 0., 0.
        alt = max((k for k in probs if k), key=probs.get)
        risk, probability = 1. - probs[0], probs[alt]
        if calibrate and risk > 0.:
            # Keep the conditional distribution among non-BP classes fixed.
            adjusted = calibrated_error(risk)
            probability = adjusted * min(1., probability / risk)
            risk = adjusted
        change = probability > threshold
        if change:
            for j in best[alt]:
                hard[j] ^= 1
        return True, change, probability, risk
