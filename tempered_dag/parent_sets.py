"""The parent sets of every node with their score: what the samplers walk on.

Graphs are arrays of parent masks: bit u of parents[v] is the edge u -> v."""
import os
import time
from functools import cached_property

import numpy as np

from tempered_dag.native import sampler

MAX_VARIABLES = 63
PRUNE = 40.   # a set is dropped if, for each parent, some subset that keeps it is e^40 times better


def encode(data, states=None):
    """(codes, levels) of a discrete DataFrame: codes[row, v] in 0 .. levels[v] - 1. `states`:
    {column: list of its states}. Give it whenever you can: BDeu depends on how many states a
    variable has, and without it only the observed ones count."""
    codes, levels = np.empty(data.shape, dtype=np.int32), np.empty(data.shape[1], dtype=np.int32)
    for v, column in enumerate(data.columns):
        values = data[column].astype(str)
        known = sorted(set(values)) if states is None else [str(s) for s in states[column]]
        index = {s: k for k, s in enumerate(known)}
        column_codes = values.map(index)
        if column_codes.isna().any():
            raise ValueError(f'{column}: values that are not among its states')
        codes[:, v], levels[v] = column_codes.to_numpy(np.int32), len(known)
    return codes, levels


class ParentSets:
    """For each node, its parent sets and their scores, from highest to lowest. Build it with
    `from_data` (BDeu score, uniform prior over graphs) or `from_lists` (any decomposable score).

    `allowed`: None, or a boolean matrix with allowed[u, v] = the edge u -> v is allowed.
    `cpu_time_s`: what it cost to compute the lists, over all threads."""

    def __init__(self, handle, num_variables, max_parents, allowed, kept, full, cpu_time_s, names):
        if not handle:
            raise MemoryError('No memory for the parent sets')
        self.handle, self.num_variables, self.max_parents = handle, num_variables, max_parents
        self.allowed, self.kept, self.full = allowed, kept, full
        self.cpu_time_s, self.names = cpu_time_s, names

    @classmethod
    def from_data(cls, data, states=None, max_parents=5, allowed=None, equivalent_sample_size=1.,
                  prune=PRUNE, threads=None):
        """All the parent sets of at most `max_parents` parents, with their BDeu score. The
        pruning does not change the posterior beyond rounding."""
        codes, levels = encode(data, states)
        n, d = codes.shape
        if not 2 <= d <= MAX_VARIABLES or n < 1:
            raise ValueError(f'Between 2 and {MAX_VARIABLES} variables, and at least one case')
        if allowed is not None:
            allowed = np.array(allowed, dtype=bool)
            if allowed.shape != (d, d):
                raise ValueError(f'allowed must be ({d}, {d})')
        edges = ~np.eye(d, dtype=bool) if allowed is None else allowed & ~np.eye(d, dtype=bool)
        masks = np.array([sum(1 << int(u) for u in np.flatnonzero(edges[:, v])) for v in range(d)],
                         dtype=np.uint64)
        kept, full = np.zeros(d, dtype=np.int64), np.zeros(d, dtype=np.int64)
        start = time.process_time()
        handle = sampler().tds_lists_from_data(
            np.ascontiguousarray(codes.T), n, d, levels, float(equivalent_sample_size),
            int(max_parents), float(prune), int(threads or os.cpu_count()), masks, kept, full)
        return cls(handle, d, int(max_parents), allowed, kept, full, time.process_time() - start,
                   list(data.columns))

    @classmethod
    def from_lists(cls, lists, max_parents=5, names=None):
        """Lists given by hand: for each node, (masks, scores). They must include the empty set;
        any parent set that is not there is forbidden."""
        d = len(lists)
        masks = [np.asarray(m, dtype=np.uint64) for m, _ in lists]
        scores = [np.asarray(s, dtype=np.float64) for _, s in lists]
        for v, (m, s) in enumerate(zip(masks, scores)):
            sets = [int(x) for x in m]
            if m.shape != s.shape or not np.isfinite(s).all() or len(set(sets)) != len(sets):
                raise ValueError(f'Node {v}: repeated sets, scores that are not finite, or lengths '
                                 'that do not match')
            if 0 not in sets:
                raise ValueError(f'Node {v}: the empty set is missing')
            if any(x >> d or x >> v & 1 or bin(x).count('1') > max_parents for x in sets):
                raise ValueError(f'Node {v}: a set with {v}, with unknown nodes, or with more than '
                                 f'{max_parents} parents')
        kept, full = np.zeros(d, dtype=np.int64), np.zeros(d, dtype=np.int64)
        offsets = np.cumsum([0] + [len(m) for m in masks]).astype(np.int64)
        start = time.process_time()
        handle = sampler().tds_lists_given(d, int(max_parents), offsets, np.concatenate(masks),
                                           np.concatenate(scores), kept, full)
        return cls(handle, d, int(max_parents), None, kept, full, time.process_time() - start,
                   list(range(d)) if names is None else list(names))

    @cached_property
    def lists(self):
        """[(masks, scores)] of each node, from highest to lowest score."""
        out = []
        for v, count in enumerate(self.kept):
            masks, scores = np.zeros(count, dtype=np.uint64), np.zeros(count)
            sampler().tds_get_list(self.handle, v, masks, scores)
            out.append((masks, scores))
        return out

    @cached_property
    def _score_of(self):
        return [dict(zip(masks.tolist(), scores.tolist())) for masks, scores in self.lists]

    def score(self, v, mask):
        """Score of the parents `mask` of v; -inf if they are not in the list."""
        return self._score_of[v].get(int(mask), -np.inf)

    def graph_score(self, parents):
        """Log of the unnormalized posterior of a graph."""
        total = 0.
        for v, mask in enumerate(parents):
            total += self.score(v, mask)
        return total

    def membership(self):
        """[u, v]: P(u is a parent of v) over the sets of the list of v, ignoring the rest of the
        graph."""
        out = np.zeros((self.num_variables, self.num_variables))
        if sampler().tds_membership(self.handle, out):
            raise MemoryError('tds_membership')
        return out

    def __del__(self):
        if getattr(self, 'handle', None):
            sampler().tds_free(self.handle)
            self.handle = None
