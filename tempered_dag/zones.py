"""Zones: groups of local maxima that look alike. The zone of a graph is that of the local
maximum it climbs to."""
import numpy as np

from tempered_dag.graphs import adjacency, cpdag

MAX_DIFFERENCES = 6    # two maxima are together if their classes differ in fewer entries than this
TIE = 1e-6             # ... or if their scores tie


def _pack(rows):
    """Rows of zeros and ones in 64-bit words: the entries that differ are the ones of the XOR."""
    b = np.packbits(np.asarray(rows).astype(bool), axis=1)
    b = np.pad(b, ((0, 0), (0, (-b.shape[1]) % 8)))
    return np.ascontiguousarray(b).view(np.uint64)


def _near(rows, scores, row, score):
    return ((np.bitwise_count(rows ^ row).sum(axis=1, dtype=np.int64) < MAX_DIFFERENCES)
            | (np.abs(scores - score) < TIE))


def label(patterns, scores, known_patterns, known_scores, known_zones):
    """Zone of each maximum (`patterns`: its CPDAG, flattened). They are joined by single linkage;
    a group that touches a known zone is that zone (if it touches several, the one with the lowest
    number), and the others are new: 'n0', 'n1', ..., by their best maximum."""
    n = len(patterns)
    if not n:
        return []
    patterns, scores = _pack(patterns), np.asarray(scores, dtype=float)
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in range(n - 1):
        for j in np.flatnonzero(_near(patterns[i + 1:], scores[i + 1:], patterns[i], scores[i])):
            a, b = find(i), find(int(j) + i + 1)
            if a != b:
                root[a] = b
    groups = [find(i) for i in range(n)]
    touched = {r: set() for r in groups}
    if len(known_patterns):
        known, known_scores = _pack(known_patterns), np.asarray(known_scores, dtype=float)
        for i, r in enumerate(groups):
            near = np.flatnonzero(_near(known, known_scores, patterns[i], scores[i]))
            touched[r].update(int(known_zones[k]) for k in near)
    best = {}
    for r, s in zip(groups, scores):
        best[r] = max(best.get(r, -np.inf), s)
    new = sorted((r for r, zones in touched.items() if not zones), key=lambda r: -best[r])
    name = {r: f'n{k}' for k, r in enumerate(new)}
    return [str(min(touched[r])) if touched[r] else name[r] for r in groups]


class Maxima:
    """The local maxima found so far, one per equivalence class, and the zone of each."""

    def __init__(self, sets, kernel):
        self.sets, self.kernel = sets, kernel
        self.graphs, self.scores, self.patterns, self.zones = [], [], [], []
        self._of_graph, self._of_class = {}, {}

    def of(self, parents):
        """Number of the maximum that a graph climbs to."""
        graph = tuple(int(x) for x in parents)
        if graph not in self._of_graph:
            top = self.kernel.climb(graph)
            pattern = cpdag(adjacency(top)).ravel()
            key = pattern.tobytes()
            if key not in self._of_class:
                self._of_class[key] = len(self.graphs)
                self.graphs.append(top)
                self.scores.append(self.sets.graph_score(top))
                self.patterns.append(pattern)
            self._of_graph[graph] = self._of_class[key]
        return self._of_graph[graph]

    def label_new(self):
        """Gives a zone to the maxima that have none. The first time the zones are '0', '1', ...,
        from the best maximum; later, those that touch none of these are 'n0', 'n1', ..."""
        known = len(self.zones)
        new = label(self.patterns[known:], self.scores[known:], self.patterns[:known],
                    self.scores[:known], self.zones)
        self.zones += new if known else [z[1:] for z in new]


def best_of_each(zones, scores):
    """{zone: score of its best maximum}."""
    best = {}
    for zone, score in zip(zones, scores):
        best[zone] = max(best.get(zone, -np.inf), score)
    return best


def competing_zones(best, margin):
    """The zones whose best maximum is within `margin` nats of the best one, best first."""
    top = max(best.values()) - margin
    return sorted((z for z, s in best.items() if s >= top), key=lambda z: -best[z])
