"""Climbing from a graph to a local maximum, and the probability that one sweep of Gibbs takes a
graph to an equivalence class."""
import threading
from collections import namedtuple

import numpy as np

from tempered_dag.graphs import adjacency, cpdag, orientations, undirected_components
from tempered_dag.native import kernel

CACHE_LOG2 = 20    # slots of the cache of normalizers, about 24 MB per thread
MAX_SWEEPS = 100
PRUNE = 40.        # the sum over a class ignores branches e^40 times smaller than the best

# A class ready for C: its components one after another (see tdk_class_kernel), and the log of
# the sum of exp(score) over its graphs
GraphClass = namedtuple('GraphClass', 'options length start nodes masks log_score')


def log_sum_exp(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return -np.inf
    top = np.max(x)
    if not np.isfinite(top):
        return top
    return top + np.log(np.sum(np.exp(x - top)))


def class_components(parents):
    """The equivalence class of a DAG as a list of components in topological order (single nodes
    too). Each component is a list of options (nodes, masks), one per orientation: its nodes in a
    topological order and their parents. Choosing one option of each component gives a graph of
    the class, and every graph of the class comes out once (Andersson, Madigan and Perlman 1997)."""
    pattern = cpdag(adjacency(parents)).astype(bool)
    d = len(pattern)
    undirected, directed = pattern & pattern.T, pattern & ~pattern.T
    components = undirected_components(undirected)
    grouped = {v for c in components for v in c}
    components += [[v] for v in range(d) if v not in grouped]
    component_of = {v: i for i, c in enumerate(components) for v in c}
    before = [set() for _ in components]
    for u, v in zip(*np.nonzero(directed)):
        if component_of[int(u)] != component_of[int(v)]:
            before[component_of[int(v)]].add(component_of[int(u)])
    order, done = [], set()
    while len(order) < len(components):
        ready = [i for i in range(len(components)) if i not in done and before[i] <= done]
        if not ready:
            raise ValueError('There is a cycle between components: that is not a class of DAGs')
        order += ready
        done.update(ready)
    base = [sum(1 << int(u) for u in np.flatnonzero(directed[:, v])) for v in range(d)]
    out = []
    for i in order:
        nodes = components[i]
        if len(nodes) == 1:
            out.append([((nodes[0],), (base[nodes[0]],))])
            continue
        edges, rows = orientations(nodes, undirected)
        options = []
        for row in rows:
            masks, incoming = {v: base[v] for v in nodes}, {v: 0 for v in nodes}
            for (u, v), forward in zip(edges, row):
                a, b = (u, v) if forward else (v, u)
                masks[b] |= 1 << a
                incoming[b] += 1
            free, ordered = [v for v in nodes if incoming[v] == 0], []
            while free:
                x = free.pop()
                ordered.append(x)
                for y in nodes:
                    if masks[y] >> x & 1:
                        incoming[y] -= 1
                        if incoming[y] == 0:
                            free.append(y)
            options.append((tuple(ordered), tuple(masks[v] for v in ordered)))
        out.append(options)
    return out


def graph_class(sets, parents):
    """The class of a graph, ready for `Kernel.class_probabilities`."""
    components = class_components(parents)
    total = 0.
    for options in components:
        total += log_sum_exp([sum(sets.score(v, m) for v, m in zip(nodes, masks))
                              for nodes, masks in options])
    lengths = [len(options[0][0]) for options in components]
    sizes = [len(options) * n for options, n in zip(components, lengths)]
    flat = [option for options in components for option in options]
    return GraphClass(np.array([len(options) for options in components], dtype=np.int32),
                      np.array(lengths, dtype=np.int32),
                      np.cumsum([0] + sizes[:-1]).astype(np.int64),
                      np.array([v for nodes, _ in flat for v in nodes], dtype=np.int32),
                      np.array([m for _, masks in flat for m in masks], dtype=np.uint64),
                      float(total))


class Kernel:
    """The lists of `sets` in the C code. It can be used from several threads: each has its own
    copy, because the cache of normalizers is written to."""

    def __init__(self, sets):
        self.sets = sets
        self._local, self._lock, self._pointers = threading.local(), threading.Lock(), []

    def _model(self):
        if not hasattr(self._local, 'pointer'):
            lists = self.sets.lists
            pointer = kernel().tdk_model(
                self.sets.num_variables, np.array([len(m) for m, _ in lists], dtype=np.int64),
                np.concatenate([m for m, _ in lists]), np.concatenate([s for _, s in lists]),
                CACHE_LOG2)
            if not pointer:
                raise MemoryError('tdk_model')
            with self._lock:
                self._pointers.append(pointer)
            self._local.pointer = pointer
        return self._local.pointer

    def climb(self, parents):
        """The local maximum a graph leads to: every node in turn takes its best parent set that
        makes no cycle, until nothing changes. Parent masks, as a tuple."""
        graph = np.array([int(x) for x in parents], dtype=np.uint64)
        status = kernel().tdk_climb(self._model(), graph, MAX_SWEEPS)
        if status == -2:
            raise ValueError('A node has no allowed parent set')
        if status < 0:
            raise RuntimeError(f'tdk_climb: {status}')
        return tuple(int(x) for x in graph)

    def class_probabilities(self, graphs, target):
        """For each graph G, the log of the sum over the graphs H of the class `target` of the
        probability that one sweep of Gibbs, in a topological order of H, takes G to H."""
        graphs = np.ascontiguousarray(graphs, dtype=np.uint64)
        distinct, inverse = np.unique(graphs, axis=0, return_inverse=True)
        out = np.empty(len(distinct))
        if kernel().tdk_class_kernel(self._model(), len(distinct), distinct, len(target.options),
                                     target.options, target.length, target.start, target.nodes,
                                     target.masks, PRUNE, out):
            raise MemoryError('tdk_class_kernel')
        return out[np.ravel(inverse)]

    def __del__(self):
        for pointer in getattr(self, '_pointers', []):
            kernel().tdk_free(pointer)
        self._pointers = []
