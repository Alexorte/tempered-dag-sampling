"""Graphs, their equivalence classes, and edge probabilities averaged over each class.

With a score that gives the same value to every graph of a class, sharing each sampled graph
among the graphs of its class does not change what is estimated and removes noise."""
from functools import lru_cache

import numpy as np

MAX_ORIENTATIONS = 1_000_000


def adjacency(parents):
    """(..., d) parent masks -> (..., d, d) matrices, [..., u, v] = 1 if u -> v."""
    parents = np.asarray(parents, dtype=np.int64)
    bits = parents[..., None, :] >> np.arange(parents.shape[-1])[:, None]
    return (bits & 1).astype(np.uint8)


def cpdag(graph):
    """The class of a DAG: C[u, v] = 1 and C[v, u] = 0 if every graph of the class has u -> v;
    both 1 if the edge can go either way. V-structures and Meek's rules R1-R3."""
    a = np.asarray(graph, dtype=bool)
    d = len(a)
    adjacent = a | a.T
    directed = np.zeros_like(a)
    for k in range(d):
        parents = np.flatnonzero(a[:, k])
        for x, i in enumerate(parents):
            for j in parents[x + 1:]:
                if not adjacent[i, j]:
                    directed[i, k] = directed[j, k] = True
    undirected = adjacent & ~directed & ~directed.T
    changed = True
    while changed:
        changed = False
        for b in range(d):
            for c in range(d):
                if not undirected[b, c]:
                    continue
                # R1: a -> b, b - c, a and c not adjacent => b -> c
                r1 = np.any(directed[:, b] & ~adjacent[:, c] & (np.arange(d) != c))
                # R2: b -> a -> c and b - c => b -> c
                r2 = np.any(directed[b, :] & directed[:, c])
                # R3: b - x, b - y, x -> c, y -> c, x and y not adjacent => b -> c
                xs = np.flatnonzero(undirected[b, :] & directed[:, c])
                r3 = any(not adjacent[x, y] for i, x in enumerate(xs) for y in xs[i + 1:])
                if r1 or r2 or r3:
                    directed[b, c] = True
                    undirected[b, c] = undirected[c, b] = False
                    changed = True
    return (directed | undirected).astype(np.uint8)


def undirected_components(undirected):
    """Connected components, of two nodes or more, of the undirected edges."""
    seen, components = np.zeros(len(undirected), dtype=bool), []
    for start in range(len(undirected)):
        if seen[start] or not undirected[start].any():
            continue
        stack, component = [start], []
        seen[start] = True
        while stack:
            x = stack.pop()
            component.append(x)
            for y in np.flatnonzero(undirected[x]):
                if not seen[y]:
                    seen[y] = True
                    stack.append(int(y))
        components.append(sorted(component))
    return components


def orientations(nodes, undirected):
    """The orientations of a component without cycles or new v-structures: its edges
    [(u, v), ...], u < v, and a boolean array (orientations, edges), True where u -> v."""
    order, queue = {nodes[0]: 0}, [nodes[0]]   # breadth-first, so that dead ends show up early
    for x in queue:
        for y in np.flatnonzero(undirected[x]):
            if int(y) not in order:
                order[int(y)] = len(order)
                queue.append(int(y))
    edges = sorted(((u, v) for u in nodes for v in nodes if u < v and undirected[u, v]),
                   key=lambda e: (max(order[e[0]], order[e[1]]), min(order[e[0]], order[e[1]])))
    parents, children = {v: [] for v in nodes}, {v: [] for v in nodes}
    chosen, found = [], []

    def reaches(a, b):
        stack, seen = [a], {a}
        while stack:
            x = stack.pop()
            if x == b:
                return True
            for y in children[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return False

    def extend(k):
        if k == len(edges):
            found.append(list(chosen))
            if len(found) > MAX_ORIENTATIONS:
                raise RuntimeError(f'A class with more than {MAX_ORIENTATIONS} graphs in a component')
            return
        u, v = edges[k]
        for x, y in ((u, v), (v, u)):
            if any(not undirected[w, x] for w in parents[y]) or reaches(y, x):
                continue
            parents[y].append(x)
            children[x].append(y)
            chosen.append(x == u)
            extend(k + 1)
            chosen.pop()
            children[x].pop()
            parents[y].pop()

    extend(0)
    return edges, np.array(found, dtype=bool).reshape(len(found), len(edges))


@lru_cache(maxsize=200_000)
def _class_frequencies(pattern, allowed, d):
    pattern = np.frombuffer(pattern, dtype=np.uint8).reshape(d, d).astype(bool)
    undirected, directed = pattern & pattern.T, pattern & ~pattern.T
    if allowed is not None:
        allowed = np.frombuffer(allowed, dtype=bool).reshape(d, d)
        if np.any(directed & ~allowed):
            raise ValueError('Every graph of the class has a forbidden edge')
    frequencies = directed.astype(np.float64)
    for nodes in undirected_components(undirected):
        edges, rows = orientations(nodes, undirected)
        u, v = np.array(edges).T
        if allowed is not None:
            rows = rows[np.all(np.where(rows, allowed[u, v], allowed[v, u]), axis=1)]
            if not len(rows):
                raise ValueError('Every graph of the class has a forbidden edge')
        frequencies[u, v] = rows.mean(axis=0)
        frequencies[v, u] = 1. - frequencies[u, v]
    return frequencies


def class_frequencies(graph, allowed=None):
    """[u, v]: fraction of the graphs of the class of a DAG that have u -> v, counting only those
    whose edges are all allowed. Do not modify the result: it is cached."""
    allowed = None if allowed is None else np.asarray(allowed, dtype=bool).tobytes()
    return _class_frequencies(cpdag(graph).tobytes(), allowed, len(graph))


def _distinct(graphs):
    flat = np.packbits(graphs.reshape(len(graphs), -1), axis=1)
    _, first, inverse, counts = np.unique(flat, axis=0, return_index=True, return_inverse=True,
                                          return_counts=True)
    return first, np.ravel(inverse), counts


def edge_probabilities(samples, allowed=None):
    """(d, d) edge probabilities of a sample of graphs (parent masks), averaged over classes."""
    graphs = adjacency(samples)
    first, _, counts = _distinct(graphs)
    total = np.zeros(graphs.shape[1:], dtype=np.float64)
    for i, count in zip(first, counts):
        total += count * class_frequencies(graphs[i], allowed)
    return total / counts.sum()


def edge_frequencies_per_graph(samples, allowed=None):
    """(graphs, d, d): the same, for each graph of the sample on its own."""
    graphs = adjacency(samples)
    first, inverse, _ = _distinct(graphs)
    return np.array([class_frequencies(graphs[i], allowed) for i in first])[inverse]
