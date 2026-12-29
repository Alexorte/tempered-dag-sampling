"""Slow and simple versions of what the package computes in C, to check it."""
import itertools

import numpy as np
from scipy.special import gammaln


def bdeu(codes, levels, v, parents, ess=1.):
    q = int(np.prod([levels[u] for u in parents]))
    counts = np.zeros((q, levels[v]))
    for row in codes:
        j = 0
        for u in parents:
            j = j * levels[u] + row[u]
        counts[j, row[v]] += 1
    a, b = ess / q, ess / (q * levels[v])
    return float((gammaln(a) - gammaln(a + counts.sum(1))).sum()
                 + (gammaln(b + counts) - gammaln(b)).sum())


def descendants(graph, v):
    """Mask of v and of the nodes that v reaches."""
    out, stack = 1 << v, [v]
    while stack:
        x = stack.pop()
        for y, parents in enumerate(graph):
            if parents >> x & 1 and not out >> y & 1:
                out |= 1 << y
                stack.append(y)
    return out


def is_dag(graph):
    left = set(range(len(graph)))
    while left:
        free = {v for v in left if not any(graph[v] >> u & 1 for u in left)}
        if not free:
            return False
        left -= free
    return True


def all_dags(lists):
    """(graphs, scores) of every DAG that can be built with some lists of parent sets."""
    graphs, scores = [], []
    for choice in itertools.product(*[list(zip(map(int, m), map(float, s))) for m, s in lists]):
        graph = tuple(m for m, _ in choice)
        if is_dag(graph):
            graphs.append(graph)
            scores.append(sum(s for _, s in choice))
    return graphs, np.array(scores)


def edge_probabilities(graphs, weights):
    d = len(graphs[0])
    out = np.zeros((d, d))
    for graph, w in zip(graphs, weights):
        for v, parents in enumerate(graph):
            for u in range(d):
                out[u, v] += w * (parents >> u & 1)
    return out / np.sum(weights)


def conditional(lists, graph, v):
    """{mask: probability} of the parents of v given the rest of the graph."""
    forbidden = descendants(graph, v)
    allowed = [(int(m), s) for m, s in zip(*lists[v]) if not int(m) & forbidden]
    p = np.exp(np.array([s for _, s in allowed]) - max(s for _, s in allowed))
    return dict(zip([m for m, _ in allowed], p / p.sum()))


def sweep(lists, graph, target, order):
    """Probability that updating the nodes in that order takes a graph to another."""
    graph, p = list(graph), 1.
    for v in order:
        p *= conditional(lists, graph, v).get(target[v], 0.)
        if not p:
            return 0.
        graph[v] = target[v]
    return p


def topological_order(graph):
    order = []
    while len(order) < len(graph):
        order.append(next(v for v in range(len(graph)) if v not in order
                          and all(u in order for u in range(len(graph)) if graph[v] >> u & 1)))
    return order


def climb(lists, graph):
    graph = list(graph)
    score = [dict(zip(map(int, m), s)) for m, s in lists]
    changed = True
    while changed:
        changed = False
        for v in range(len(graph)):
            forbidden = descendants(graph, v)
            best = max((s, m) for m, s in score[v].items() if not m & forbidden)
            if best[0] > score[v][graph[v]]:
                graph[v], changed = best[1], True
    return tuple(graph)
