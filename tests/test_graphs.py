from collections import defaultdict

import numpy as np
from reference import topological_order

from tempered_dag.graphs import adjacency, class_frequencies, cpdag, edge_probabilities
from tempered_dag.kernel import class_components


def skeleton_and_colliders(a):
    d = len(a)
    near = a | a.T
    return near.tobytes(), tuple((i, k, j) for k in range(d) for i in range(d) for j in range(i)
                                 if a[i, k] and a[j, k] and not near[i, j])


def test_classes_against_all_the_graphs(four):
    """Two DAGs are equivalent if they have the same skeleton and v-structures."""
    _, graphs, _, _ = four
    classes = defaultdict(list)
    for g in graphs:
        a = adjacency(g).astype(bool)
        classes[skeleton_and_colliders(a)].append(g)
    assert len(classes) == 185
    allowed = np.ones((4, 4), dtype=bool)
    allowed[0, 1] = False
    for members in classes.values():
        mean = np.mean([adjacency(g) for g in members], axis=0)
        inside = [g for g in members if not g[1] & 1]
        for g in members:
            np.testing.assert_allclose(class_frequencies(adjacency(g)), mean, atol=1e-12)
            assert np.array_equal(cpdag(adjacency(g)), mean > 0)
        if inside:
            np.testing.assert_allclose(class_frequencies(adjacency(inside[0]), allowed),
                                       np.mean([adjacency(g) for g in inside], axis=0), atol=1e-12)
        listed = {()}
        for options in class_components(members[0]):
            listed = {c + tuple(zip(*o)) for c in listed for o in options}
        assert {tuple(m for _, m in sorted(c)) for c in listed} == set(members)
        for c in listed:      # the nodes come in a topological order
            order, masks = [v for v, _ in c], dict(c)
            assert all(order.index(u) < order.index(v) for v in order for u in range(4)
                       if masks[v] >> u & 1)


def test_edge_probabilities_average_over_classes():
    samples = [[0, 1], [0, 1], [0, 0]]       # 0 -> 1 twice, and the empty graph
    np.testing.assert_allclose(edge_probabilities(samples), [[0, 1 / 3], [1 / 3, 0]])
    assert topological_order((2, 0)) == [1, 0]
