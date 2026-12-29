import numpy as np
import pytest
from reference import climb, edge_probabilities, sweep

from tempered_dag.gibbs import geometric_betas, tempered_gibbs
from tempered_dag.graphs import adjacency, cpdag
from tempered_dag.graphs import edge_probabilities as over_classes
from tempered_dag.kernel import Kernel, class_components, graph_class
from tempered_dag.weights import solve_flow


@pytest.mark.parametrize('replicas, start', [(1, 'empty'), (4, 'order'), (3, 'graph')])
def test_gibbs_gives_the_posterior(four, replicas, start):
    sets, graphs, weights, _ = four
    if start == 'graph':
        start = np.array([graphs[7]] * 4)
    runs = tempered_gibbs(sets, [50_000, 200_000], [[5, c] for c in range(4)],
                          geometric_betas(replicas), start)
    exact = edge_probabilities(graphs, weights)
    samples = np.concatenate([r[-1]['samples'] for r in runs])
    np.testing.assert_allclose(over_classes(samples), exact, atol=0.03)
    np.testing.assert_allclose(np.mean([r[-1]['edge_probs'] for r in runs], axis=0), exact, atol=0.015)
    assert runs[0][-1]['sample_scores'][0] == pytest.approx(sets.graph_score(samples[0]))


def test_a_chain_depends_only_on_its_seed(four):
    sets = four[0]
    a = tempered_gibbs(sets, [2000], [[1], [2]], geometric_betas(3), threads=2)
    b = tempered_gibbs(sets, [2000], [[2]], geometric_betas(3), threads=1)
    assert np.array_equal(a[1][0]['samples'], b[0][0]['samples'])


def test_wrong_starts(four):
    with pytest.raises(ValueError):
        tempered_gibbs(four[0], [1000], [[0]], start=[[2, 1, 0, 0]])     # a cycle
    with pytest.raises(ValueError):
        tempered_gibbs(four[0], [1000], [[0]], betas=[0.5])


def test_climbing(four):
    sets, graphs, _, _ = four
    kernel = Kernel(sets)
    for g in graphs[::5]:
        assert kernel.climb(g) == climb(sets.lists, g)


def test_kernel_and_equations_are_exact(four):
    """With every graph, the probability of landing in a class is the sum over its members, and
    the equations of the weights hold for any partition of the classes in zones."""
    sets, graphs, weights, scores = four
    kernel, pattern = Kernel(sets), {}
    for i, g in enumerate(graphs):
        pattern.setdefault(cpdag(adjacency(g)).tobytes(), []).append(i)
    zone = np.empty(len(graphs), dtype=int)      # whole classes: the target has to be inside
    for i, members in enumerate(pattern.values()):
        zone[members] = i % 3
    top = [max(np.flatnonzero(zone == z), key=lambda i: scores[i]) for z in range(3)]
    b, log_m = {}, {}
    for z in range(3):
        members = pattern[cpdag(adjacency(graphs[top[z]])).tobytes()]
        target = graph_class(sets, graphs[top[z]])
        assert target.log_score == pytest.approx(np.logaddexp.reduce(scores[members]))
        listed = [()]       # each graph of the class, with its nodes in the order of its sweep
        for options in class_components(graphs[top[z]]):
            listed = [h + tuple(zip(*o)) for h in listed for o in options]
        assert len(listed) == len(members)
        k = np.exp(kernel.class_probabilities(graphs, target))
        for i in range(0, len(graphs), 60):
            slow = sum(sweep(sets.lists, graphs[i], dict(h), [v for v, _ in h]) for h in listed)
            assert k[i] == pytest.approx(slow, rel=1e-9, abs=1e-15)
        b[z] = target.log_score
        for y in range(3):
            inside = zone == y
            log_m[z, y] = np.log(np.sum(k[inside] * weights[inside]) / weights[inside].sum())
    log_z = solve_flow(b, log_m)
    for z in range(3):
        assert log_z[z] == pytest.approx(np.logaddexp.reduce(scores[zone == z]), abs=1e-6)
