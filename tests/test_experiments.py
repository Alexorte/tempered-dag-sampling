import gzip

import numpy as np
import pytest
from conftest import sample
from reference import all_dags, edge_probabilities

from experiments import datasets, tables
from experiments.constructed import Problem, Trap, problems
from experiments.datasets import Dataset, names
from experiments.exact import exact_posterior, order_blocks, split
from tempered_dag import ParentSets


@pytest.mark.parametrize('group', ['separate', 'connected'])
def test_exact_posterior_against_all_the_graphs(group, monkeypatch):
    data, states, _, _ = sample(5, 40, 6)
    graph = np.zeros((5, 5), dtype=bool)
    graph[range(4), range(1, 5)] = True
    monkeypatch.setattr('experiments.exact.split', lambda g: [[0, 1], [2, 3, 4]])
    P, allowed = exact_posterior(Dataset('five', data, states, graph), group)
    assert allowed[1, 2] == (group == 'connected') and not allowed[2, 1]
    sets = ParentSets.from_data(data, states, allowed=allowed, prune=np.inf)
    graphs, scores = all_dags(sets.lists)
    np.testing.assert_allclose(P, edge_probabilities(graphs, np.exp(scores - scores.max())), atol=1e-9)


def test_networks_are_checked(tmp_path, monkeypatch):
    """Without downloading anything: the content has to be the expected one."""
    content = b'network asia {}'
    page = tmp_path / 'asia.bif.gz'
    page.write_bytes(gzip.compress(content))
    monkeypatch.setattr(datasets, 'NETWORKS', tmp_path / 'networks')
    monkeypatch.setattr(datasets, 'REPOSITORY', page.as_uri().replace('asia', '{0}'))
    with pytest.raises(ValueError, match='no longer'):
        datasets.network_file('asia')
    assert not (tmp_path / 'networks').exists()
    monkeypatch.setattr(datasets, '_checksums', lambda path: {'asia.bif': datasets._sha256(content)})
    path = datasets.network_file('asia')
    assert path.read_bytes() == content
    page.unlink()
    assert datasets.network_file('asia') == path          # it is not downloaded again
    path.write_bytes(b'other')
    with pytest.raises(ValueError, match='delete it'):
        datasets.network_file('asia')
    path.unlink()
    with pytest.raises(RuntimeError, match='could not be downloaded'):
        datasets.network_file('asia')


def test_blocks():
    graph = np.zeros((6, 6), dtype=bool)
    for u, v in ((0, 2), (2, 4), (1, 3), (3, 5), (1, 0)):
        graph[u, v] = True
    assert split(graph, 3) == [[0, 2, 4], [1, 3, 5]]
    assert order_blocks(graph, split(graph, 3)) == [[1, 3, 5], [0, 2, 4]]


@pytest.mark.parametrize('name', ['trap_a2_mild_p90_b1_r0', 'control_n10_p90_r1'])
def test_formulas_of_the_constructed_problems(name):
    problem = problems()[name]()
    graphs, scores = all_dags(problem.lists)
    np.testing.assert_allclose(problem.exact, edge_probabilities(graphs, np.exp(scores - scores.max())),
                               atol=1e-9)


def test_repeated_blocks():
    one, three = Problem([Trap(2, 2., 25., .5)], 0), Problem([Trap(2, 2., 25., .5)] * 3, 0)
    np.testing.assert_allclose(np.sort(three.exact[three.exact > 0])[::3], np.sort(one.exact[one.exact > 0]))


def test_results_of_the_paper():
    methods, search = tables.load()
    full = methods[(methods.group != 'constructed') & (methods.run == 0) & (methods.fraction == 1)]
    count = tables.count(full, ['method'])
    assert count.loc['search'].tolist() == [263, 0, 0, 7]
    assert count.loc['direct'].tolist() == [245, 0, 23, 2]
    assert count.loc['gibbs'].tolist() == [216, 0, 29, 25]
    assert count.loc['gibby'].tolist() == [230, 1, 19, 20]
    assert set(full.problem) == set(names()) and set(search.problem) == {*names(), *problems()}
    assert tables.clopper_pearson(0, 263)[1] == pytest.approx(0.0139, abs=1e-4)


@pytest.mark.slow
def test_repeats_a_result_of_the_paper():
    """The same chains, so the same errors and diagnostics (about two minutes of 4 cores)."""
    from experiments.competitors import gibbs_at
    methods, _ = tables.load()
    name = 'control_n10_p50_r0'
    row = methods[(methods.problem == name) & (methods.method == 'direct') & (methods.run == 0)]
    problem = problems()[name]()
    for ours, (_, paper) in zip(gibbs_at('direct', problem.sets(), problem.exact, row.steps.astype(int).tolist()),
                                row.iterrows()):
        for column in ('error', 'rhat', 'ess', 'asdsf', 'max_difference'):
            assert ours[column] == pytest.approx(paper[column], rel=1e-6)
