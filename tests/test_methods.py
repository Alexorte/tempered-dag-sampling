import numpy as np
import pytest
from conftest import sample
from reference import edge_probabilities
from scipy.stats import norm, rankdata

from tempered_dag import ParentSets, search, tempered_direct, tempered_search
from tempered_dag.decision import halves, new_zone_probability, warnings
from tempered_dag.diagnostics import ess, rhat
from tempered_dag.weights import solve_flow
from tempered_dag.zones import label


def test_direct_answers_and_abstains(four):
    sets, graphs, weights, _ = four
    answer = tempered_direct(sets, steps=100_000)
    assert answer.trusted
    exact = edge_probabilities(graphs, weights)
    assert np.abs(answer.edge_probabilities - exact).max() < 0.02
    assert (answer.edges(0.5).probability >= 0.5).all()
    short = tempered_direct(sets, steps=60, chains=4)
    assert not short.trusted and short.edge_probabilities is None and short.estimate is not None
    with pytest.raises(ValueError):
        short.edges()


def test_search(four, monkeypatch):
    sets, graphs, weights, _ = four
    monkeypatch.setattr(search, 'SHORT_CHAINS', 40)
    monkeypatch.setattr(search, 'SHORT_STEPS', 200)
    answer = tempered_search(sets, steps=50_000)
    exact = edge_probabilities(graphs, weights)
    assert answer.trusted and answer.source == 'average'
    assert np.abs(answer.edge_probabilities - exact).max() < 0.04
    assert np.abs(answer.details['weighted_estimate'] - exact).max() < 0.1


def test_forbidden_edges_get_zero(monkeypatch):
    data, states, _, _ = sample(5, 200, 4)
    allowed = np.ones((5, 5), dtype=bool)
    allowed[1, 0] = allowed[3, 2] = False
    sets = ParentSets.from_data(data, states, allowed=allowed)
    monkeypatch.setattr(search, 'SHORT_CHAINS', 40)
    monkeypatch.setattr(search, 'SHORT_STEPS', 200)
    for answer in (tempered_direct(sets, steps=20_000), tempered_search(sets, steps=20_000)):
        assert answer.estimate[1, 0] == answer.estimate[3, 2] == 0
        assert answer.estimate[0, 1] > 0.9


def test_halves_and_signals():
    assert halves(['0', '0', '1', '0', '2']) == ([0, 2, 3, 4], [1])
    assert new_zone_probability(['0', '0', '1', '2']) == 0.5
    assert not warnings({'halves': 0.05, 'interval': 0.1})
    assert len(warnings({'halves': 0.051, 'interval': None})) == 2


def test_diagnostics_see_a_chain_apart():
    x = np.random.default_rng(0).normal(size=(4, 500, 2))
    assert rhat(x).max() < 1.01 and ess(x).min() > 1500
    x[0, :, 1] += 3
    assert rhat(x)[0] < 1.01 < 1.2 < rhat(x)[1]


def test_ess_counts_the_variance_between_chains():
    """Independent draws in chains with different means: the published formula, term by term."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 1000, 4)) + rng.normal(size=(4, 1, 4)) * [0, 0.2, 0.5, 5]
    halves_ = np.concatenate([x[:, :500], x[:, 500:]])
    ranks = rankdata(halves_.reshape(4000, 4), axis=0).reshape(8, 500, 4)
    z = norm.ppf((ranks - 0.375) / 4000.25)
    expected = []
    for e in range(4):
        within = z[:, :, e].var(axis=1, ddof=1).mean()
        total = within * 499 / 500 + z[:, :, e].mean(axis=1).var(ddof=1)
        lagged = np.mean([np.correlate(c - c.mean(), c - c.mean(), 'full')[499:] / 500
                          for c in z[:, :, e]], axis=0)
        rho = 1 - (within - lagged) / total
        rho[0] = 1
        smallest, tau = np.inf, -1.
        for pair in rho[::2] + rho[1::2]:
            if pair <= 0:
                break
            smallest = min(smallest, pair)
            tau += 2 * smallest
        expected.append(4000 / tau)
    assert np.allclose(ess(x), expected)
    assert ess(x)[0] > 3000 and ess(x)[3] < 10


def test_solve_flow_without_weight_or_solution():
    log = np.log
    # The second zone gets more from the first than its whole target: no weight of its own
    z = solve_flow({'a': 0., 'b': 0.}, {('a', 'a'): log(.5), ('b', 'b'): log(.5),
                                        ('a', 'b'): -np.inf, ('b', 'a'): log(.8)})
    assert z == {'a': pytest.approx(log(2)), 'b': -np.inf}
    # Two zones that a sweep cannot tell apart: each one on its own
    same = {(x, y): log(.5) for x in 'ab' for y in 'ab'}
    assert solve_flow({'a': 0., 'b': 0.}, same) == {'a': pytest.approx(log(2)), 'b': pytest.approx(log(2))}


def test_labels():
    rows = np.zeros((4, 40), dtype=np.uint8)
    rows[1, :5] = rows[2, :10] = 1       # 0 - 1 - 2 are joined through 1
    rows[3, 20:] = 1
    assert label(rows, [1., 2., 3., 9.], [], [], []) == ['n1', 'n1', 'n1', 'n0']
    assert label(rows, [1., 2., 3., 9.], rows[3:], [9.], ['0']) == ['n0', 'n0', 'n0', '0']
    assert label(rows[:2], [1., 2.], rows[3:], [2.], ['7']) == ['7', '7']     # a tie in the score
