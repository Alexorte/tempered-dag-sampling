import itertools

import numpy as np
import pytest
from conftest import sample
from reference import bdeu

from tempered_dag import ParentSets


def test_every_set_has_its_bdeu_score():
    data, states, codes, levels = sample(6, 80, 0)
    sets = ParentSets.from_data(data, states, max_parents=3, prune=np.inf, threads=2)
    for v, (masks, scores) in enumerate(sets.lists):
        others = [u for u in range(6) if u != v]
        expected = {sum(1 << u for u in p): bdeu(codes, levels, v, p)
                    for k in range(4) for p in itertools.combinations(others, k)}
        assert dict(zip(masks.tolist(), scores)) == pytest.approx(expected, abs=1e-9)
        assert np.all(np.diff(scores) <= 0)


def test_states_that_are_not_observed_count():
    data, states, codes, levels = sample(3, 20, 0)
    states['X0'].append('never seen')
    sets = ParentSets.from_data(data, states)
    assert sets.score(1, 0b001) == pytest.approx(bdeu(codes, [3, *levels[1:]], 1, [0]))


def test_allowed_edges():
    data, states, _, _ = sample(5, 50, 2)
    allowed = np.ones((5, 5), dtype=bool)
    allowed[0, 3] = allowed[4, 1] = False
    sets = ParentSets.from_data(data, states, allowed=allowed)
    assert not any(int(m) & 1 for m in sets.lists[3][0])
    assert not any(int(m) >> 4 & 1 for m in sets.lists[1][0])
    assert any(int(m) & 1 for m in sets.lists[2][0])


def test_pruning_changes_nothing_that_matters():
    data, states, _, _ = sample(7, 300, 3)
    full = ParentSets.from_data(data, states, prune=np.inf)
    pruned = ParentSets.from_data(data, states)
    assert pruned.kept.sum() < full.kept.sum()
    np.testing.assert_allclose(pruned.membership(), full.membership(), atol=1e-12)


def test_wrong_lists():
    for lists in ([([1], [0.]), ([0], [0.])],                  # a node in its own set, no empty set
                  [([0, 0], [0., 1.]), ([0], [0.])],           # repeated
                  [([0, 4], [0., 1.]), ([0], [0.])],           # unknown node
                  [([0, 2], [0., np.nan]), ([0], [0.])]):      # not finite
        with pytest.raises(ValueError):
            ParentSets.from_lists(lists)
