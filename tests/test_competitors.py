"""The other methods against every graph of a small problem, edge by edge and with directions."""
import os
import shutil

import numpy as np
import pytest
from conftest import sample
from reference import all_dags, edge_probabilities

from experiments.competitors import _bidag_chain, ais_run
from tempered_dag import ParentSets
from tempered_dag.graphs import adjacency


@pytest.fixture(scope='module')
def problem():
    """Four variables, at most 5 parents, and two forbidden edges."""
    data, states, codes, levels = sample(4, 60, 1)
    allowed = ~np.eye(4, dtype=bool)
    allowed[1, 0] = allowed[0, 3] = False
    sets = ParentSets.from_data(data, states, allowed=allowed, prune=np.inf)
    graphs, scores = all_dags(sets.lists)
    exact = edge_probabilities(graphs, np.exp(scores - scores.max()))
    assert np.abs(exact - exact.T)[np.triu_indices(4, 1)].max() > 0.2       # directions matter
    return sets, codes, np.array(levels), allowed, exact


def test_ais(problem):
    sets, _, _, _, exact = problem
    estimate, ess, _ = ais_run(sets, [[3, r] for r in range(20_000)], 60, 2)
    assert ess > 5_000
    np.testing.assert_allclose(estimate, exact, atol=0.02)


@pytest.mark.skipif(not (os.environ.get('RSCRIPT') or shutil.which('Rscript')), reason='no R')
def test_bidag(problem):
    """The raw frequencies of its graphs, without averaging over equivalence classes."""
    _, codes, levels, allowed, exact = problem
    forbidden = ~allowed & ~np.eye(4, dtype=bool)
    graphs, _ = _bidag_chain(codes, levels, 200_000, 5, 'full', forbidden, None)
    kept = np.asarray(graphs)[len(graphs) // 10:]
    np.testing.assert_allclose(np.mean([adjacency(g) for g in kept], axis=0), exact, atol=0.03)
