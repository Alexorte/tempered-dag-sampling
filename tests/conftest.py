import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]


def sample(d, n, seed):
    """Data of a chain X0 -> X1 -> ..., with two or three states."""
    rng = np.random.default_rng(seed)
    levels = [2 + v % 2 for v in range(d)]
    codes = np.zeros((n, d), dtype=int)
    codes[:, 0] = rng.integers(0, 2, n)
    for v in range(1, d):
        noise = rng.random(n) < 0.4
        codes[:, v] = np.where(noise, rng.integers(0, levels[v], n), codes[:, v - 1] % levels[v])
    data = pd.DataFrame({f'X{v}': [f's{k}' for k in codes[:, v]] for v in range(d)})
    return data, {f'X{v}': [f's{k}' for k in range(levels[v])] for v in range(d)}, codes, levels


@pytest.fixture(scope='session')
def four():
    """Four variables: every one of the 543 graphs can be listed."""
    from tempered_dag import ParentSets
    from reference import all_dags
    data, states, codes, levels = sample(4, 60, 1)
    sets = ParentSets.from_data(data, states, prune=np.inf, threads=1)
    graphs, scores = all_dags(sets.lists)
    assert len(graphs) == 543
    return sets, graphs, np.exp(scores - scores.max()), scores
