"""What a method returns."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Answer:
    """`edge_probabilities`: matrix with [u, v] = P(u -> v | data), or None if the method abstains.
    `warnings`: why it abstains. `estimate`: what it would have answered; if the method abstains,
    do not rely on it (it can be None if it could not even be computed). `signals`: the numbers
    the decision looks at. `source`: for the search method, 'average' or 'weighted'. `samples`:
    the graphs of each chain, as parent masks. `chain_probabilities`: the edge probabilities of each
    chain on its own. `cpu_time_s`: CPU time of each part."""
    method: str
    estimate: np.ndarray
    warnings: list
    signals: dict
    names: list
    source: str = 'average'
    samples: list = field(default_factory=list, repr=False)
    chain_probabilities: list = field(default_factory=list, repr=False)
    cpu_time_s: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict, repr=False)

    @property
    def trusted(self):
        return not self.warnings

    @property
    def edge_probabilities(self):
        return self.estimate if self.trusted else None

    def edges(self, at_least=0.01):
        """The edges with at least that probability, from most to least probable."""
        if not self.trusted:
            raise ValueError(f'The method abstains: {"; ".join(self.warnings)}')
        p = self.estimate
        rows = [(self.names[u], self.names[v], p[u, v]) for u, v in zip(*np.nonzero(p >= at_least))]
        table = pd.DataFrame(rows, columns=['from', 'to', 'probability'])
        return table.sort_values('probability', ascending=False, ignore_index=True)

    def __str__(self):
        if self.trusted:
            return f'{self.method}: answers ({self.source} of the chains)'
        return f'{self.method}: ABSTAINS ({"; ".join(self.warnings)})'
