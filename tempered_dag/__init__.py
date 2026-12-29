"""Edge probabilities of Bayesian networks that say when they cannot be trusted.

    from tempered_dag import ParentSets, tempered_direct, tempered_search

    sets = ParentSets.from_data(data, states)
    answer = tempered_direct(sets)
    answer.edge_probabilities      # None if the method abstains
"""
from tempered_dag.answer import Answer
from tempered_dag.direct import tempered_direct
from tempered_dag.parent_sets import ParentSets
from tempered_dag.search import tempered_search

__all__ = ['Answer', 'ParentSets', 'tempered_direct', 'tempered_search']
__version__ = '1.0.0'
