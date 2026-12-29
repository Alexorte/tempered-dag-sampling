"""Runs the methods of the paper on one problem.

    python -m experiments.run asia_n100_s200
    python -m experiments.run alarm_n1000_s200 --group connected --methods search direct gibbs
    python -m experiments.run trap_a3_mild_p50_b1_r0 --methods search direct --run 5

Tempered search goes first, because the CPU it spends is the budget of the others; if its result is
already in the output folder, it is read from there. Writes `search_*.csv` and `methods_*.csv`, with
the columns of the files in `results/`. Linux only (CPU times are not comparable between machines:
run all the methods of a problem in the same one). Use one thread for the linear algebra
(OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1)."""
import argparse
from pathlib import Path

import pandas as pd

from experiments import competitors, datasets
from experiments.constructed import problems
from experiments.exact import exact_posterior
from tempered_dag import ParentSets, tempered_search

METHODS = ('search', 'direct', 'gibbs', 'gibby', 'bidag', 'bidag_larger', 'ais')


def search_row(sets, exact, threads):
    answer = tempered_search(sets, threads=threads)
    weighted = answer.details['weighted_estimate']
    average = sum(answer.chain_probabilities) / len(answer.chain_probabilities)

    def error(p):
        return None if p is None else competitors.worst_edge(p, exact, sets.allowed)
    return {'budget_s': sum(answer.cpu_time_s.values()), 'parent_sets_cpu_s': sets.cpu_time_s,
            'error': error(answer.estimate), 'answers': answer.trusted,
            'source': answer.source if answer.trusted else None,
            'error_average': error(average), 'error_weighted': error(weighted),
            'chains': len(answer.samples), 'start_zones': len(set(answer.details['start_zones'])),
            **answer.signals['average']}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('problem')
    parser.add_argument('--group', default='separate', choices=['separate', 'connected'])
    parser.add_argument('--methods', nargs='+', default=['search', 'direct'], choices=METHODS)
    parser.add_argument('--run', type=int, default=0, help='another seed for direct and gibbs')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--paper-budget', action='store_true',
                        help='take the budget from results/search.csv, without running tempered search')
    parser.add_argument('--times', type=int, default=1,
                        help='give the other methods this many times the budget')
    parser.add_argument('--out', type=Path, default=Path('runs'))
    cli = parser.parse_args()
    dataset, group = None, 'constructed'
    if cli.problem in problems():
        problem = problems()[cli.problem]()
        sets, exact = problem.sets(), problem.exact
    else:
        dataset, group = datasets.load(cli.problem), cli.group
        if group not in datasets.groups(cli.problem):
            parser.error(f'{cli.problem} has a single block: there is no connected version')
        exact, allowed = exact_posterior(dataset, group, cli.threads)
        sets = ParentSets.from_data(dataset.data, dataset.states, allowed=allowed,
                                    threads=cli.threads)
    key = {'group': group, 'problem': cli.problem}
    cli.out.mkdir(parents=True, exist_ok=True)
    path = cli.out / f'search_{group}_{cli.problem}.csv'
    if cli.paper_budget:
        rows = pd.read_csv(datasets.ROOT / 'results' / 'search.csv')
        ours = rows[(rows.group == group) & (rows.problem == cli.problem)].iloc[0]
    elif not path.exists():
        pd.DataFrame([{**key, **search_row(sets, exact, cli.threads)}]).to_csv(path, index=False)
    if not cli.paper_budget:
        ours = pd.read_csv(path).iloc[0]
    print(ours.to_string(), flush=True)
    sets.cpu_time_s = float(ours['parent_sets_cpu_s'])   # the same charge for all the methods
    budget = cli.times * float(ours['budget_s'])
    suffix = f'_x{cli.times}' if cli.times > 1 else ''
    for method in cli.methods:
        if method == 'search':
            continue
        try:
            if method in ('direct', 'gibbs'):
                rows = competitors.gibbs(method, sets, exact, budget, cli.run, cli.threads)
            elif method == 'gibby':
                rows = competitors.gibby(sets, exact, budget, cli.threads,
                                         reversals=dataset is not None)
            elif method == 'ais':
                rows = competitors.ais(sets, exact, budget, cli.threads)
            elif dataset is None:
                raise ValueError('BiDAG needs data: it cannot run on the constructed problems')
            else:
                rows = competitors.bidag(dataset, sets.allowed, exact, budget,
                                         method == 'bidag_larger', cli.threads)
        except competitors.DoesNotFit as error:
            print(f'{method}: {error}', flush=True)
            continue
        table = pd.DataFrame([{**key, 'method': method, 'run': cli.run, 'budget_s': budget, **row}
                              for row in rows])
        table.to_csv(cli.out / f'methods_{group}_{cli.problem}_{method}_{cli.run}{suffix}.csv', index=False)
        print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
