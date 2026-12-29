"""How strong must a trap be to fool each method? One trap, with the prizes of the strong ones
multiplied by a factor. (Done after the evaluation of the paper.)

    python -m experiments.stronger_traps 3 2.5 50 --methods search direct gibbs gibby --runs 10

is a trap with a = 3, prizes 2.5 times larger and a zone of F that weighs 50 %. Tempered search is run
once, and its CPU time is the budget of each run of the others. Writes `stronger_*.csv`, a row per
run. For the chains, `in_zone` counts those with some graph where F has parents, and
`only_rest` those with none; `swaps` is the lowest acceptance rate between two neighbouring
replicas."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import competitors as co
from experiments.constructed import PRIZES, Problem, Trap
from experiments.run import search_row
from tempered_dag.gibbs import geometric_betas, tempered_gibbs


def trap(a, factor, weight):
    hg, hp = PRIZES['strong']
    return Trap(a, factor * hg, factor * hp, weight / 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('a', type=int)
    parser.add_argument('factor', type=float)
    parser.add_argument('weight', type=int)
    parser.add_argument('--methods', nargs='+', default=['direct', 'gibbs'],
                        choices=['search', 'direct', 'gibbs', 'gibby'])
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('runs'))
    cli = parser.parse_args()
    block = trap(cli.a, cli.factor, cli.weight)
    problem = Problem([block], 0)
    sets, exact = problem.sets(), problem.exact
    F = int(np.random.default_rng([25, 12, 0]).permutation(block.size)[0])   # as in Problem
    assert np.isclose(exact[:, F].max(), cli.weight / 100)
    key = {'a': cli.a, 'factor': cli.factor, 'weight': cli.weight, 'hF': block.hF,
           'hot_weight': block.weight(.1), 'hot_barrier': .1 * block.barriers()[1]}
    ours = search_row(sets, exact, cli.threads)
    budget, sets.cpu_time_s = ours['budget_s'], ours['parent_sets_cpu_s']
    rows = []
    if 'search' in cli.methods:
        rows.append({**key, 'method': 'search', 'run': 0, 'error': ours['error'],
                     'answers': ours['answers'], 'cpu_s': budget})
    seed = co.SEED['gibby']
    for method in cli.methods:
        for run in range(cli.runs if method != 'search' else 0):
            extra = {}
            if method == 'gibby':
                co.SEED['gibby'] = seed + 1000 * run
                row = co.gibby(sets, exact, budget, cli.threads, reversals=False)[-1]
            else:
                seen = []

                def recorded(*args, **kwargs):
                    seen.append(tempered_gibbs(*args, **kwargs))
                    return seen[-1]
                co.tempered_gibbs = recorded
                row = co.gibbs(method, sets, exact, budget, run, cli.threads)[-1]
                co.tempered_gibbs = tempered_gibbs
                last = [chain[-1] for chain in seen[-1]]
                share = np.array([(r['samples'][:, F] != 0).mean() for r in last])
                extra = {'in_zone': int((share > 0).sum()), 'only_rest': int((share == 0).sum())}
                if len(geometric_betas(co.REPLICAS[method])) > 1:
                    extra['swaps'] = min(min(r['swap_acceptance']) for r in last)
            rows.append({**key, 'method': method, 'run': run, **{k: row[k] for k in (
                'error', 'answers', 'rhat', 'ess', 'steps', 'cpu_s')}, **extra})
            print(rows[-1], flush=True)
    cli.out.mkdir(parents=True, exist_ok=True)
    name = f'stronger_a{cli.a}_x{cli.factor:g}_p{cli.weight}_{"-".join(cli.methods)}.csv'
    pd.DataFrame(rows).to_csv(cli.out / name, index=False)


if __name__ == '__main__':
    main()
