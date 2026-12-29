"""The tables of the paper, from the results in a folder (by default, those of the paper).

    python -m experiments.tables [FOLDER]

A method fails in a problem if some edge is more than 0.05 away from the exact probability. Its
answer is right or wrong, or it abstains, and then it would have been right or wrong."""
import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import constructed

RESULTS = Path(__file__).resolve().parents[1] / 'results'
TOLERANCE = 0.05
TOLERANCES = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
FRACTIONS = (0.125, 0.25, 0.5, 1)
NAMES = {'search': 'Tempered search', 'direct': 'Tempered direct', 'gibbs': 'Gibbs',
         'gibby': 'Gibby', 'bidag': 'BiDAG', 'bidag_larger': 'BiDAG (larger space)', 'ais': 'AIS'}
STATES = ('right', 'wrong', 'abstains, right', 'abstains, wrong')
DIAGNOSTICS = {'R-hat < 1.01, ESS > 400': lambda t: (t.rhat < 1.01) & (t.ess > 400),
               'R-hat < 1.1': lambda t: t.rhat < 1.1,
               'maxdiff < 0.1': lambda t: t.max_difference < 0.1,
               'maxdiff < 0.3': lambda t: t.max_difference < 0.3,
               'maxdiff between halves < 0.1': lambda t: t.halves_difference < 0.1,
               'ASDSF < 0.01': lambda t: t.asdsf < 0.01, 'ASDSF < 0.05': lambda t: t.asdsf < 0.05}


def load(folder=RESULTS):
    """(methods, search): one row per problem, method, run and checkpoint; and one row per problem
    for tempered search, with its signals. The search is also in `methods`, with all the CPU."""
    search, methods = (pd.concat([pd.read_csv(p) for p in sorted(Path(folder).glob(f'{name}*.csv'))],
                                 ignore_index=True) for name in ('search', 'methods'))
    row = search[['group', 'problem', 'budget_s', 'error', 'answers']]
    methods = pd.concat([row.assign(method='search', run=0, fraction=1.), methods],
                        ignore_index=True)
    methods['answers'] = methods['answers'].astype(bool)
    parts = methods['problem'].str.extract(r'^([a-z]+)_n(\d+)_s(\d+)$')
    methods['network'], methods['cases'], methods['seed'] = parts[0], parts[1], parts[2]
    return methods, search


def states(table, tolerance=TOLERANCE):
    fails = table['error'] > tolerance
    names = np.where(table['answers'], np.where(fails, 'wrong', 'right'),
                     np.where(fails, 'abstains, wrong', 'abstains, right'))
    return pd.Categorical(names, STATES)


def count(table, by, tolerance=TOLERANCE):
    """Problems in each state, by some columns."""
    keys = [table[k] for k in by]
    out = pd.crosstab(keys, states(table, tolerance), dropna=False)
    out = out.reindex(columns=list(STATES), fill_value=0).rename_axis(columns=None)
    return out.loc[[k for k in NAMES if k in out.index]] if by == ['method'] else out


def clopper_pearson(k, n, level=0.95):
    """Exact interval of a proportion, k out of n."""
    def tail(p, start, end):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(start, end + 1))

    def root(above):
        a, b = 0., 1.
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if above(m) else (a, m)
        return (a + b) / 2
    q = (1 - level) / 2
    return (0. if k == 0 else root(lambda p: tail(p, k, n) < q),
            1. if k == n else root(lambda p: tail(p, 0, k) > q))


def paired(a, b, resamples=10_000):
    """a minus b, problem by problem, with 95 % intervals that resample whole data seeds."""
    both = a.merge(b, on=['group', 'problem', 'seed'])
    fails = [(both[f'error_{s}'] > TOLERANCE).astype(float) for s in 'xy']
    right = [both[f'answers_{s}'] * (1 - f) for s, f in zip('xy', fails)]
    d = np.column_stack([fails[0] - fails[1], right[0] - right[1], both.error_x - both.error_y])
    seeds = sorted(both['seed'].unique())
    sums = np.array([d[both['seed'] == s].sum(0) for s in seeds])
    n = np.array([(both['seed'] == s).sum() for s in seeds])
    i = np.random.default_rng(0).integers(0, len(seeds), (resamples, len(seeds)))
    means = sums[i].sum(1) / n[i].sum(1)[:, None]
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    out = {'problems': len(both), 'closer': int((d[:, 2] < 0).sum())}
    for j, name in enumerate(('fails', 'right answers', 'error')):
        out[name] = f'{d[:, j].mean():+.3f} ({low[j]:+.3f}, {high[j]:+.3f})'
    return out


def stopping(direct):
    """Tempered direct stopped at the first checkpoint where its diagnostics are fine."""
    rows = []
    for _, t in direct.sort_values('fraction').groupby(['group', 'problem']):
        ready = t[t['answers']]
        stop, last = (ready.iloc[0] if len(ready) else t.iloc[-1]), t.iloc[-1]
        rows.append({'answers': bool(len(ready)), 'error': stop.error, 'cpu': stop.cpu_s,
                     'all': last.cpu_s, 'fixed': stop.parent_sets_cpu_s})
    t = pd.DataFrame(rows)
    given = t[t['answers']]
    return {'answers': len(given), 'wrong': int((given.error > TOLERANCE).sum()),
            'worst': given.error.max(), 'mean share of the CPU': (t.cpu / t['all']).mean(),
            'mean share of the sampling CPU': ((t.cpu - t.fixed) / (t['all'] - t.fixed)).mean(),
            'share of the total CPU': t.cpu.sum() / t['all'].sum()}


def kind(problem):
    """Row of a constructed problem in the table by type."""
    parts = problem.split('_')
    if parts[0] == 'control':
        return f'control, barrier {int(parts[1][1:]):2d}'
    return f'{parts[4][1:]} trap{"s" * (parts[4] != "b1")} of {14 if parts[1] == "a2" else 20} variables'


def title(text):
    print(f'\n## {text}\n')


def evaluation(methods, search):
    everything = methods[methods['group'] != 'constructed']
    first = everything[everything['run'] == 0]
    full = first[first['fraction'] == 1]
    order = [m for m in NAMES if m in set(full['method'])]
    title('States with all the CPU, and largest error in each one')
    table = count(full, ['method'])
    print(table.rename(NAMES).to_string())
    print(full.assign(state=states(full)).pivot_table(index='method', columns='state', values='error',
          aggfunc='max', observed=False).reindex(order).rename(NAMES).round(3).to_string())

    title('Answers, wrong answers (95 % interval), and failures if it always answered')
    for m in order:
        t, r = full[full['method'] == m], table.loc[m]
        given = r['right'] + r['wrong']
        low, high = clopper_pearson(r['wrong'], given)
        print(f'{NAMES[m]:21s} {given:3d} of {len(t)}   {r["wrong"]} of {given} ({100 * low:.1f} %, '
              f'{100 * high:.1f} %)   fails {(t.error > TOLERANCE).sum():3d}   median error '
              f'{t.error.median():.4f}   worst {t.error.max():.3f}')

    title('By group: answers / wrong answers / failures if it always answered')
    for column in ('group', 'network', 'cases'):
        cells = full.assign(fails=full.error > TOLERANCE,
                            wrong=full.answers & (full.error > TOLERANCE))
        cells = cells.groupby([column, 'method'])[['answers', 'wrong', 'fails']].sum()
        cells = cells.astype(str).agg(' / '.join, axis=1).unstack().reindex(columns=order)
        print(cells.rename(columns=NAMES).fillna('-').to_string(), '\n')

    title('With part of the CPU: right answers / wrong answers / failures')
    for m in order[1:]:
        t = count(first[first['method'] == m], ['fraction'])
        print(f'{NAMES[m]:21s} ' + '   '.join(
            f'{f}: {r["right"]}/{r["wrong"]}/{r["wrong"] + r["abstains, wrong"]}' for f, r in t.iterrows()))
    direct = first[first['method'] == 'direct']
    print('\nTempered direct, stopping when its diagnostics are fine:')
    print(pd.Series(stopping(direct)).round(3).to_string())

    title('Other tolerances: wrong answers / failures')
    for m in order:
        t = full[full['method'] == m]
        print(f'{NAMES[m]:21s} ' + '   '.join(
            f'{x}: {(t.answers & (t.error > x)).sum()}/{(t.error > x).sum()}' for x in TOLERANCES))

    title('Tempered direct minus each method, problem by problem')
    full_direct = full[full['method'] == 'direct']
    print(pd.DataFrame({NAMES[m]: paired(full_direct, full[full['method'] == m])
                        for m in order if m != 'direct'}).T.to_string())

    title('Other diagnostics: answers / wrong answers')
    chains = full[full['method'].isin(['direct', 'gibbs', 'gibby'])]
    print(pd.DataFrame({NAMES[m]: {name: f'{rule(t).sum()} / {(rule(t) & (t.error > TOLERANCE)).sum()}'
                                   for name, rule in DIAGNOSTICS.items()}
                        for m, t in chains.groupby('method')}).to_string())

    title('The signals of tempered search (halves and interval) on the chains of tempered direct')
    t = direct[direct['search_rule_answers'].notna()] if 'search_rule_answers' in direct else direct[:0]
    if len(t):
        print(count(t.assign(answers=t.search_rule_answers.astype(bool)), ['fraction']).to_string())

    title('Tempered search: average of the chains or weighted zones')
    ours = search[search['group'] != 'constructed']
    for name in ('average', 'weighted'):
        e = ours[f'error_{name}']
        print(f'{name:9s} chosen in {(ours.source == name).sum()}, fails in {(e > TOLERANCE).sum()}, '
              f'median error {e.median():.4f}')
    print('Abstains in:')
    print(ours[~ours['answers'].astype(bool)][['group', 'problem', 'error_average', 'error_weighted']]
          .round(3).to_string(index=False))

    title('Tempered direct with another seed, in the same problems')
    again = everything[(everything['run'] == 1) & (everything['fraction'] == 1)]
    same = full_direct.merge(again[['group', 'problem']])
    for name, t in (('first', same), ('second', again)):
        t = t.assign(method='direct')
        print(f'{name:6s}', '   '.join(f'{k}: {n}' for k, n in count(t, ['method']).iloc[0].items()),
              f'  median error {t.error.median():.4f}')

    title('CPU: budget per problem (hours), and share of it that each method spent')
    print(ours.budget_s.div(3600).describe()[['50%', 'max']].round(2).to_string())
    others = full[full['method'] != 'search']
    print((others.cpu_s / others.budget_s).groupby(others['method']).describe()
          [['min', '50%', 'max']].reindex(order[1:]).rename(NAMES).round(2).to_string())


def constructed_problems(methods):
    title('The traps: prizes, barriers (nats) and weight of the zone of F in the hottest replica')
    rows = []
    for a in (2, 3):
        for prize, (hg, hp) in constructed.PRIZES.items():
            for weight in (.5, .9):
                b = constructed.Trap(a, hg, hp, weight)
                leave, enter = b.barriers()
                rows.append({'variables': b.size, 'hg': hg, 'hp': hp, 'hF': b.hF, 'weight': weight,
                             'leave': leave, 'enter': enter, 'weight, hottest': b.weight(.1)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    title('Constructed problems by type: runs, answers, wrong answers and worst error')
    t = methods[(methods['group'] == 'constructed') & (methods['fraction'] == 1)]
    t = t.assign(type=t['problem'].map(kind), wrong=t.answers & (t.error > TOLERANCE))
    t = t.groupby(['type', 'method']).agg(runs=('error', 'size'), answers=('answers', 'sum'),
                                          wrong=('wrong', 'sum'), median=('error', 'median'),
                                          worst=('error', 'max'))
    print(t.rename(NAMES).round(3).to_string())


def stronger_traps(folder):
    """One trap with larger and larger prizes (`experiments/stronger_traps.py`). Gibby is left out: in
    the traps it can only use one of its three moves."""
    files = sorted(Path(folder).glob('stronger_*.csv'))
    if not files:
        return
    title('Stronger traps: runs, answers, wrong answers, failures and worst error; `outside`: median '
          'number of chains\nthat never enter the zone of F; `barrier`: nats to enter it, with 14 and 20 '
          'variables')
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = t[t['method'] != 'gibby']
    t = t.assign(fails=t.error > TOLERANCE, answers=t.answers.astype(bool), barrier=10 * t.hot_barrier)
    t['wrong'] = t.answers & t.fails
    out = t.groupby(['method', 'factor']).agg(
        barrier=('barrier', lambda b: ' and '.join(f'{x:g}' for x in sorted(b.round(6).unique()))),
        runs=('error', 'size'), answers=('answers', 'sum'), wrong=('wrong', 'sum'),
        fails=('fails', 'sum'), worst=('error', 'max'), outside=('only_rest', 'median'))
    print(out.reindex([m for m in NAMES if m in set(t['method'])], level=0).rename(NAMES, level=0)
          .round(3).to_string(na_rep='-'))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('folder', nargs='?', default=RESULTS)
    folder = parser.parse_args().folder
    methods, search = load(folder)
    evaluation(methods, search)
    constructed_problems(methods)
    stronger_traps(folder)


if __name__ == '__main__':
    main()
