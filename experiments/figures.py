"""The three figures of the evaluation.

    python -m experiments.figures [FOLDER] [--out figures]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.tables import FRACTIONS, NAMES, RESULTS, STATES, count, load

STYLE = {'axes.facecolor': '#EAEAF2', 'axes.edgecolor': 'white', 'axes.grid': True,
         'axes.axisbelow': True, 'grid.color': 'white', 'xtick.bottom': False, 'ytick.left': False,
         'font.size': 9, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
         'legend.fontsize': 8, 'legend.frameon': False, 'patch.edgecolor': 'white',
         'hatch.color': 'white', 'hatch.linewidth': 0.8, 'pdf.fonttype': 42}
BLUE, LIGHT, RED, GREEN, OCHRE, GREY = '#527ea6', '#99b6d2', '#b32f4e', '#539b86', '#b5831a', '#a0a0a0'
LOOK = {'right': (BLUE, '', 'Answers, right'), 'wrong': ('#1a1a1a', '', 'Answers, wrong'),
        'abstains, right': (LIGHT, '///', 'Abstains; it would be right'),
        'abstains, wrong': (RED, 'xxx', 'Abstains; it would be wrong')}
CURVES = {'direct': (BLUE, 'o', '-'), 'gibbs': (GREEN, 's', '--'), 'gibby': (OCHRE, 'D', '-.'),
          'bidag': (RED, 'v', '-'), 'ais': (GREY, 'X', ':')}


def states_figure(full):
    table = count(full, ['method'])
    share = 100 * table.div(table.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    left = 0.
    for state in STATES:
        color, hatch, text = LOOK[state]
        ax.barh(range(len(table)), share[state], left=left, color=color, hatch=hatch, height=0.72,
                lw=0.5, label=text)
        for i, (n, s) in enumerate(zip(table[state], share[state])):
            if s >= 4:
                x = s / 2 + (left if isinstance(left, float) else left.iloc[i])
                ax.text(x, i, n, ha='center', va='center', fontsize=8,
                        color='0.15' if color == LIGHT else 'white',
                        bbox=dict(boxstyle='round,pad=0.12', fc=color, ec='none'))
        left = left + share[state]
    ax.set_yticks(range(len(table)), [f'{NAMES[m]} ({n})' for m, n in table.sum(axis=1).items()])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Problems (%)')
    fig.legend(loc='upper center', ncol=2, bbox_to_anchor=(0.55, 0.0))
    return fig


def cpu_figure(methods, full):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for m in ['search', *CURVES]:
        t = count(methods[methods['method'] == m], ['fraction'])
        n = (full['method'] == m).sum()
        color, marker, line = CURVES.get(m, (BLUE, '*', 'none'))
        for ax, y in zip(axes, (t['wrong'] + t['abstains, wrong'], t['right'])):
            ax.plot(t.index, 100 * y / n, color=color, marker=marker, ls=line, mec='white', mew=0.8,
                    ms=11 if m == 'search' else 6, label=NAMES[m], zorder=3)
    for ax, label, text in zip(axes, ('Failures (%)', 'Right answers (%)'),
                               ('(a) Less is better', '(b) More is better')):
        ax.set_xscale('log', base=2)
        ax.set_xticks(FRACTIONS, ['1/8', '1/4', '1/2', '1'])
        ax.minorticks_off()
        ax.set(xlabel='Share of the sampling CPU', ylabel=label, title=text, ylim=(-4, 104))
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    return fig


def risk_figure(full):
    """Share of wrong answers when the problems are accepted from the lowest R-hat to the highest;
    the markers are the rules of the paper."""
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for m in ('direct', 'gibbs', 'gibby', 'search'):
        t = full[full['method'] == m]
        color, marker, line = CURVES.get(m, (BLUE, '*', 'none'))
        if m != 'search':
            wrong = (t.fillna({'rhat': np.inf}).sort_values('rhat', kind='stable')['error'] > 0.05).cumsum()
            n = np.arange(1, len(t) + 1)
            ax.plot(100 * n / len(t), 100 * wrong / n, color=color, ls=line, lw=1.6)
        given = t[t['answers']]
        ax.plot(100 * len(given) / len(t), 100 * (given['error'] > 0.05).mean(), color=color,
                marker=marker, ls=line, ms=12 if m == 'search' else 7, mec='white', mew=0.8,
                label=NAMES[m], zorder=4, clip_on=False)
    ax.set(xlim=(50, 100.5), ylim=(-0.3, 10), xlabel='Problems in which the answer is accepted (%)',
           ylabel='Wrong, of those (%)')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('folder', nargs='?', default=RESULTS)
    parser.add_argument('--out', type=Path, default=Path('figures'))
    cli = parser.parse_args()
    methods, _ = load(cli.folder)
    methods = methods[(methods['group'] != 'constructed') & (methods['run'] == 0)]
    full = methods[methods['fraction'] == 1]
    cli.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, fig in (('states', states_figure(full)), ('cpu', cpu_figure(methods, full)),
                          ('risk', risk_figure(full))):
            for ending in ('pdf', 'png'):
                fig.savefig(cli.out / f'{name}.{ending}', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
