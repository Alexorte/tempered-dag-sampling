# Tempered DAG sampling

Edge probabilities of discrete Bayesian networks, from data, **that say when they cannot be
trusted**. This is the code of the paper *When can we trust posterior edge probabilities? Exact benchmarks
for Bayesian network sampling* (in preparation).

A sampler of graphs always returns numbers, also when its chains have missed part of the posterior.
The two methods here return the probabilities together with a decision: they answer, or they abstain.

- **Tempered direct** (`tempered_direct`): 20 chains of Gibbs over DAGs with parallel tempering, from
  the empty graph. It answers if R-hat < 1.01 and the effective sample size is above 400.
- **Tempered search** (`tempered_search`): 500 short chains first look for the regions of high
  probability ("zones"); then long tempered chains start from the best ones. It answers with the
  average of the chains if its checks pass; if not, with an estimate that weighs the zones, if six
  other checks pass; if not, it abstains.

In the 270 problems of the evaluation (6 networks of 8 to 56 variables; 100, 1000 and 4000 cases), with
an answer counted as wrong if some edge probability is off by more than 0.05:

| Method | Answers | Wrong answers |
|---|---:|---:|
| Tempered search | 263 | 0 |
| Tempered direct | 245 | 0 |
| Gibbs, without tempering | 216 | 0 |
| Gibby | 231 | 1 |
| BiDAG | 32 | 2 |

Zero wrong answers out of 263 is not a guarantee: the 95 % interval of the rate goes up to 1.4 %.
And both methods can be fooled: in problems built to hide a zone of high probability (*traps*), made stronger
and stronger, tempered search starts to give wrong answers when the prizes of the trap are doubled, and tempered
direct when they are multiplied by 8 (not up to 6).

## Install

Linux, Python 3.10 or later and `gcc`: the C code is compiled the first time it is used.

```bash
git clone https://github.com/aortegaredondo/tempered-dag-sampling.git && cd tempered-dag-sampling
pip install -e .                       # the two methods
pip install -r requirements.txt        # the versions of the paper, for the experiments and tests
```

## Use

```python
import pandas as pd
from tempered_dag import ParentSets, tempered_direct, tempered_search

data = pd.read_csv('data.csv', dtype=str)                 # discrete columns, no missing values
states = {'smoke': ['no', 'yes'], ...}                    # all the states, also those not observed
sets = ParentSets.from_data(data, states)                 # BDeu scores, at most 5 parents
answer = tempered_direct(sets)                            # or tempered_search(sets)

print(answer)
if answer.trusted:
    print(answer.edges(at_least=0.5))     # table: from, to, probability
else:
    print(answer.warnings)                # why not; answer.estimate has the numbers anyway
```

`python examples/asia.py` runs a complete example. `ParentSets.from_data` also takes `allowed`, a
matrix with the edges that may exist, and `ParentSets.from_lists` takes the scores of any other
decomposable score.

Limits: 63 variables, complete discrete data, and a uniform prior over DAGs.

## Repeat the paper

**Tables and figures**, from the results in `results/` (seconds, on any system):

```bash
python -m experiments.tables
python -m experiments.figures          # writes figures/
```

These are the results of the evaluation and of the constructed problems. The experiments used while
the methods were being designed (in an appendix of the paper) are not here.

**One problem of the evaluation**, from the data to the errors against the exact posterior:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.run asia_n100_s200 --methods search direct gibbs ais
python -m experiments.run alarm_n1000_s200 --group connected --methods search direct
```

The names are `<network>_n<cases>_s<seed>`, or those of `experiments/constructed.py`. The first
time, the network is downloaded from the bnlearn repository to `data/networks/`; the data are generated
on the spot. Both are checked against the checksums in `results/`. To prepare
everything in advance, for example if the machine of the experiments has no Internet access:
`python -m experiments.datasets`. The budget of every method is the
CPU time that tempered search spends, so the numbers of steps, and with them the errors, change a
little from one machine to another; tempered search does not depend on the time. It takes from minutes
of 4 cores (Asia) to hours (Hailfinder and Alarm).

`--paper-budget` takes the budget from `results/search.csv` instead of running tempered search, and
`--times 16` multiplies it, to see what the other methods do with more CPU.

**The stronger traps**, done after the evaluation: a trap with a = 3, prizes 8 times larger and a hidden zone
that weighs 50 %:

```bash
python -m experiments.stronger_traps 3 8 50 --methods search direct gibbs --runs 10
```

`results/stronger_traps.csv` also has runs of Gibby, but they are not a fair comparison and the paper does not
use them: of its three moves, in a trap the first can never change the graph, and the second, which reverses
an edge, makes the program crash and is turned off.

The two external methods are not included:

- **Gibby** (<https://github.com/sums-of-products/gibby>, GPL-3.0):
  `g++ -std=c++17 -march=native -O3 -o gibby gibby.cpp`, and `export GIBBY=/path/to/gibby`.
  The paper used commit `4aae8cefb7c9ca3f8ddbf0ed18bd9198beb9aa80` (2 June 2026) and g++ 13.4; it does not compile with
  g++ 8.5 or 15.3.
- **BiDAG** 2.1.4 (CRAN): see `experiments/bidag-environment.yml`, and `export RSCRIPT=/path/to/Rscript`.

## Tests

```bash
pytest                 # half a minute: the C code against slow versions, and against every DAG of 4 variables
pytest -m slow         # a minute or two: repeats a result of the paper
```

## What is where

| Folder | Content |
|---|---|
| `tempered_dag/` | The two methods. `csrc/` has the sampler and the transition kernel in C |
| `experiments/` | Data, exact posterior, constructed problems, the other methods, tables and figures |
| `results/` | Results of the paper: one row per problem (`search.csv`) and per problem, method and share of the CPU (`methods.csv`); the stronger traps, one row per run (`stronger_traps.csv`) |
| `examples/`, `tests/` | An example and the tests |

## Licence and sources

The code is under the MIT licence. It started from
[jax-dag-gflownet](https://github.com/tristandeleu/jax-dag-gflownet) (© 2022 Tristan Deleu, MIT).

The six networks belong to their authors and are not included: they are downloaded from the
[Bayesian Network Repository](https://www.bnlearn.com/bnrepository/) of Marco Scutari.
