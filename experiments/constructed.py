"""Problems built by hand to be hard, whose exact answer has a formula (appendix B of the paper).

There are no data: apart from having no parents, which scores 0, each variable has at most one
option, a set of parents with a prize. Any other set is forbidden. Two kinds:

- Trap: one variable against many. F (parents: every p; prize hF), `a` variables p (each one,
  its 5 g; hp), the g (F and e; hg) and e (no option). F, one p and one of its g cannot all have
  parents: that is a cycle. Two zones: the graphs where F has parents, and the rest. From the
  empty graph almost every move leads to the rest. With L = 5 log(1 + e^hg), they add up to
      rest: ((1 + e^hp) e^L)^a        F: e^hF (e^L + e^hp)^a.
- Control: both zones in sight. Two groups of 4 variables; each variable needs the 4 of the other
  group. The zone of the group with parents adds up to (1 + e^h)^4 - 1, plus the empty graph.

hF and hA are chosen so that their zone has the weight that is asked for. A name such as
trap_a3_mild_p50_b1_r0 is: a = 3, mild prizes, weight 50 %, 1 copy of the problem in separate
variables, order of the variables number 0. control_n20_p90_r1: leaving the zone B costs 20 nats."""
import itertools

import numpy as np

from tempered_dag import ParentSets

CHILDREN = 5                                          # g of each p
GROUP = 4                                             # variables of each group of a control
PRIZES = {'mild': (2., 25.), 'strong': (5., 40.)}     # hg, hp


def _log1p_exp(x):
    return float(np.logaddexp(0., x))


def _sigmoid(x):
    return float(np.exp(x - np.logaddexp(0., x)))


class Trap:
    def __init__(self, a, hg, hp, weight):
        self.a, self.hg, self.hp = a, hg, hp
        L = CHILDREN * _log1p_exp(hg)
        self.hF = float(np.log(weight / (1 - weight)) + a * (_log1p_exp(hp) + L)
                        - a * np.logaddexp(L, hp))
        self.size = 2 + a * (1 + CHILDREN)

    def children(self, i):
        first = 1 + self.a + CHILDREN * i
        return list(range(first, first + CHILDREN))

    def options(self):
        """For each variable, (parents, prize) or None."""
        out = [None] * self.size
        out[0] = [1 + i for i in range(self.a)], self.hF
        for i in range(self.a):
            out[1 + i] = self.children(i), self.hp
            for g in self.children(i):
                out[g] = [0, self.size - 1], self.hg
        return out

    def weight(self, beta=1.):
        """Weight of the zone where F has parents, at a temperature."""
        L, hp = CHILDREN * _log1p_exp(beta * self.hg), beta * self.hp
        inside = beta * self.hF + self.a * np.logaddexp(L, hp)
        rest = self.a * (_log1p_exp(hp) + L)
        return float(np.exp(inside - np.logaddexp(inside, rest)))

    def probabilities(self):
        """P(the variable has its parents)."""
        w, out = self.weight(), np.zeros(self.size)
        p_with_F = _sigmoid(self.hp - CHILDREN * _log1p_exp(self.hg))
        out[0] = w
        for i in range(self.a):
            out[1 + i] = (1 - w) * _sigmoid(self.hp) + w * p_with_F
            out[self.children(i)] = _sigmoid(self.hg) * ((1 - w) + w * (1. - p_with_F))
        return out

    def barriers(self):
        """Nats to go down, moving one variable at a time, to leave the zone of F and to enter."""
        return self.hF, self.a * CHILDREN * self.hg


class Control:
    size = 2 * GROUP

    def __init__(self, barrier, weight):
        self.hB = barrier / GROUP
        log_A = np.log(weight / (1 - weight)) + GROUP * _log1p_exp(self.hB)
        self.hA = float(np.log(np.expm1(np.logaddexp(0., log_A) / GROUP)))

    def options(self):
        A, B = list(range(GROUP)), list(range(GROUP, 2 * GROUP))
        return [(B, self.hA)] * GROUP + [(A, self.hB)] * GROUP

    def probabilities(self):
        def log_zone(h):
            x = GROUP * _log1p_exp(h)
            return x + np.log(-np.expm1(-x))
        logs = np.array([log_zone(self.hA), log_zone(self.hB), 0.])
        zones = np.exp(logs - np.logaddexp.reduce(logs))
        inside = [_sigmoid(h) / -np.expm1(-GROUP * _log1p_exp(h)) for h in (self.hA, self.hB)]
        return np.repeat(zones[:2] * inside, GROUP)


class Problem:
    """Copies of a block, in shuffled variables. `sets` is what the samplers need, and `exact`
    the edge probabilities."""

    def __init__(self, blocks, order):
        d = sum(b.size for b in blocks)
        columns = np.random.default_rng([25, 12, order]).permutation(d).tolist()
        self.blocks, self.exact, self.lists, at = blocks, np.zeros((d, d)), [None] * d, 0
        for b in blocks:
            mine, at = columns[at:at + b.size], at + b.size
            for x, option, p in zip(mine, b.options(), b.probabilities()):
                self.lists[x] = [0], [0.]
                if option is not None:
                    parents = [mine[u] for u in option[0]]
                    self.lists[x] = [0, sum(1 << u for u in parents)], [0., option[1]]
                    self.exact[parents, x] = p

    def sets(self):
        return ParentSets.from_lists(self.lists)


def problems():
    """{name: function that builds it}: the 32 traps and the 16 controls."""
    out = {}
    for a, prize, p, k, r in itertools.product((2, 3), PRIZES, (50, 90), (1, 3), (0, 1)):
        out[f'trap_a{a}_{prize}_p{p}_b{k}_r{r}'] = \
            lambda a=a, prize=prize, p=p, k=k, r=r: Problem([Trap(a, *PRIZES[prize], p / 100)] * k, r)
    for n, p, r in itertools.product((5, 10, 20, 80), (50, 90), (0, 1)):
        out[f'control_n{n}_p{p}_r{r}'] = lambda n=n, p=p, r=r: Problem([Control(n, p / 100)], r)
    return out
