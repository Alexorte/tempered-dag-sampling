"""The weight of each zone: how much posterior probability it has.

For a target set S inside a zone, Chib's identity gives

    P(S) = mean over the graphs G of the posterior of P(one sweep of Gibbs takes G to S).

Splitting the mean by zones gives one linear equation per zone z, with S_z the equivalence class
of its best maximum:

    exp(b_z) = sum over the zones y of Z_y M_zy,

with b_z the log of the summed scores of S_z, Z_y the (unnormalized) weight of zone y and M_zy the
mean, over the graphs of y, of the probability of landing in S_z."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import nnls

from tempered_dag.gibbs import spread
from tempered_dag.graphs import edge_probabilities
from tempered_dag.kernel import graph_class, log_sum_exp

CUT = 1.                # nats: a chain further below the best one only saw part of the zone
MIN_GRAPHS_CUT = 50     # the best one is measured among the chains with these graphs in the zone
MIN_GRAPHS_ZONE = 25    # a zone is weighed if some chain has at least these graphs in it
GRAPHS_PER_CHAIN = 200  # of each chain and zone, for the log Z of that chain
SHARED_GRAPHS = 100     # of each chain and zone, for the equations
CLASSES = 4             # targets per zone: one for the equations, the others to test them


def _enough_graphs(counts, chains):
    """Zones where some chain of `chains` has at least MIN_GRAPHS_ZONE graphs or, if there are
    none, those with the most graphs in one chain. `counts[c]`: {zone: graphs}."""
    most = {}
    for c in set(chains):
        for z, n in counts[c].items():
            most[z] = max(most.get(z, 0), n)
    if not most:
        return set()
    least = min(MIN_GRAPHS_ZONE, max(most.values()))
    return {z for z, n in most.items() if n >= least}


def solve_flow(b, log_m):
    """{zone: log Z} from the equations, in the scale where the diagonal is 1. A zone whose weight
    comes out negative or zero has no weight of its own: it is removed with its equation, the rest
    is solved again, and it gets -inf. If there is no unique solution, each zone is weighed on its
    own (Chib's estimate). NaN if the matrix is not finite."""
    zones = list(b)
    if not zones:
        return {}
    diagonal = np.array([b[z] - log_m[z, z] for z in zones], dtype=float)
    if len(zones) == 1 or not np.all(np.isfinite(diagonal)):
        return {z: float(v) for z, v in zip(zones, diagonal)}
    a = np.array([[1. if z == y else np.exp(log_m[z, y] - b[z] + diagonal[j])
                   for j, y in enumerate(zones)] for z in zones])
    if not np.all(np.isfinite(a)):
        return {z: np.nan for z in zones}
    w, active = np.zeros(len(zones)), list(range(len(zones)))
    while True:
        try:
            x = np.linalg.solve(a[np.ix_(active, active)], np.ones(len(active)))
        except np.linalg.LinAlgError:
            return {z: float(v) for z, v in zip(zones, diagonal)}
        if np.all(x > 0):
            w[active] = x
            break
        active.pop(int(np.argmin(x)))
    return {z: float(v + np.log(x)) if x > 0 else -np.inf for z, v, x in zip(zones, diagonal, w)}


class ZoneWeights:
    """Everything that weighing needs from a group of chains; then `mixture(chains)` answers for
    any subset of them, or for a resample with repetitions.

    `samples[c]`: the graphs of chain c; `peaks[c]`: the number in `maxima` of the maximum of each
    graph; `groups`: the subsets of chains that will be asked for on their own."""

    def __init__(self, sets, kernel, maxima, samples, peaks, groups, threads):
        zones = [np.array([maxima.zones[k] for k in p]) for p in peaks]
        counts = [dict(zip(*(x.tolist() for x in np.unique(z, return_counts=True)))) for z in zones]
        keep = set().union(*(_enough_graphs(counts, g) for g in groups if len(g)))
        chains = range(len(samples))
        self.weighed = [sorted(keep & set(counts[c])) for c in chains]
        self.counts = [{z: counts[c][z] for z in self.weighed[c]} for c in chains]
        self.probs = [{z: edge_probabilities(samples[c][zones[c] == z], sets.allowed)
                       for z in self.weighed[c]} for c in chains]
        self.cpu_time_s = 0.
        classes = {}

        def class_of(k):
            if k not in classes:
                classes[k] = graph_class(sets, maxima.graphs[k])
            return classes[k]

        start = time.process_time()
        # The log Z of each chain in each zone, with the best maximum of its own graphs as target
        tasks, places = [], []
        for c in chains:
            for z in self.weighed[c]:
                chosen = spread(np.flatnonzero(zones[c] == z), GRAPHS_PER_CHAIN)
                # If scores tie, the first one of the set, as in the experiments of the paper
                best = min({peaks[c][j] for j in chosen}, key=lambda k: -maxima.scores[k])
                tasks.append((samples[c][chosen], class_of(best)))
                places.append((c, z, class_of(best).log_score))
        # The equations: from every zone to the best classes of each zone, among all the chains
        self.zones = sorted({z for w in self.weighed for z in w})
        pairs = self._pairs(chains)
        self.log_scores, self.best_score, blocks = {}, {}, []
        for z in self.zones:
            targets = sorted({k for c in chains for k, y in zip(peaks[c], zones[c]) if y == z},
                             key=lambda k: (-maxima.scores[k], k))
            self.best_score[z] = float(maxima.scores[targets[0]])
            targets = [class_of(k) for k in targets[:CLASSES]]
            self.log_scores[z] = [t.log_score for t in targets]
            for y in self.zones:
                if y != z and (z, y) not in pairs:
                    continue
                chosen = [spread(np.flatnonzero(zones[c] == y), SHARED_GRAPHS) for c in chains]
                graphs = np.concatenate([samples[c][chosen[c]] for c in chains])
                origin = np.repeat(np.arange(len(samples)), [len(x) for x in chosen])
                blocks.append((z, y, origin, len(targets)))
                tasks += [(graphs, t) for t in targets]
        with ThreadPoolExecutor(threads) as pool:
            results = list(pool.map(lambda task: kernel.class_probabilities(*task), tasks))
        self.log_z_of_chain = [{} for _ in chains]
        for (c, z, log_score), v in zip(places, results):
            self.log_z_of_chain[c][z] = float(log_score - (log_sum_exp(v) - np.log(len(v))))
        # flow[z, y]: (chain of each graph of y, matrix [graph, class of z])
        self.flow, at = {}, len(places)
        for z, y, origin, n in blocks:
            self.flow[z, y] = origin, np.stack(results[at:at + n], axis=1)
            at += n
        self.cpu_time_s = time.process_time() - start

    def _pairs(self, chains, weighed=None):
        """(z, y): some chain goes through both. Between the others nothing is assumed to flow."""
        weighed = self.weighed if weighed is None else weighed
        return {(z, y) for c in set(chains) for z in weighed[c] for y in weighed[c] if y != z}

    def _weighed_by(self, chains):
        """{chain: zones}, with only the zones where these chains have enough graphs."""
        keep = _enough_graphs(self.counts, chains)
        return {c: [z for z in self.weighed[c] if z in keep] for c in set(chains)}

    def _mean_flow(self, z, y, k, times):
        """Log of the mean probability of landing in the class k of z from the graphs of y,
        counting each chain `times[chain]` times. NaN if there are no graphs."""
        origin, m = self.flow[z, y]
        w = times[origin]
        inside = w > 0
        if not inside.any():
            return np.nan
        v, w = m[inside, k], w[inside]
        if np.all(w == 1.):
            return float(log_sum_exp(v) - np.log(len(v)))
        return float(log_sum_exp(v + np.log(w)) - np.log(w.sum()))

    def _equations(self, chains, rows=lambda classes: classes[:1]):
        """(zones, rows [(zone, class)], log score of each row, log M[row, zone])."""
        weighed = self._weighed_by(chains)
        zones = sorted({z for w in weighed.values() for z in w})
        pairs = self._pairs(weighed, weighed)
        times = np.bincount(np.asarray(chains, dtype=int), minlength=len(self.weighed)).astype(float)
        out = [(z, k) for z in zones for k in rows(range(len(self.log_scores[z])))]
        log_m = np.full((len(out), len(zones)), -np.inf)
        for r, (z, k) in enumerate(out):
            for j, y in enumerate(zones):
                if y == z or (z, y) in pairs:
                    log_m[r, j] = self._mean_flow(z, y, k, times)
        return zones, out, np.array([self.log_scores[z][k] for z, k in out], dtype=float), log_m

    def log_z(self, chains):
        """{zone: log Z} with the graphs of these chains."""
        zones, _, log_s, log_m = self._equations(chains)
        return solve_flow(dict(zip(zones, log_s)), {(z, y): log_m[i, j] for i, z in enumerate(zones)
                                                    for j, y in enumerate(zones)})

    def mixture(self, chains):
        """(edge probabilities, {zone: weight}): in each zone, the graphs of the chains within CUT
        of the best log Z (those that went all over it), and the zones weighed by their log Z.
        (None, {}) if some log Z cannot be computed."""
        log_z = self.log_z(chains)
        weighed = self._weighed_by(chains)
        zones = [z for z, v in log_z.items() if v != -np.inf]
        values = np.array([log_z[z] for z in zones])
        if not len(zones) or not np.all(np.isfinite(values)):
            return None, {}
        probs = []
        for z in zones:
            inside = [c for c in chains if z in weighed[c]]
            v = np.array([self.log_z_of_chain[c][z] for c in inside])
            n = np.array([self.counts[c][z] for c in inside], dtype=float)
            if np.all(np.isfinite(v)):
                big = n >= MIN_GRAPHS_CUT
                near = v >= (v[big].max() if big.any() else v.max()) - CUT
                inside, n = [c for c, ok in zip(inside, near) if ok], n[near]
            probs.append(sum(k * self.probs[c][z] for k, c in zip(n, inside)) / n.sum())
        w = np.exp(values - values.max())
        w /= w.sum()
        return sum(x * p for x, p in zip(w, probs)), dict(zip(zones, map(float, w)))

    def _scale(self, zones, rows, log_s, log_m):
        """Chib's scale: d_y = log(summed score of the classes of y) - log(what reaches them from
        y), and A[r, y] = exp(log M[r, y] - log S_r + d_y). (None, None) if not finite."""
        d = np.empty(len(zones))
        for j, y in enumerate(zones):
            own = [r for r, (z, _) in enumerate(rows) if z == y]
            d[j] = log_sum_exp(log_s[own]) - log_sum_exp(log_m[own, j])
        if not np.all(np.isfinite(d)) or np.any(np.isnan(log_m)):
            return None, None
        with np.errstate(over='ignore', invalid='ignore'):
            a = np.exp(log_m - log_s[:, None] + d[None, :])
        return (d, a) if np.all(np.isfinite(a)) else (None, None)

    def held_out(self, chains):
        """The test of the equations: solved with the first class of each zone (non-negative least
        squares), the largest error, in nats, when predicting the summed score of the other
        classes. 0 if there is one zone and no other class; None if it cannot be computed."""
        zones, rows, log_s, log_m = self._equations(chains, rows=lambda classes: classes)
        out = None
        first = [r for r, (_, k) in enumerate(rows) if k == 0]
        others = [r for r, (_, k) in enumerate(rows) if k != 0]
        if zones and others and self._scale(zones, rows, log_s, log_m)[1] is not None:
            d, a = self._scale(zones, [rows[r] for r in first], log_s[first], log_m[first])
            if a is not None:
                w, _ = nnls(a, np.ones(len(a)))
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    predicted = np.log(np.exp(log_m[others] - log_s[others][:, None] + d) @ w)
                if np.isfinite(predicted).all():
                    out = float(np.max(np.abs(predicted)))
        return 0. if out is None and len(zones) == 1 else out

    def below_bound(self, chains):
        """Number of zones with a log Z below the score of one of their own graphs, which is
        impossible: the estimate is wrong. None if it cannot be computed."""
        equations = self._equations(chains)
        if not equations[0] or self._scale(*equations)[1] is None:
            return None
        return sum(1 for z, v in self.log_z(chains).items()
                   if np.isfinite(v) and v < self.best_score[z] - 1e-9)
