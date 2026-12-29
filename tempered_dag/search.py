"""Tempered search: many short chains look for the zones of the posterior, tempered chains start
from the best ones, and the answer is their average, or the zones mixed by weight, or none."""
import os
import time

import numpy as np

from tempered_dag.answer import Answer
from tempered_dag.decision import (average_signals, halves, new_zone_probability, warnings,
                                   weighted_signals)
from tempered_dag.gibbs import geometric_betas, tempered_gibbs
from tempered_dag.graphs import edge_probabilities
from tempered_dag.kernel import Kernel
from tempered_dag.weights import ZoneWeights
from tempered_dag.zones import Maxima, best_of_each, competing_zones

SHORT_CHAINS = 500
SHORT_STEPS = 20_000
MARGIN = 20.          # nats: a zone competes if its best maximum is this close to the best one
MAX_ZONES = 10
CHAINS_PER_ZONE = 4
REPLICAS = 8


def tempered_search(sets, steps=1_000_000, seed=0, samples_per_chain=1000, threads=None):
    """1. Search: SHORT_CHAINS short chains of Gibbs from random graphs, and from the last graph of
    each one, up to a local maximum. The maxima are grouped in zones.
    2. Start: in each zone that competes, up to CHAINS_PER_ZONE tempered chains of `steps` steps,
    from the maxima of the short chains that found it.
    3. Answer: the average of the chains if its signals are fine; if not, the zones mixed by
    weight if theirs are; if not, it abstains, and `estimate` is the last thing it tried: the
    weighted zones."""
    threads = threads or os.cpu_count()
    kernel = Kernel(sets)
    maxima = Maxima(sets, kernel)
    cpu = {'parent sets': sets.cpu_time_s}

    short = tempered_gibbs(sets, [SHORT_STEPS], [[seed, 0, c] for c in range(SHORT_CHAINS)],
                           start='order', max_samples=10, threads=threads)
    cpu['short chains'] = sum(run[-1]['cpu_time_s'] for run in short)
    begin = time.process_time()
    found = [maxima.of(run[-1]['samples'][-1]) for run in short]
    maxima.label_new()
    zone_of_short = [maxima.zones[k] for k in found]
    best = best_of_each(maxima.zones, maxima.scores)
    competing = competing_zones(best, MARGIN)
    cpu['climbing'] = time.process_time() - begin

    starts = []      # (zone, short chain)
    for zone in competing[:MAX_ZONES]:
        mine = [c for c, z in enumerate(zone_of_short) if z == zone]
        mine.sort(key=lambda c: -maxima.scores[found[c]])
        starts += [(zone, c) for c in mine[:CHAINS_PER_ZONE]]
    start_zones = [zone for zone, _ in starts]
    long = tempered_gibbs(sets, [steps], [[seed, 2, c] for _, c in starts], geometric_betas(REPLICAS),
                          start=np.array([maxima.graphs[found[c]] for _, c in starts], dtype=np.int64),
                          max_samples=samples_per_chain, threads=threads)
    samples = [run[-1]['samples'] for run in long]
    cpu['long chains'] = sum(run[-1]['cpu_time_s'] for run in long)

    begin = time.process_time()
    probs = np.array([edge_probabilities(s, sets.allowed) for s in samples])
    about_search = new_zone_probability(zone_of_short), max(0, len(competing) - MAX_ZONES)
    signals = {'average': average_signals(probs, start_zones, *about_search)}
    peaks = [[maxima.of(g) for g in s] for s in samples]
    maxima.label_new()
    everyone = list(range(len(samples)))
    weights = ZoneWeights(sets, kernel, maxima, samples, peaks, [everyone, *halves(start_zones)],
                          threads)
    weighted, zone_weights = weights.mixture(everyone)
    signals['weighted'] = weighted_signals(weights, start_zones, *about_search)
    cpu['weighing and deciding'] = time.process_time() - begin

    source, estimate = 'average', probs.mean(axis=0)
    problems = {name: warnings(s) for name, s in signals.items()}
    reasons = []
    if problems['average'] and weighted is not None:
        source, estimate = 'weighted', weighted
    if problems['average'] and (weighted is None or problems['weighted']):
        reasons = [f'{name}: {w}' for name, ws in problems.items() for w in ws]
    details = {'zones_found': len(best), 'zone_of_each_short_chain': zone_of_short,
               'best_maximum_of_each_zone': best, 'start_zones': start_zones,
               'zone_weights': zone_weights, 'weighted_estimate': weighted}
    return Answer('tempered search', estimate, reasons, signals, sets.names, source, samples,
                  list(probs), cpu, details)
