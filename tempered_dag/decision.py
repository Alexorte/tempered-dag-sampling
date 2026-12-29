"""When the search method answers: the signals and their thresholds. They were fixed on tuning
data before the evaluation of the paper."""
from collections import Counter

import numpy as np

RESAMPLES = 200
LEVEL = 0.90
THRESHOLDS = {
    'halves': 0.05,           # largest difference between two halves of the chains, in any edge
    'interval': 0.10,         # widest 90 % interval of an edge, resampling chains
    'held_out': 1.0,          # nats: error when predicting the classes left out of the equations
    'below_bound': 0,         # zones with an impossible weight
    'new_zone': 0.10,         # Good-Turing: probability that another short chain finds a new zone
    'zones_left_out': 0,      # zones that compete but did not fit in the maximum
}
NAMES = {
    'halves': 'difference between halves', 'interval': 'width of the interval',
    'held_out': 'error in the held-out classes', 'below_bound': 'zones below their bound',
    'new_zone': 'probability of a new zone', 'zones_left_out': 'competing zones left out',
}


def halves(starts):
    """Two halves of the chains, alternating within each starting zone."""
    seen, first, second = Counter(), [], []
    for c, zone in enumerate(starts):
        (first if seen[zone] % 2 == 0 else second).append(c)
        seen[zone] += 1
    return first, second


def new_zone_probability(zones):
    """Good and Turing: the fraction of the short chains whose zone no other chain found."""
    return sum(1 for n in Counter(zones).values() if n == 1) / len(zones)


def interval_width(values):
    """Per edge, the width of the LEVEL interval of the resampled values."""
    q = (1 - LEVEL) / 2
    return np.quantile(values, 1 - q, axis=0) - np.quantile(values, q, axis=0)


def warnings(signals):
    """Why not to answer: the signals over their threshold, or that could not be computed."""
    out = []
    for name, threshold in THRESHOLDS.items():
        if name not in signals:
            continue
        value = signals[name]
        if value is None:
            out.append(f'{NAMES[name]}: could not be computed')
        elif value > threshold:
            out.append(f'{NAMES[name]}: {value:.4g} (at most {threshold:g})')
    return out


def average_signals(probs, starts, new_zone, zones_left_out):
    """Of the plain average of the chains. If chains that started in different zones agree, they
    move between zones, and one that the search missed is as much within their reach as the
    others: then the two signals about the search do not count."""
    p = np.asarray(probs, dtype=float)
    first, second = halves(starts)
    several = len(set(starts)) > 1
    rng = np.random.default_rng(0)
    means = np.array([p[rng.integers(0, len(p), len(p))].mean(axis=0) for _ in range(RESAMPLES)])
    return {'halves': float(np.abs(p[first].mean(0) - p[second].mean(0)).max()) if second else None,
            'interval': float(interval_width(means).max()),
            'new_zone': 0. if several else new_zone,
            'zones_left_out': 0 if several else zones_left_out}


def weighted_signals(weights, starts, new_zone, zones_left_out):
    """Of the mixture of zones by weight (`weights`: a ZoneWeights)."""
    first, second = halves(starts)
    chains = first + second
    p1, p2 = weights.mixture(first)[0], weights.mixture(second)[0] if second else None
    rng = np.random.default_rng(0)
    resampled = []
    for _ in range(RESAMPLES):
        p, _ = weights.mixture([chains[k] for k in rng.integers(0, len(chains), len(chains))])
        if p is not None:
            resampled.append(p)
    return {'halves': None if p1 is None or p2 is None else float(np.abs(p1 - p2).max()),
            'interval': None if len(resampled) < 2 else float(interval_width(resampled).max()),
            'held_out': weights.held_out(chains), 'below_bound': weights.below_bound(chains),
            'new_zone': new_zone, 'zones_left_out': zones_left_out}
