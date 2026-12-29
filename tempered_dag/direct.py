"""Tempered direct: chains from the empty graph, and their average if they agree."""
import numpy as np

from tempered_dag.answer import Answer
from tempered_dag.diagnostics import MAX_RHAT, MIN_ESS, convergence
from tempered_dag.gibbs import geometric_betas, tempered_gibbs
from tempered_dag.graphs import edge_frequencies_per_graph, edge_probabilities

CHAINS = 20
REPLICAS = 8


def summarize(samples, allowed=None):
    """(average of the chains, signals, warnings) of the graphs of each chain (the same number in
    all of them). It answers if R-hat < 1.01 and the effective sample size is over 400 in every
    edge that varies."""
    d = np.shape(samples[0])[1]
    edges = ~np.eye(d, dtype=bool)
    if allowed is not None:
        edges &= np.asarray(allowed, dtype=bool)
    x = np.stack([edge_frequencies_per_graph(s, allowed)[:, edges] for s in samples])
    signals = convergence(x)
    warnings = []
    if not signals['rhat'] < MAX_RHAT:
        warnings.append(f"R-hat {signals['rhat']:.3f} (must be below {MAX_RHAT})")
    if not signals['ess'] > MIN_ESS:
        warnings.append(f"effective sample size {signals['ess']:.0f} (must be over {MIN_ESS})")
    return edge_probabilities(np.concatenate(samples), allowed), signals, warnings


def tempered_direct(sets, steps=1_000_000, chains=CHAINS, replicas=REPLICAS, seed=0,
                    samples_per_chain=1000, threads=None):
    """`chains` independent chains of Gibbs with `replicas` tempered replicas, `steps` steps each,
    from the empty graph. The answer is the average of the second halves."""
    runs = tempered_gibbs(sets, [steps], [[seed, 1, c] for c in range(chains)],
                          geometric_betas(replicas), max_samples=samples_per_chain, threads=threads)
    samples = [run[-1]['samples'] for run in runs]
    estimate, signals, warnings = summarize(samples, sets.allowed)
    return Answer('tempered direct', estimate, warnings, signals, sets.names, samples=samples,
                  chain_probabilities=[edge_probabilities(s, sets.allowed) for s in samples],
                  cpu_time_s={'parent sets': sets.cpu_time_s,
                              'chains': sum(run[-1]['cpu_time_s'] for run in runs)})
