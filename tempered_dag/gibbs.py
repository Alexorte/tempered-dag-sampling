"""Gibbs sampling of the parent sets, one node at a time or in blocks, with parallel tempering."""
import ctypes

import numpy as np

from tempered_dag.native import generator_states, sampler

BLOCK_PROB = 0.1        # one step out of ten moves a block ...
MAX_BLOCK = 4           # ... of up to 4 neighbouring nodes
NEIGHBOUR = 0.01        # neighbours: P(u is a parent of v), or the other way round, at least this
STARTS = {'empty': 0, 'order': 1}


def geometric_betas(replicas, last=0.1):
    """Exponents of the replicas, from 1 to `last` in geometric progression."""
    if replicas == 1:
        return [1.]
    return [float(last ** (m / (replicas - 1))) for m in range(replicas)]


def spread(indices, n):
    """At most `n` of `indices`, evenly spread."""
    indices = np.asarray(indices)
    return indices[np.unique(np.linspace(0, len(indices) - 1, min(n, len(indices))).astype(int))]


def _neighbours(sets):
    member = sets.membership()
    close = (member >= NEIGHBOUR) | (member.T >= NEIGHBOUR)
    np.fill_diagonal(close, False)
    lists = [np.flatnonzero(close[:, v]) for v in range(sets.num_variables)]
    offsets = np.cumsum([0] + [len(x) for x in lists]).astype(np.int64)
    return offsets, np.concatenate(lists + [np.zeros(1, dtype=int)]).astype(np.int32)


def _is_acyclic(parents):
    left = set(range(len(parents)))
    while left:
        free = {v for v in left if not any(int(parents[v]) >> u & 1 for u in left)}
        if not free:
            return False
        left -= free
    return True


def tempered_gibbs(sets, checkpoints, seeds, betas=(1.,), start='empty', max_samples=1000,
                   threads=None):
    """One chain per seed, in parallel. Each step moves every replica once and proposes one swap
    between two neighbouring replicas; replica m follows the posterior to the power betas[m],
    and only the graphs of the first one (beta = 1) are used.

    `checkpoints`: numbers of steps at which to look at the chains. `start`: 'empty', 'order' (a
    random graph: a random order of the nodes and, in it, parents drawn from their scores), or an
    array with the starting graph of each chain.

    Returns, for each chain, a list with one dict per checkpoint: `step`; `samples` and
    `sample_scores`, at most `max_samples` graphs (parent masks) of the second half of the chain
    so far; `edge_probs`, the mean of P(u -> v | rest of the graph) in that half;
    `swap_acceptance`; and `cpu_time_s`, that of the chain, without the lists."""
    if betas[0] != 1.:
        raise ValueError('The first replica must have beta = 1')
    d = sets.num_variables
    start_masks = None
    if isinstance(start, str):
        start_mode = STARTS[start]
    else:
        start_mode, start_masks = 2, np.ascontiguousarray(start, dtype=np.int64)
        if start_masks.shape != (len(seeds), d) or not all(map(_is_acyclic, start_masks)):
            raise ValueError(f'start: {len(seeds)} acyclic graphs of {d} nodes are needed')
    checkpoints = sorted(int(c) for c in checkpoints)
    last = checkpoints[-1]
    thin = max(1, last // (2 * max_samples))
    if any(c // thin - (c // 2) // thin < 1 for c in checkpoints):
        raise ValueError('Some checkpoint would have no graphs: raise max_samples')
    marks = sorted(set(checkpoints) | {c // 2 for c in checkpoints} - {0})
    offsets, neighbours = _neighbours(sets)
    chains, n, replicas, capacity = len(seeds), len(marks), len(betas), last // thin + 1
    pairs = max(replicas - 1, 1)

    counts = np.zeros((chains, n, d, d), dtype=np.int64)
    rb_sums, rb_counts, cpu = np.zeros((chains, n, d, d)), np.zeros((chains, n, d)), np.zeros((chains, n))
    tried, done = np.zeros((chains, n, pairs)), np.zeros((chains, n, pairs))
    steps = np.zeros((chains, capacity), dtype=np.int64)
    masks = np.zeros((chains, capacity, d), dtype=np.int64)
    scores, stored = np.zeros((chains, capacity)), np.zeros(chains, dtype=np.int64)
    status = sampler().tds_gibbs(
        sets.handle, chains, int(threads or chains), last, n, np.array(marks, dtype=np.int64), thin,
        replicas, np.array(betas, dtype=np.float64), BLOCK_PROB, MAX_BLOCK, offsets, neighbours,
        start_mode,
        None if start_masks is None else start_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        *generator_states(seeds), counts, rb_sums, rb_counts, cpu, tried, done, capacity, steps,
        masks, scores, stored)
    if status & 2:
        raise ValueError('start: a parent set is not in the lists')
    if status:
        raise MemoryError('tds_gibbs')

    out = []
    zero = np.zeros((d, d), dtype=np.int64), np.zeros((d, d)), np.zeros(d)
    for c in range(chains):
        at = {0: zero, **{s: (counts[c, i], rb_sums[c, i], rb_counts[c, i]) for i, s in enumerate(marks)}}
        my_steps, results = steps[c, :stored[c]], []
        for i, step in enumerate(marks):
            if step not in checkpoints:
                continue
            half = step // 2
            count, rb_sum, moves = (now - before for now, before in zip(at[step], at[half]))
            # A node that never moved on its own in that half: how often each edge was there
            edge_probs = np.where(moves == 0, count / (step - half), rb_sum / np.maximum(moves, 1))
            window = np.flatnonzero((my_steps > half) & (my_steps <= step))
            if len(window) > max_samples:
                window = window[np.linspace(0, len(window) - 1, max_samples).astype(int)]
            results.append({
                'step': step, 'samples': masks[c, window], 'sample_scores': scores[c, window],
                'edge_probs': edge_probs, 'cpu_time_s': float(cpu[c, i]),
                'swap_acceptance': (done[c, i] / np.maximum(tried[c, i], 1)).tolist()})
        out.append(results)
    return out
