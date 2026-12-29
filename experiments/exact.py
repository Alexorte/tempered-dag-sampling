"""Exact edge probabilities, with at most 5 parents, the BDeu score and a uniform prior.

Networks of up to 20 variables are solved whole. Larger ones are split in blocks of at most 20:
- separate: edges between blocks are forbidden, so each block is solved on its own;
- connected: the blocks are ordered, and a variable may also have as parents some variables of
  earlier blocks: its true neighbours there and the 2 that raise its score the most."""
import ctypes
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np

from tempered_dag import ParentSets
from tempered_dag.native import array, build
from tempered_dag.parent_sets import encode

MAX_PARENTS = 5
MAX_BLOCK = 20
EXTRA = 2
MAX_OUTSIDE = 16            # parents from outside per variable (as in exact.c)
# Numerical checks: agreement of two ways of computing log Z, digits lost in a subtraction, and
# growth of the terms of the edges
LOG_Z_TOLERANCE, MIN_MARGIN, MAX_EDGE_TERMS = 1e-9, 1e-6, 1e6


@lru_cache(maxsize=None)
def library():
    lib = ctypes.CDLL(str(build(Path(__file__).resolve().parent / 'csrc' / 'exact.c')))
    i32, f64 = array(np.int32), array(np.float64)
    lib.tdx_bdeu_table.argtypes = [i32, ctypes.c_int, ctypes.c_int, i32, ctypes.c_double,
                                   ctypes.c_int, f64]
    lib.tdx_edges.restype = ctypes.c_double
    lib.tdx_edges.argtypes = [ctypes.c_int, f64, ctypes.c_int, i32, f64, f64, f64, f64]
    return lib


def score_table(codes, levels, columns):
    """[v, mask]: BDeu score of each node with each set of parents, among some columns."""
    d = len(columns)
    table = np.empty((d, 1 << d))
    if library().tdx_bdeu_table(np.ascontiguousarray(codes[:, columns].T, dtype=np.int32),
                                len(codes), d, np.ascontiguousarray(levels[columns]), 1.,
                                MAX_PARENTS, table):
        raise MemoryError('tdx_bdeu_table')
    return table


def edge_posteriors(table, targets=(), outside=None):
    """(P, P of the outside parents) from a table [v, mask of inside parents]. If some parents
    come from outside, the table holds the sum over them, and for each outside parent j,
    `targets[j]` is its child and `outside[j]` the same sum with only the sets that have it."""
    d, n = len(table), len(targets)
    table = np.array(table, dtype=np.float64, order='C')
    outside = np.zeros((1, 1)) if not n else np.array(outside, dtype=np.float64, order='C')
    probs, outside_probs, checks = np.zeros((d, d)), np.zeros(max(n, 1)), np.zeros(4)
    log_z = library().tdx_edges(d, table, n, np.array(targets if n else [0], dtype=np.int32),
                                outside, probs, outside_probs, checks)
    if (not np.isfinite(log_z) or checks[0] > LOG_Z_TOLERANCE * max(1., abs(log_z))
            or checks[1] < MIN_MARGIN or checks[2] > MAX_EDGE_TERMS):
        raise FloatingPointError(f'The exact posterior does not add up: {log_z}, {checks}')
    return probs, outside_probs[:n]


def split(graph, largest=MAX_BLOCK):
    """The fewest blocks of at most `largest` variables, of similar size, cutting few edges of the
    graph: breadth-first order, and then the best swap of two variables while it helps."""
    near = graph | graph.T
    d = len(near)
    k = -(-d // largest)
    order, seen = [], set()
    for start in range(d):
        queue = [] if start in seen else [start]
        seen.add(start)
        while queue:
            x = queue.pop(0)
            order.append(x)
            for y in np.flatnonzero(near[x]).tolist():
                if y not in seen:
                    seen.add(y)
                    queue.append(y)
    block = np.empty(d, dtype=int)
    block[order] = np.repeat(np.arange(k), [d // k + (i < d % k) for i in range(k)])
    while k > 1:
        links = np.array([[np.sum(near[x] & (block == b)) for b in range(k)] for x in range(d)])
        best, swap = 0, None
        for x, y in itertools.combinations(range(d), 2):
            bx, by = block[x], block[y]
            if bx != by:
                gain = links[x, by] - links[x, bx] + links[y, bx] - links[y, by] - 2 * near[x, y]
                if gain > best:
                    best, swap = gain, (x, y)
        if swap is None:
            break
        block[list(swap)] = block[list(swap[::-1])]
    return [np.flatnonzero(block == b).tolist() for b in range(k)]


def order_blocks(graph, blocks):
    """The order of the blocks with the most true edges from a block to a later one."""
    def forward(order):
        place = {x: i for i, b in enumerate(order) for x in blocks[b]}
        return sum(place[u] < place[v] for u, v in np.argwhere(graph).tolist())
    return [blocks[b] for b in max(itertools.permutations(range(len(blocks))), key=forward)]


def outside_candidates(codes, levels, graph, blocks):
    """{v: allowed parents in earlier blocks}."""
    near, out, earlier = graph | graph.T, {}, []
    for block in blocks:
        for v in block if earlier else ():
            chosen = [u for u in earlier if near[u, v]]
            rest = [u for u in earlier if u not in chosen]
            gain = {}
            for u in rest:
                table = score_table(codes, levels, [u, v])
                gain[u] = table[1, 1] - table[1, 0]
            chosen += sorted(rest, key=lambda u: (-gain[u], u))[:EXTRA]
            if len(chosen) > MAX_OUTSIDE:
                raise ValueError(f'{v}: more than {MAX_OUTSIDE} parents from outside')
            out[v] = sorted(chosen)
        earlier += block
    return out


def _connected_tables(sets, block, outside):
    """What `edge_posteriors` needs from a block whose nodes `outside` can have outside parents."""
    size = 1 << len(block)
    table, targets, rows = np.full((len(block), size), -np.inf), [], []
    for i, v in enumerate(block):
        masks, scores = sets.lists[v]
        inside = np.zeros(len(masks), dtype=np.int64)
        for j, x in enumerate(block):
            inside |= (masks >> np.uint64(x) & np.uint64(1)).astype(np.int64) << j
        np.logaddexp.at(table[i], inside, scores)
        for u in outside.get(v, []):
            has = (masks >> np.uint64(u) & np.uint64(1)).astype(bool)
            row = np.full(size, -np.inf)
            np.logaddexp.at(row, inside[has], scores[has])
            targets.append(i)
            rows.append(row)
    return table, targets, rows


def exact_posterior(dataset, group, threads=4):
    """(P, allowed): P[u, v] = P(u -> v | data) and the matrix of allowed edges (None if they all
    are). `group`: 'separate' or 'connected'."""
    codes, levels = encode(dataset.data, dataset.states)
    blocks, outside = split(dataset.graph), {}
    if group == 'connected':
        blocks = order_blocks(dataset.graph, blocks)
        outside = outside_candidates(codes, levels, dataset.graph, blocks)
    d = codes.shape[1]
    allowed, P = np.zeros((d, d), dtype=bool), np.zeros((d, d))
    for block in blocks:
        allowed[np.ix_(block, block)] = True
    np.fill_diagonal(allowed, False)
    for v, parents in outside.items():
        allowed[parents, v] = True
    if group == 'connected':
        sets = ParentSets.from_data(dataset.data, dataset.states, MAX_PARENTS, allowed,
                                    prune=np.inf, threads=threads)
    for block in blocks:
        if group == 'connected':
            table, targets, rows = _connected_tables(sets, block, outside)
        else:
            table, targets, rows = score_table(codes, levels, block), [], None
        inside, from_outside = edge_posteriors(table, targets, rows)
        P[np.ix_(block, block)] = inside
        pairs = [(u, v) for v in block for u in outside.get(v, [])]
        for (u, v), p in zip(pairs, from_outside):
            P[u, v] = p
    return P, None if len(blocks) == 1 else allowed
