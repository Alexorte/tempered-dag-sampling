"""The other methods, each with the CPU that tempered search spent on the same problem.

Every function returns rows for the results table, one per checkpoint: 1/8, 1/4, 1/2 and all the
CPU. Each method is first run for a short while to know how many steps fit in its budget; that
calibration is not charged to it. The parent sets, which are the same for all, are charged at what
they cost the first time."""
import errno
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tempered_dag import ParentSets
from tempered_dag.direct import summarize
from tempered_dag.gibbs import geometric_betas, tempered_gibbs
from tempered_dag.graphs import edge_frequencies_per_graph
from tempered_dag.native import generator_states, sampler
from tempered_dag.parent_sets import encode

FRACTIONS = (1 / 8, 1 / 4, 1 / 2, 1)
MAX_PARENTS = 5
SAMPLES = 1000                          # graphs of each chain at each checkpoint
STORED = int(SAMPLES / FRACTIONS[0])    # stored in the last window, so that the first has SAMPLES
SEED = {'direct': 4000, 'gibbs': 4001, 'bidag': 4002, 'gibby': 4003, 'ais': 4004}
CALIBRATION_SEED = 7100
CALIBRATION = 0.05                      # of the budget, for the second calibration
REPLICAS = {'direct': 8, 'gibbs': 1}
CHAINS = {'direct': 20, 'gibbs': 20, 'bidag': 4, 'gibby': 4}
CALIBRATION_CHAINS = 4
SHORT = {'direct': 20_000, 'gibbs': 20_000, 'bidag': 40_000, 'gibby': 200}   # first calibration
BIDAG_FULL_SPACE = 14                   # variables up to which BiDAG can use every edge
BIDAG_EXTRA = (4, 6, 8, 10)             # larger space: extra parents per variable to try


class DoesNotFit(ValueError):
    """The fixed costs already take the whole budget."""


def worst_edge(estimate, exact, allowed=None):
    """The error of the paper: the largest difference in any (allowed) edge."""
    edges = ~np.eye(len(exact), dtype=bool)
    if allowed is not None:
        edges &= allowed
    return float(np.abs(estimate - exact)[edges].max())


def checkpoints(budget, cost, fixed=0., multiple=1):
    """Steps at each fraction of what is left of `budget` after `fixed`, at `cost` per step."""
    left = budget - fixed
    if left <= 0:
        raise DoesNotFit(f'Budget {budget:.0f} s, fixed costs {fixed:.0f} s')
    steps = [int(max(2, round(f * left / cost / multiple)) * multiple) for f in FRACTIONS]
    if len(set(steps)) < len(steps):
        raise ValueError(f'The budget is too small: repeated checkpoints {steps}')
    return steps


def thin(graphs, n):
    k = len(graphs)
    return graphs if k <= n else graphs[np.unique(np.linspace(0, k - 1, n).round().astype(int))]


def chain_row(windows, exact, allowed):
    """Error and diagnostics of the average of some chains (their windows of graphs)."""
    n = min(SAMPLES, *(len(w) for w in windows))
    samples = [thin(np.asarray(w), n) for w in windows]
    estimate, s, warnings = summarize(samples, allowed)
    edges = ~np.eye(len(exact), dtype=bool) if allowed is None else allowed
    x = np.stack([edge_frequencies_per_graph(g, allowed)[:, edges] for g in samples])
    halves = x[::2].mean((0, 1)) - x[1::2].mean((0, 1))
    return {'error': worst_edge(estimate, exact, allowed), 'answers': not warnings,
            'rhat': s['rhat'], 'ess': s['ess'], 'asdsf': s['asdsf'],
            'max_difference': s['max_difference'],
            'halves_difference': float(np.abs(halves).max())}


def gibbs(method, sets, exact, budget, run=0, threads=4):
    """'direct' (tempered direct) and 'gibbs' (the same without replicas)."""
    betas, chains = geometric_betas(REPLICAS[method]), CHAINS[method]

    def cost_per_step(steps, batch):
        runs = tempered_gibbs(sets, [steps // 2, steps],
                              [[CALIBRATION_SEED + batch, REPLICAS[method], c]
                               for c in range(CALIBRATION_CHAINS)], betas, max_samples=10,
                              threads=threads)
        return float(np.mean([(b['cpu_time_s'] - a['cpu_time_s']) / (b['step'] - a['step'])
                              for a, b in runs]))
    first = cost_per_step(SHORT[method], 0)
    longer = max(SHORT[method], 2 * round(CALIBRATION * (budget - sets.cpu_time_s)
                                          / (CALIBRATION_CHAINS * first) / 2))
    steps = checkpoints(budget, chains * cost_per_step(longer, 1), sets.cpu_time_s, multiple=1000)
    return gibbs_at(method, sets, exact, steps, run, threads)


def gibbs_at(method, sets, exact, steps, run=0, threads=4):
    """The same with the steps of each checkpoint already known: it repeats a run exactly."""
    seeds = [[SEED[method], c] + ([run] if run else []) for c in range(CHAINS[method])]
    runs = tempered_gibbs(sets, steps, seeds, geometric_betas(REPLICAS[method]),
                          max_samples=STORED, threads=threads)
    return [{'fraction': f, 'steps': s,
             'cpu_s': sets.cpu_time_s + sum(r[i]['cpu_time_s'] for r in runs),
             **chain_row([r[i]['samples'] for r in runs], exact, sets.allowed)}
            for i, (f, s) in enumerate(zip(FRACTIONS, steps))]


# ---------------------------------------------------------------------------
# AIS
# ---------------------------------------------------------------------------

AIS_TRIALS = (50, 100, 200)
AIS_MIN_RUNS, AIS_MAX_RUNS = 50, 10_000
AIS_MIN_ESS = 400


def ais_run(sets, seeds, temperatures, threads):
    """Annealed importance sampling (Neal 2001): each run goes from the uniform distribution over
    graphs to the posterior through `temperatures` steps, with d moves of Gibbs in each one. The
    start is approximate: 10 d^2 moves of Gibbs with beta = 0 from the empty graph."""
    d, runs = sets.num_variables, len(seeds)
    betas = (np.arange(temperatures) / (temperatures - 1)) ** 4.
    log_w, rb, cpu = np.zeros(runs), np.zeros((runs, d, d)), np.zeros(runs)
    if sampler().tds_ais(sets.handle, runs, threads, temperatures, betas, d, 10 * d * d,
                         *generator_states(seeds), log_w, rb, cpu):
        raise MemoryError('tds_ais')
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return np.tensordot(w, rb, axes=1), float(1. / np.sum(w ** 2)), cpu


def ais(sets, exact, budget, threads=4):
    d = sets.num_variables
    burn = 10 * d * d
    _, _, cpu = ais_run(sets, [[CALIBRATION_SEED, 99, c] for c in range(4)], 20, threads)
    left = (budget - sets.cpu_time_s) / float(np.mean(cpu) / (burn + 20 * d))    # steps
    if left <= 0:
        raise DoesNotFit('The parent sets take the whole budget')

    def row(fraction, runs, temperatures, k):
        if temperatures < 2:
            raise DoesNotFit(f'The budget is too small for {runs} runs')
        p, ess, cpu = ais_run(sets, [[SEED['ais'], runs, k, c] for c in range(runs)], temperatures,
                              threads)
        return {'fraction': fraction, 'steps': runs * temperatures, 'runs': runs,
                'temperatures': temperatures, 'cpu_s': float(sets.cpu_time_s + np.sum(cpu)),
                'error': worst_edge(p, exact, sets.allowed), 'answers': ess > AIS_MIN_ESS, 'ess': ess}

    def plan(steps, trial):
        """Runs and temperatures that give the most effective size: with T temperatures, the
        variance of the log weights goes as c / T, and c comes from the best trial so far."""
        most = int((steps / AIS_MIN_RUNS - burn) // d)
        if most < 2:
            raise DoesNotFit('The budget is too small for AIS')
        c = trial['temperatures'] * np.log(max(trial['runs'] / trial['ess'], 1.))
        T = np.unique(np.geomspace(2, most, 400).astype(int))
        runs = np.minimum(steps / (burn + T * d), AIS_MAX_RUNS)
        runs = max(AIS_MIN_RUNS, int(runs[np.argmax(np.log(runs) - c / T)]))
        return runs, int((steps / runs - burn) // d)

    rows = [row(FRACTIONS[0], r, int((FRACTIONS[0] * left / r - burn) // d), 0) for r in AIS_TRIALS]
    for k, f in enumerate(FRACTIONS, 1):
        rows.append(row(f, *plan(f * left, max(rows, key=lambda r: r['ess'])), k))
    return rows[len(AIS_TRIALS):]


# ---------------------------------------------------------------------------
# Gibby (Nikzad et al.): a program of its own. GIBBY=path/to/gibby
# ---------------------------------------------------------------------------

def _read_graphs(lines, d, keep):
    """Its output: per iteration, a line `v: parents` for each node and an empty line."""
    kept, graphs, i, graph = [], [], 1, np.zeros(d, dtype=np.int64)
    for line in lines:
        if not line.strip():
            if keep(i):
                kept.append(i)
                graphs.append(graph)
            i, graph = i + 1, np.zeros(d, dtype=np.int64)
        elif keep(i):
            v, parents = line.split(':')
            for u in parents.split():
                graph[int(v)] |= 1 << int(u)
    return np.array(kept, dtype=np.int64), np.array(graphs, dtype=np.int64).reshape(-1, d)


def write_scores(sets, path):
    """The parent sets and their scores, in the format it reads."""
    with open(path, 'w') as f:
        f.write(f'{sets.num_variables}\n')
        for v, (masks, values) in enumerate(sets.lists):
            f.write(f'{v} {len(masks)}\n')
            for mask, value in zip(masks.tolist(), values.tolist()):
                parents = [str(u) for u in range(sets.num_variables) if mask >> u & 1]
                f.write(' '.join([repr(value), str(len(parents)), *parents]) + '\n')


def _gibby_chain(scores, folder, seed, iterations, d, keep, reversals=True):
    """One chain; its graphs are read from a named pipe while it runs. Returns (iterations,
    graphs, CPU to read the scores, CPU of the iterations)."""
    results = folder / 'results'
    results.mkdir(parents=True)
    pipe = results / f'{scores.stem}_gibby_dags_R{seed}_FBM-{"REV-" * reversals}MBRrev.txt'
    os.mkfifo(pipe)
    read = {}

    def reader():
        try:
            with open(pipe) as f:
                read['graphs'] = _read_graphs(f, d, keep)
        except Exception as error:   # raised again below, in the main thread
            read['error'] = error
    thread = threading.Thread(target=reader)
    thread.start()
    with open(folder / 'gibby.log', 'w') as log:
        process = subprocess.Popen(
            [os.environ['GIBBY'], str(scores), '-d', str(MAX_PARENTS), '-p', '0', '-P', '0', '-R',
             str(seed), '-iter', str(iterations), '-burnin', '0', *([] if reversals else ['-REV', '0'])],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    if thread.is_alive():    # if gibby never opened the pipe, the reader is still waiting for it
        try:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
    thread.join()
    if process.returncode:
        raise RuntimeError(f'gibby failed:\n{(folder / "gibby.log").read_text()[-3000:]}')
    if 'error' in read:
        raise read['error']
    times = {}
    for path in results.glob('*_ppe_*.txt'):
        for line in path.read_text().splitlines():
            for name in ('Pre-computation', 'Sampling'):
                if line.startswith(f'# {name} time'):
                    times[name] = float(line.split(':')[1])
    cpu = usage.ru_utime + usage.ru_stime
    reading = cpu * times['Pre-computation'] / (times['Pre-computation'] + times['Sampling'])
    return *read['graphs'], reading, cpu - reading


def gibby(sets, exact, budget, threads=4, reversals=True):
    """`reversals=False` leaves out its move that reverses an edge. It crashes in the constructed
    problems, and in the traps it would do nothing: no edge is allowed in both directions."""
    if 'GIBBY' not in os.environ:
        raise RuntimeError('Set the variable GIBBY to the path of the program')
    d, chains = sets.num_variables, CHAINS['gibby']
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(min(threads, chains)) as pool:
        folder, begin = Path(folder), time.process_time()
        scores = folder / 'scores.jkl'
        write_scores(sets, scores)
        writing = time.process_time() - begin

        def batch(name, seed, iterations, keep=lambda i: False, count=chains):
            return list(pool.map(lambda c: _gibby_chain(scores, folder / f'{name}{c}', seed + c,
                                                        iterations, d, keep, reversals),
                                 range(count)))
        (_, _, reading, cpu), = batch('first', CALIBRATION_SEED, SHORT['gibby'], count=1)
        longer = max(SHORT['gibby'],
                     int(CALIBRATION * (budget / chains - reading) / (cpu / SHORT['gibby'])))
        trial = batch('second', CALIBRATION_SEED * 10, longer)
        fixed = (sets.cpu_time_s + writing) / chains + float(np.mean([t[2] for t in trial]))
        last = checkpoints(budget / chains, float(np.mean([t[3] for t in trial])) / longer, fixed)[-1]
        every = max(1, last // (2 * STORED))
        n = every * 2 * STORED if last >= 2 * STORED else last
        runs = batch('chain', SEED['gibby'] * 100, n, lambda i: i % every == 0)
    rows = []
    for f in FRACTIONS:
        s = int(round(f * n))
        rows.append({'fraction': f, 'steps': s,
                     'cpu_s': sets.cpu_time_s + writing + sum(r[2] + r[3] * s / n for r in runs),
                     **chain_row([g[(i > s // 2) & (i <= s)] for i, g, _, _ in runs], exact,
                                 sets.allowed)})
    return rows


# ---------------------------------------------------------------------------
# BiDAG (Kuipers et al.): an R package. RSCRIPT=path/to/Rscript if it is not in the PATH
# ---------------------------------------------------------------------------

def _storing(steps):
    """The closest number of steps, from below, that stores between 2 and 3 times SAMPLES graphs."""
    steps = int(steps)
    return steps - steps % max(1, steps // (2 * SAMPLES))


def _bidag_chain(codes, levels, steps, seed, space, forbidden, extra):
    """One chain of partition MCMC: (graphs of its second half, CPU time in seconds)."""
    rscript = os.environ.get('RSCRIPT') or shutil.which('Rscript')
    if not rscript:
        raise RuntimeError('R was not found: see bidag-environment.yml')
    d, every = codes.shape[1], max(1, steps // (2 * SAMPLES))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        pd.DataFrame(codes, columns=[f'X{v}' for v in range(d)]).to_csv(folder / 'data.csv', index=False)
        config = {'data': str(folder / 'data.csv'), 'levels': levels.tolist(), 'ess': 1.,
                  'max_parents': MAX_PARENTS, 'seed': seed, 'steps': steps, 'stepsave': every,
                  'space': space, 'hardlimit': 14, 'softlimit': 9, 'alpha': 0.05}
        for name, matrix in (('blacklist', forbidden), ('extra', extra)):
            if matrix is not None:
                config[name] = matrix.astype(int).tolist()
        (folder / 'config.json').write_text(json.dumps(config))
        out = subprocess.run([rscript, str(Path(__file__).with_name('bidag.R')),
                              str(folder / 'config.json'), str(folder / 'out')],
                             capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(f'bidag.R failed:\n{out.stderr[-3000:]}')
        meta = json.loads((folder / 'out' / 'meta.json').read_text())
        edges = pd.read_csv(folder / 'out' / 'edges.csv')
    at = np.atleast_1d(np.asarray(meta['steps'], dtype=np.int64))
    graphs = np.zeros((len(at), d), dtype=np.int64)
    np.bitwise_or.at(graphs, (edges['sample'].to_numpy(), edges['target'].to_numpy()),
                     np.left_shift(1, edges['source'].to_numpy(np.int64)))
    return graphs[at > steps // 2], float(np.atleast_1d(meta['cpu_time_s'])[-1])


def _best_parents(sets, k):
    """[u, v]: u is one of the k best parents of v, by the best set of v that has it."""
    d = sets.num_variables
    out = np.zeros((d, d), dtype=bool)
    for v, (masks, scores) in enumerate(sets.lists):
        best = np.full(d, -np.inf)
        for u in range(d):
            has = masks >> np.uint64(u) & np.uint64(1) == 1
            if has.any():
                best[u] = scores[has].max()
        order = np.argsort(-best, kind='stable')[:k]
        out[order[np.isfinite(best[order])], v] = True
    return out


def bidag(dataset, allowed, exact, budget, larger=False, threads=4):
    """Its search space is every edge in small networks and its default in the others; `larger`
    adds to the default up to 10 of the best parents of each variable, as many as fit."""
    codes, levels = encode(dataset.data, dataset.states)
    d, chains = codes.shape[1], CHAINS['bidag']
    space = 'full' if d <= BIDAG_FULL_SPACE else 'iterative'
    forbidden = None if allowed is None else ~allowed & ~np.eye(d, dtype=bool)
    choosing = 0.
    if larger:
        pairs = ParentSets.from_data(dataset.data, dataset.states, 2, allowed, threads=threads)
        choosing = pairs.cpu_time_s
    per_chain = (budget - choosing) / chains

    def batch(seed, steps, extra):
        with ThreadPoolExecutor(min(threads, chains)) as pool:
            return list(pool.map(lambda c: _bidag_chain(codes, levels, steps, seed + c, space,
                                                        forbidden, extra), range(chains)))

    def cpu(runs):
        return float(np.mean([c for _, c in runs]))
    seed, short, extra = CALIBRATION_SEED * 10, 2 * SAMPLES, None
    if larger:
        first = None
        for k in BIDAG_EXTRA:
            matrix = _best_parents(pairs, k)
            spent = cpu(batch(seed, short, matrix))
            if spent > per_chain / 4:
                break
            first, extra = spent, matrix
        if first is None:
            raise DoesNotFit('The tables of the larger space take the whole budget')
        # A second trial about as long as the tables, whose noise would hide the cost per step
        second = _storing(max(SHORT['bidag'], first / 2.5e-4))
    else:
        first, second = cpu(batch(seed, short, None)), SHORT['bidag']
    spent = cpu(batch(seed, second, extra))
    cost = (spent - first) / (second - short)
    fixed = first - cost * short
    third = _storing(CALIBRATION * (per_chain - fixed) / cost)
    if third > 2 * second:
        cost = (cpu(batch(seed, third, extra)) - first) / (third - short)
        fixed = first - cost * short
    rows = []
    for f, steps in zip(FRACTIONS, map(_storing, checkpoints(per_chain, cost, fixed))):
        runs = batch(SEED['bidag'] * 100, steps, extra)
        rows.append({'fraction': f, 'steps': steps, 'cpu_s': choosing + sum(c for _, c in runs),
                     **chain_row([g for g, _ in runs], exact, allowed)})
    return rows
