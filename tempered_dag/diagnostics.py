"""Convergence diagnostics between chains, edge by edge: rank-normalized R-hat and effective
sample size (Vehtari et al., Bayesian Analysis 2021)."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

MAX_RHAT = 1.01
MIN_ESS = 400


def _normal_ranks(x):
    return ndtri((rankdata(x, axis=0) - 0.375) / (x.shape[0] + 0.25))


def _classic_rhat(c):
    """c (chains, n, edges): the R-hat of Gelman and Rubin; NaN if nothing varies."""
    n = c.shape[1]
    within = c.var(axis=1, ddof=1).mean(0)
    between = c.mean(1).var(axis=0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(((n - 1) / n * within + between) / within)


def _split(x):
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], axis=0)


def rhat(x):
    """x (chains, draws, edges): rank-normalized, split and folded R-hat of each edge."""
    c = _split(x)
    m, n, edges = c.shape
    z = _normal_ranks(c.reshape(m * n, edges)).reshape(m, n, edges)
    folded = np.abs(c - np.median(c.reshape(m * n, edges), axis=0))
    z_folded = _normal_ranks(folded.reshape(m * n, edges)).reshape(m, n, edges)
    return np.fmax(_classic_rhat(z), _classic_rhat(z_folded))


def ess(x):
    """x (chains, draws, edges): bulk effective sample size of each edge, with Geyer's initial
    monotone sequence."""
    c = _split(x)
    m, n, edges = c.shape
    z = _normal_ranks(c.reshape(m * n, edges)).reshape(m, n, edges)
    chain_means = z.mean(axis=1)
    z = z - chain_means[:, None]
    f = np.fft.rfft(z, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=2 * n, axis=1)[:, :n] / n
    mean_var = acov[:, 0].mean(0) * n / (n - 1)
    var_plus = mean_var * (n - 1) / n + chain_means.var(axis=0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = 1 - (mean_var - acov.mean(0)) / var_plus
    rho[0] = 1
    pairs = rho[:-1:2] + rho[1::2]
    tau = np.full(edges, np.nan)
    for j in range(edges):
        p = pairs[:, j]
        if not np.isfinite(p[0]):
            continue
        k = np.argmax(p <= 0) if np.any(p <= 0) else len(p)
        tau[j] = -1 + 2 * np.minimum.accumulate(p[:max(k, 1)]).sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        return m * n / np.maximum(tau, 1 / np.log10(m * n))


def convergence(x):
    """x (chains, draws, edges) -> the worst R-hat and effective size among the edges that vary,
    and two older diagnostics that the paper also looks at: the average standard deviation of the
    edge frequencies (MrBayes) and their maximum difference between chains (PhyloBayes)."""
    means = x.mean(1)
    varies = np.ptp(x, axis=(0, 1)) > 0
    frequent = means.max(0) >= 0.10
    out = {'rhat': 1., 'ess': float(x.shape[0] * x.shape[1]),
           'asdsf': float(means[:, frequent].std(0, ddof=1).mean()) if frequent.any() else 0.,
           'max_difference': float((means.max(0) - means.min(0)).max()),
           'edges_that_vary': int(varies.sum())}
    if varies.any():
        out['rhat'] = float(np.nanmax(rhat(x[:, :, varies])))
        out['ess'] = float(np.nanmin(ess(x[:, :, varies])))
    return out


def converged(signals):
    return signals['rhat'] < MAX_RHAT and signals['ess'] > MIN_ESS
