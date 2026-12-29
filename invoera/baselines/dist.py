"""Small distributions on whole units, and the answer's paths taken from them.

Every distribution is a probability vector over 0..K. The paths of an answer are the marginal's
quantiles at (i + 0.5) / n, hour by hour: the score is a sum over hours of a per-hour CRPS, so
only the marginals matter, and quantiles carry no sampling noise.
"""
from __future__ import annotations

import math

import numpy as np

KMAX = 400


def point(y: int, k: int = KMAX) -> np.ndarray:
    pmf = np.zeros(k + 1)
    pmf[min(int(y), k)] = 1.0
    return pmf


def poisson(mu: float, k: int = KMAX) -> np.ndarray:
    """Poisson(mu) over 0..k (the tail folded into k)."""
    ks = np.arange(k + 1)
    if mu <= 0:
        return point(0, k)
    logp = ks * math.log(mu) - mu - np.array([math.lgamma(x + 1) for x in ks])
    pmf = np.exp(logp)
    pmf[-1] += max(0.0, 1.0 - pmf.sum())
    return pmf / pmf.sum()


def negbin(mu: float, shape: float, k: int = KMAX) -> np.ndarray:
    """A Poisson whose mean is mu times a Gamma(shape, shape) factor; Poisson as shape grows."""
    if mu <= 0:
        return point(0, k)
    if not math.isfinite(shape) or shape > 1e6:
        return poisson(mu, k)
    ks = np.arange(k + 1)
    q = mu / (mu + shape)
    logp = (np.array([math.lgamma(x + shape) - math.lgamma(x + 1) for x in ks]) - math.lgamma(shape)
            + shape * math.log(1 - q) + ks * math.log(q))
    pmf = np.exp(logp)
    pmf[-1] += max(0.0, 1.0 - pmf.sum())
    return pmf / pmf.sum()


def shift(pmf: np.ndarray, by: int) -> np.ndarray:
    """The distribution of X + by."""
    if by <= 0:
        return pmf
    out = np.zeros_like(pmf)
    out[by:] = pmf[:len(pmf) - by]
    out[-1] += pmf[len(pmf) - by:].sum()
    return out


def mix(pmfs, weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return np.tensordot(w / w.sum(), np.asarray(pmfs), axes=1)


def quantile_paths(hour_pmfs, n: int = 100) -> list[list[float]]:
    """n paths: path i takes the marginal's quantile at (i + 0.5) / n in every hour."""
    levels = (np.arange(n) + 0.5) / n
    cols = [np.minimum(np.searchsorted(np.cumsum(p), levels), len(p) - 1) for p in hour_pmfs]
    return [[float(c[i]) for c in cols] for i in range(n)]


def stockout_fractions(units_before: int, mu: float, points: int = 12):
    """The share of the stockout hour left after the stockout, and its weight: the hour's
    `units_before` units are read as that many arrivals of a Poisson(mu) process, so the time of
    the last one has density proportional to t^(c-1) e^(-mu t) on (0, 1). Returns (fractions, weights)."""
    t = (np.arange(points) + 0.5) / points
    c = max(1, int(units_before))
    logw = (c - 1) * np.log(t) - mu * t
    w = np.exp(logw - logw.max())
    return 1.0 - t, w / w.sum()
