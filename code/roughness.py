"""Fractional Brownian motion and the estimator of the Hurst exponent H."""
import numpy as np


def fbm_increment_cov(n: int, H: float) -> np.ndarray:
    """Covariance matrix of n consecutive unit increments of an fBm.

    From Var(B_t - B_s) = |t - s|^(2H), two unit increments k steps apart have covariance
    gamma(k) = 0.5 * (|k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H)).
    """
    k = np.arange(n)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    return gamma[np.abs(k[:, None] - k[None, :])]


def simulate_fbm(n: int, H: float, seeds, step: float = 1.0) -> np.ndarray:
    """Exact fBm paths on n steps of length `step`, one path per seed (Cholesky method).

    If Sigma = L L' is the covariance of the increments and z is standard normal, L z has
    covariance Sigma, so it is an exact draw of the increments. By self-similarity, increments
    over a step of length `step` are step^H times unit increments.
    Returns an array of shape (number of seeds, n + 1); every path starts at 0.
    """
    L = np.linalg.cholesky(fbm_increment_cov(n, H) + 1e-12 * np.eye(n))   # tiny jitter for stability
    paths = []
    for seed in seeds:
        z = np.random.default_rng(seed).standard_normal(n)
        increments = L @ z
        paths.append(np.concatenate([[0.0], np.cumsum(increments)]) * step ** H)
    return np.array(paths)


def mean_squared_change(x: np.ndarray, lags, all_starts: bool = False) -> np.ndarray:
    """m(Delta): average squared change of x over non-overlapping intervals of length Delta.

    By default the intervals start on the first day of the sample (x[0], x[Delta], x[2 Delta], ...).
    Gatheral, Jaisson and Rosenbaum (2018, Section 2.1) also average over the Delta possible starting
    days; set all_starts=True for that version (used only as a comparison in the report).
    """
    m = []
    for lag in lags:
        starts = range(lag) if all_starts else [0]
        m.append(np.mean([np.mean(np.diff(x[start::lag]) ** 2) for start in starts]))
    return np.array(m)


def estimate_hurst(x: np.ndarray, lags, all_starts: bool = False) -> dict:
    """Regress log m(Delta) on log Delta. Under fBm, m(Delta) = nu^2 Delta^(2H), so H = slope / 2."""
    m = mean_squared_change(x, lags, all_starts)
    log_lag, log_m = np.log(lags), np.log(m)
    slope, intercept = np.polyfit(log_lag, log_m, 1)
    residuals = log_m - (intercept + slope * log_lag)
    r2 = 1 - residuals.var() / log_m.var()
    return {"H": slope / 2, "slope": slope, "intercept": intercept, "r2": r2, "m": m}


def lag1_correlation(changes: np.ndarray) -> float:
    """Correlation between consecutive values of a series of changes."""
    return np.corrcoef(changes[:-1], changes[1:])[0, 1]


def fbm_lag1_correlation(H: float) -> float:
    """Correlation of consecutive fBm increments: 2^(2H-1) - 1."""
    return 2 ** (2 * H - 1) - 1
