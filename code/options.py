"""From option quotes to the ATM skew term structure, and the two models fitted to it."""
import datetime as dt
import multiprocessing
import os
from functools import partial

import numpy as np
import polars as pl
from scipy.optimize import curve_fit
from scipy.special import ndtr

from config import (MAX_DAYS, MAX_SHORTEST_DAYS, MIN_DAYS, MIN_EXPIRIES, MIN_LONGEST_TAU, MIN_STRIKES, PARITY_BAND,
                    PILOT_WINDOW, WINDOW_SD)
from data import load_quotes, month_ends


# ---------------------------------------------------------------- forward and discount factor
def forward_and_discount(quotes: pl.DataFrame):
    """Forward F and discount factor D of one expiry from put-call parity, C - P = D (F - K).

    C - P is linear in the strike: regressing it on K gives slope -D and intercept D F.
    We use strikes quoted as both call and put, within PARITY_BAND of a first guess of F
    (the strike where C - P is closest to zero); deep in-the-money quotes are less reliable.
    Returns (nan, nan) if there are too few strikes or D is implausible.
    """
    calls = quotes.filter(pl.col("cp_flag") == "C").select("strike", C="mid")
    puts = quotes.filter(pl.col("cp_flag") == "P").select("strike", P="mid")
    pairs = calls.join(puts, on="strike").sort("strike")
    if pairs.height < 4:
        return np.nan, np.nan

    K = pairs["strike"].to_numpy()
    c_minus_p = (pairs["C"] - pairs["P"]).to_numpy()
    i = np.argmin(np.abs(c_minus_p))
    F_guess = K[i] + c_minus_p[i]                    # parity with D close to 1
    near = np.abs(K / F_guess - 1) < PARITY_BAND
    if near.sum() < 4:
        return np.nan, np.nan

    slope, intercept = np.polyfit(K[near], c_minus_p[near], 1)
    D = -slope
    if not 0.5 < D < 1.05:
        return np.nan, np.nan
    return intercept / D, D


# ---------------------------------------------------------------- Black (1976)
def black_price(F, K, tau, sigma, is_call):
    """Undiscounted Black price (price / D) of a call or a put on the forward."""
    s = sigma * np.sqrt(tau)
    d1 = np.log(F / K) / s + s / 2
    d2 = d1 - s
    call = F * ndtr(d1) - K * ndtr(d2)
    return np.where(is_call, call, call - (F - K))   # put from put-call parity


def implied_vol(price, F, K, tau, is_call, low=1e-4, high=5.0, n_steps=80):
    """Black implied volatility by bisection (the price is increasing in sigma).

    `price` is the undiscounted price (price / D). Works on arrays. Prices at or below the
    intrinsic value, or with no solution in [low, high], give nan.
    """
    price, F, K, tau, is_call = np.broadcast_arrays(np.asarray(price, float), F, K, tau, is_call)
    lo = np.full(price.shape, low)
    hi = np.full(price.shape, high)
    for _ in range(n_steps):
        mid = (lo + hi) / 2
        too_high = black_price(F, K, tau, mid, is_call) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    sigma = (lo + hi) / 2

    intrinsic = np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    no_solution = (price <= intrinsic + 1e-10) | (sigma > 0.999 * high) | (sigma < 1.001 * low)
    return np.where(no_solution, np.nan, sigma)


# ---------------------------------------------------------------- smiles and the ATM skew
def smiles(day: dt.date, min_days: int = MIN_DAYS, max_days: int = MAX_DAYS) -> pl.DataFrame:
    """Implied-volatility smile of every expiry on `day`, from out-of-the-money options.

    One row per option: expiry, days and tau (years) to expiry, F, D, strike,
    log-moneyness k = log(K/F) and implied volatility.
    """
    quotes = load_quotes(day, min_days, max_days)
    smile_list = []
    for (expiry,), q in quotes.group_by(["exdate"], maintain_order=True):
        F, D = forward_and_discount(q)
        if np.isnan(F):
            continue
        days = int(q["days"][0])
        tau = days / 365
        # out of the money: puts below the forward, calls above (the liquid side)
        otm = q.filter(((pl.col("cp_flag") == "P") & (pl.col("strike") < F)) |
                       ((pl.col("cp_flag") == "C") & (pl.col("strike") >= F)))
        K = otm["strike"].to_numpy()
        is_call = (otm["cp_flag"] == "C").to_numpy()
        iv = implied_vol(otm["mid"].to_numpy() / D, F, K, tau, is_call)
        smile_list.append(pl.DataFrame({
            "exdate": [expiry] * len(K), "days": days, "tau": tau, "F": F, "D": D,
            "strike": K, "k": np.log(K / F), "iv": iv,
        }))
    if not smile_list:
        raise ValueError(f"no usable expiry on {day}")
    return pl.concat(smile_list).drop_nans("iv").sort(["tau", "k"])


def fit_parabola(k: np.ndarray, iv: np.ndarray, window: float):
    """OLS fit of iv = a + b k + c k^2 on |k| < window.

    This is a second-order Taylor expansion of the smile at the money: a is the ATM vol and
    b the slope at k = 0. Returns (a, b, c, number of strikes), or None if too few strikes.
    """
    inside = np.abs(k) < window
    if inside.sum() < MIN_STRIKES:
        return None
    c, b, a = np.polyfit(k[inside], iv[inside], 2)
    return a, b, c, int(inside.sum())


def skew_term_structure(day: dt.date, window_sd: float = WINDOW_SD) -> pl.DataFrame:
    """ATM skew psi = |d iv / dk| at k = 0 for every expiry on `day`.

    The window scales with maturity, |k| < window_sd * sigma_ATM * sqrt(tau), so that it covers
    the same number of standard deviations of the log-price at expiry for every maturity.
    sigma_ATM comes from a first fit on a fixed window |k| < PILOT_WINDOW. window_sd is 1.5
    everywhere except in the robustness check of Section 4.4 (1.0).
    """
    smile_data = smiles(day)
    rows = []
    for (expiry,), s in smile_data.group_by(["exdate"], maintain_order=True):
        k, iv, tau = s["k"].to_numpy(), s["iv"].to_numpy(), s["tau"][0]
        pilot = fit_parabola(k, iv, PILOT_WINDOW)
        if pilot is None:
            continue
        window = window_sd * pilot[0] * np.sqrt(tau)
        fit = fit_parabola(k, iv, window)
        if fit is None:
            continue
        a, b, c, n = fit
        rows.append({"exdate": expiry, "days": s["days"][0], "tau": tau, "window": window,
                     "atm_iv": a, "slope": b, "curvature": c, "psi": abs(b), "n_strikes": n})
    if not rows:
        raise ValueError(f"no skew could be measured on {day}")
    return pl.DataFrame(rows).sort("tau")


# ---------------------------------------------------------------- the two models for psi(tau)
def fit_power_law(tau: np.ndarray, psi: np.ndarray) -> dict:
    """Rough model: psi = A tau^(H - 1/2), i.e. OLS of log psi on log tau.

    error = root mean squared log residual, approximately the typical relative error.
    """
    log_tau, log_psi = np.log(tau), np.log(psi)
    slope, intercept = np.polyfit(log_tau, log_psi, 1)
    residuals = log_psi - (intercept + slope * log_tau)
    return {"H": slope + 0.5, "A": np.exp(intercept),
            "r2": 1 - residuals.var() / log_psi.var(),
            "error": np.sqrt(np.mean(residuals ** 2))}


def heston_skew(tau, c, kappa):
    """First-order Heston ATM skew: c * f(kappa tau), f(x) = (1/x) (1 - (1 - e^-x) / x).

    c = |rho| xi / (2 sigma_bar). As tau -> 0, f -> 1/2: the skew tends to the constant c / 2.
    """
    x = kappa * tau
    return c * (1 - (1 - np.exp(-x)) / x) / x


def fit_heston(tau: np.ndarray, psi: np.ndarray) -> dict:
    """Least squares fit of log heston_skew to log psi (parameters c and kappa).

    The fit is done in log(c), log(kappa) to keep both positive, and started from several
    values of kappa because the problem has local minima; we keep the best fit.
    """
    log_psi = np.log(psi)

    def log_model(t, log_c, log_kappa):
        return np.log(heston_skew(t, np.exp(log_c), np.exp(log_kappa)))

    best = None
    for kappa_start in (0.5, 2, 5, 15, 40):
        try:
            params, _ = curve_fit(log_model, tau, log_psi,
                                  p0=(np.log(2 * psi.max()), np.log(kappa_start)), maxfev=20000)
        except RuntimeError:
            continue
        error = np.sqrt(np.mean((log_psi - log_model(tau, *params)) ** 2))
        if best is None or error < best["error"]:
            best = {"c": np.exp(params[0]), "kappa": np.exp(params[1]), "error": error}
    best["half_life_days"] = np.log(2) / best["kappa"] * 365
    return best


# ---------------------------------------------------------------- every month-end (cached)
def points_on(day: dt.date, window_sd: float):
    """(date, days, tau, psi) of every expiry on `day`, or None if no skew can be measured."""
    try:
        ts = skew_term_structure(day, window_sd)
    except ValueError:
        return None
    return ts.select("days", "tau", "psi").with_columns(date=pl.lit(day))


def skew_points(cache, window_sd: float = WINDOW_SD) -> pl.DataFrame:
    """Skew of every expiry at every month-end, computed in parallel the first time, then read from `cache`.

    The pool uses 'spawn' rather than 'fork': forking after polars has started its threads can deadlock.
    """
    if not cache.exists():
        with multiprocessing.get_context("spawn").Pool(min(8, os.cpu_count() or 1)) as pool:
            frames = pool.map(partial(points_on, window_sd=window_sd), month_ends())
        pl.concat([f for f in frames if f is not None]).write_csv(cache)
    return pl.read_csv(cache, try_parse_dates=True)


def usable_days(points: pl.DataFrame) -> list:
    """Month-ends with enough expiries, covering both short and long maturities."""
    stats = points.group_by("date").agg(n=pl.len(), shortest=pl.col("days").min(), longest=pl.col("tau").max())
    keep = stats.filter((pl.col("n") >= MIN_EXPIRIES) & (pl.col("shortest") <= MAX_SHORTEST_DAYS)
                        & (pl.col("longest") >= MIN_LONGEST_TAU))
    return keep.sort("date")["date"].to_list()


def curve_on(points: pl.DataFrame, day: dt.date):
    """Maturities tau and skews psi on one month-end, sorted by maturity."""
    p = points.filter(pl.col("date") == day).sort("tau")
    return p["tau"].to_numpy(), p["psi"].to_numpy()
