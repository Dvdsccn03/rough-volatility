"""Section 4.4: is a single power law enough? The rough skew law against stronger benchmarks than Heston.

To first order in the volatility of volatility, the ATM skew of a model whose variance responds to a shock
through a kernel K is proportional to tau^-2 int_0^tau (tau - u) K(u) du. Four kernels give four skew shapes:

    power law (rough)        K = u^(H-1/2)              A tau^(H - 1/2)                         2 parameters
    Heston                   K = e^(-kappa u)           c g(kappa tau)                          2 parameters
    two-factor Bergomi       two exponentials           c1 g(kappa1 tau) + c2 g(kappa2 tau)     4 parameters
    rough + mean reversion   K = u^(H-1/2) e^(-lam u)   A tau^-2 int_0^tau (tau-u) K(u) du      3 parameters

with g(x) = (1/x)(1 - (1 - e^-x)/x). All four are fitted by least squares on log psi at every usable month-end
and compared by BIC = n log(RSS/n) + k log n and by an out-of-sample test (fit on expiries beyond 30 days,
predict the 7-30 day skew). We also measure the curvature of log psi in log tau and the local H within three
ranges of maturities, and repeat everything with a narrower parabola window (robustness check).
Saves Figure 10 (fig_benchmarks), results/benchmarks.json and results/benchmarks_monthly.csv.
"""
import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.optimize import least_squares, nnls
from scipy.special import gamma, gammainc

from config import (LOCAL_H_RANGES, MIN_CONCAVITY_EXPIRIES, OOS_SPLIT_DAYS, POINTS_FILE, POINTS_FILE_ROBUST,
                    RESULTS_DIR, WINDOW_SD_ROBUST)
from data import save_results
from options import curve_on, fit_heston, fit_power_law, heston_skew, skew_points, usable_days
from plotting import BLUE, NAVY, SKY, log_ticks, save_figure, set_style

N_PARAMETERS = {"power law": 2, "Heston": 2, "two-factor Bergomi": 4, "rough + mean reversion": 3}
MODELS = list(N_PARAMETERS)
PERIODS = [("1996-2006", dt.date(1996, 1, 1), dt.date(2006, 12, 31)),
           ("2007-2015", dt.date(2007, 1, 1), dt.date(2015, 12, 31)),
           ("2016-Jun 2022", dt.date(2016, 1, 1), dt.date(2022, 6, 30)),
           ("Jul 2022-2023", dt.date(2022, 7, 1), dt.date(2023, 12, 31)),
           ("2024-2025", dt.date(2024, 1, 1), dt.date(2025, 12, 31))]
EXAMPLE_DAY = dt.date(2025, 3, 31)          # the representative day of Section 4.2


# ---------------------------------------------------------------- the two new skew shapes
def g(x):
    """Maturity term of the Heston skew, (1/x)(1 - (1 - e^-x)/x); near x = 0 its Taylor series (limit 1/2)."""
    x = np.asarray(x, dtype=float)
    small = x < 1e-3
    x_safe = np.where(small, 1.0, x)
    exact = (1 - (-np.expm1(-x_safe)) / x_safe) / x_safe
    return np.where(small, 0.5 - x / 6 + x ** 2 / 24, exact)


def two_factor_skew(tau, c1, kappa1, c2, kappa2):
    return c1 * g(kappa1 * tau) + c2 * g(kappa2 * tau)


def rough_mr_shape(tau, H, lam):
    """tau^-2 int_0^tau (tau - u) u^(H-1/2) e^(-lam u) du, in closed form.

    With a = H + 1/2 and the lower incomplete gamma function gamma(a, x) = Gamma(a) * gammainc(a, x),
    the integral is tau lam^-a gamma(a, lam tau) - lam^-(a+1) gamma(a+1, lam tau).
    lam -> 0 gives a power law in tau^(H-1/2); H = 1/2 gives g(lam tau).
    """
    a, x = H + 0.5, lam * tau
    integral = (x * gammainc(a, x) * gamma(a) - gammainc(a + 1, x) * gamma(a + 1)) * lam ** (-a - 1)
    return integral / tau ** 2


# ---------------------------------------------------------------- fitting the two new shapes
KAPPA_GRID = np.geomspace(0.05, 1500, 26)
H_GRID = np.linspace(-0.25, 0.6, 18)
LAMBDA_GRID = np.geomspace(0.01, 60, 18)


def fit_two_factor(tau: np.ndarray, psi: np.ndarray) -> dict:
    """Two-factor Bergomi skew, least squares on log psi.

    The problem has many local minima, so we start from the best point of a grid of speeds (kappa1 > kappa2),
    with the weights c1, c2 >= 0 for each pair found by non-negative least squares, then refine all four
    parameters in logs (which keeps them positive). Factor 1 is the fast one.
    """
    log_psi = np.log(psi)
    best_rss, start = np.inf, None
    for i, k1 in enumerate(KAPPA_GRID):
        for k2 in KAPPA_GRID[:i]:
            X = np.column_stack([g(k1 * tau), g(k2 * tau)])
            c, _ = nnls(X / psi[:, None], np.ones_like(psi))      # relative errors, close to errors in logs
            fitted = X @ c
            if np.all(fitted > 0):
                rss = np.sum((log_psi - np.log(fitted)) ** 2)
                if rss < best_rss:
                    best_rss, start = rss, (max(c[0], 1e-8), k1, max(c[1], 1e-8), k2)
    low, high = np.log([1e-10, 0.01, 1e-10, 0.01]), np.log([1e4, 5000, 1e4, 5000])
    x0 = np.clip(np.log(start), low + 1e-9, high - 1e-9)
    sol = least_squares(lambda th: log_psi - np.log(two_factor_skew(tau, *np.exp(th))), x0, bounds=(low, high))
    c1, k1, c2, k2 = np.exp(sol.x)
    if k2 > k1:
        c1, k1, c2, k2 = c2, k2, c1, k1
    return {"c1": c1, "kappa1": k1, "c2": c2, "kappa2": k2,
            "half_life_fast_days": np.log(2) / k1 * 365, "half_life_slow_days": np.log(2) / k2 * 365}


def fit_rough_mr(tau: np.ndarray, psi: np.ndarray) -> dict:
    """Rough + mean reversion, least squares on log psi.

    For given (H, lam) the best log A is the mean residual, so only (H, lam) are searched:
    first on a grid, then refined (lam in logs).
    """
    log_psi = np.log(psi)

    def residuals(H, lam):
        log_shape = np.log(rough_mr_shape(tau, H, lam))
        log_A = np.mean(log_psi - log_shape)
        return log_psi - log_A - log_shape, log_A

    best_rss, start = np.inf, None
    for H in H_GRID:
        for lam in LAMBDA_GRID:
            rss = np.sum(residuals(H, lam)[0] ** 2)
            if np.isfinite(rss) and rss < best_rss:
                best_rss, start = rss, (H, np.log(lam))
    low, high = [-0.45, np.log(0.005)], [0.95, np.log(200)]
    x0 = np.clip(start, np.add(low, 1e-6), np.subtract(high, 1e-6))
    sol = least_squares(lambda th: residuals(th[0], np.exp(th[1]))[0], x0, bounds=(low, high))
    H, lam = sol.x[0], np.exp(sol.x[1])
    return {"A": np.exp(residuals(H, lam)[1]), "H": H, "lam": lam, "half_life_days": np.log(2) / lam * 365}


def fit_model(name: str, tau: np.ndarray, psi: np.ndarray):
    """Fitted parameters of one model and its fitted curve, a function of tau."""
    if name == "power law":
        p = fit_power_law(tau, psi)
        return p, lambda t: p["A"] * t ** (p["H"] - 0.5)
    if name == "Heston":
        p = fit_heston(tau, psi)
        return p, lambda t: heston_skew(t, p["c"], p["kappa"])
    if name == "two-factor Bergomi":
        p = fit_two_factor(tau, psi)
        return p, lambda t: two_factor_skew(t, p["c1"], p["kappa1"], p["c2"], p["kappa2"])
    p = fit_rough_mr(tau, psi)
    return p, lambda t: p["A"] * rough_mr_shape(t, p["H"], p["lam"])


def log_error(psi, fitted) -> float:
    """Root mean squared error in log psi: roughly the typical relative error."""
    return float(np.sqrt(np.mean((np.log(psi) - np.log(fitted)) ** 2)))


# ---------------------------------------------------------------- one month-end
def compare_models(day: dt.date, tau: np.ndarray, psi: np.ndarray) -> dict:
    """One row of the monthly table: error, BIC, out-of-sample test and main parameters of the four models."""
    n = len(tau)
    short = tau <= OOS_SPLIT_DAYS / 365
    row = {"date": day, "n_expiries": n, "n_short": int(short.sum())}
    for name in MODELS:
        params, curve = fit_model(name, tau, psi)
        error = log_error(psi, curve(tau))
        rss = max(n * error ** 2, 1e-12)
        row[f"error | {name}"] = error
        row[f"bic | {name}"] = n * np.log(rss / n) + N_PARAMETERS[name] * np.log(n)

        # out of sample: needs two short expiries and enough long ones for the fit
        row[f"oos error | {name}"] = row[f"oos bias | {name}"] = None
        if short.sum() >= 2 and (~short).sum() >= N_PARAMETERS[name] + 2:
            _, curve_long = fit_model(name, tau[~short], psi[~short])
            e = np.log(psi[short]) - np.log(curve_long(tau[short]))
            row[f"oos error | {name}"] = np.sqrt(np.mean(e ** 2))
            row[f"oos bias | {name}"] = np.mean(e)        # > 0: the model under-predicts the short-end skew

        if name == "power law":
            row["H power law"] = params["H"]
        elif name == "Heston":
            row["half-life Heston"] = params["half_life_days"]
        elif name == "two-factor Bergomi":
            row["half-life fast factor"] = params["half_life_fast_days"]
            row["half-life slow factor"] = params["half_life_slow_days"]
        else:
            row["H rough + MR"] = params["H"]
            row["half-life rough + MR"] = params["half_life_days"]
    row["bic winner"] = min(MODELS, key=lambda m: row[f"bic | {m}"])
    # curvature: quadratic term of log psi on log tau (< 0: the curve bends down on log axes)
    row["quadratic term"] = np.polyfit(np.log(tau), np.log(psi), 2)[0] if n >= MIN_CONCAVITY_EXPIRIES else None
    return row


def local_H(tau: np.ndarray, psi: np.ndarray) -> dict:
    """Slope of log psi on log tau plus 1/2 within each range of maturities.

    A range enters if it has at least three expiries spanning a factor of 1.6 in maturity.
    """
    out = {}
    days = np.rint(365 * tau)                   # calendar days to expiry (tau = days / 365)
    for low, high, label in LOCAL_H_RANGES:
        inside = (days >= low) & (days < high)
        t = tau[inside]
        if len(t) >= 3 and t.max() / t.min() > 1.6:
            out[label] = np.polyfit(np.log(t), np.log(psi[inside]), 1)[0] + 0.5
    return out


# ---------------------------------------------------------------- all month-ends
def median_or_none(series: pl.Series):
    s = series.drop_nulls()
    return float(s.median()) if s.len() else None


def summarise(table: pl.DataFrame) -> dict:
    """Shares chosen by BIC, median errors and median parameters over a set of month-ends."""
    oos = table.filter(pl.col("oos error | power law").is_not_null())
    quad = table["quadratic term"].drop_nulls()
    out = {"n_month_ends": table.height, "median_expiries": median_or_none(table["n_expiries"]),
           "bic_share": {m: float((table["bic winner"] == m).mean()) for m in MODELS},
           "error_median": {m: median_or_none(table[f"error | {m}"]) for m in MODELS},
           "n_oos": oos.height,
           "oos_error_median": {m: median_or_none(oos[f"oos error | {m}"]) for m in MODELS},
           "oos_bias_median": {m: median_or_none(oos[f"oos bias | {m}"]) for m in MODELS},
           "H_power_law_median": median_or_none(table["H power law"]),
           "H_rough_mr_median": median_or_none(table["H rough + MR"]),
           "half_life_days_median": {"Heston": median_or_none(table["half-life Heston"]),
                                     "fast factor": median_or_none(table["half-life fast factor"]),
                                     "slow factor": median_or_none(table["half-life slow factor"]),
                                     "rough + mean reversion": median_or_none(table["half-life rough + MR"])},
           "power_law_beats_heston": float((table["error | power law"] < table["error | Heston"]).mean()),
           "n_concavity": quad.len(),
           "share_concave": float((quad < 0).mean()) if quad.len() else None}
    if oos.height:
        out["oos_rough_mr_beats_two_factor"] = float(
            (oos["oos error | rough + mean reversion"] < oos["oos error | two-factor Bergomi"]).mean())
    return out


def analyse(points: pl.DataFrame):
    """Monthly table, local H by range of maturities, and the summary numbers (overall and by period)."""
    rows, local = [], []
    for day in usable_days(points):
        tau, psi = curve_on(points, day)
        rows.append(compare_models(day, tau, psi))
        era = "1996-2015" if day < dt.date(2016, 1, 1) else "2016-2025"
        local += [{"date": day, "range": label, "H": H, "era": era} for label, H in local_H(tau, psi).items()]
    table, local = pl.DataFrame(rows, infer_schema_length=None), pl.DataFrame(local)
    numbers = {"all": summarise(table),
               "by_period": {label: summarise(table.filter(pl.col("date").is_between(start, end)))
                             for label, start, end in PERIODS},
               "local_H_median": {era: {label: median_or_none(local.filter((pl.col("era") == era)
                                                                           & (pl.col("range") == label))["H"])
                                        for _, _, label in LOCAL_H_RANGES}
                                  for era in ("1996-2015", "2016-2025")}}
    return table, local, numbers


# ---------------------------------------------------------------- Figure 10
def plot_benchmarks(local: pl.DataFrame, H_single: float, tau, psi, curves: dict, errors: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.32})

    # (a) local H by range of maturities: median and interquartile range, two eras side by side
    labels = [label for _, _, label in LOCAL_H_RANGES]
    x = np.arange(len(labels))
    for i, (era, colour, marker) in enumerate([("1996-2015", NAVY, "o"), ("2016-2025", BLUE, "s")]):
        q1, med, q3 = np.array([np.quantile(local.filter((pl.col("era") == era) & (pl.col("range") == label))["H"],
                                            [0.25, 0.5, 0.75]) for label in labels]).T
        xs = x + (i - 0.5) * 0.2
        ax1.errorbar(xs, med, yerr=[med - q1, q3 - med], fmt=marker, ms=4.5, color=colour, elinewidth=1.1, label=era)
        for xx, v in zip(xs, med):
            ax1.text(xx + (0.07 if i else -0.07), v, f"{v:.2f}", fontsize=7, color=colour, va="center",
                     ha="left" if i else "right")
    ax1.axhline(H_single, color=SKY, lw=1.0, ls="--", label=f"one power law, all maturities ({H_single:.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlim(-0.5, len(labels) - 0.5)
    ax1.set_ylim(0, 0.48)                       # room for the legend above the bars
    ax1.set_ylabel("local H")
    ax1.set_title("(a) implied H by range of maturities")
    ax1.legend(frameon=False, fontsize=7, loc="upper right")

    # (b) the representative day: the power law and the two stronger benchmarks
    t = np.geomspace(tau.min() * 0.9, tau.max() * 1.1, 200)
    for name, colour, ls in [("power law", NAVY, "-"), ("two-factor Bergomi", SKY, "--"),
                             ("rough + mean reversion", BLUE, ":")]:
        ax2.loglog(365 * t, curves[name](t), color=colour, lw=1.3, ls=ls, label=f"{name} {100 * errors[name]:.1f}%")
    ax2.loglog(365 * tau, psi, "o", ms=2.2, color=NAVY)
    log_ticks(ax2, "x", [7, 30, 91, 365], ["1w", "1m", "3m", "1y"])
    log_ticks(ax2, "y", [0.3, 0.5, 1])
    ax2.set_xlabel("maturity")
    ax2.set_ylabel("ATM skew ψ")
    ax2.set_title(f"(b) {EXAMPLE_DAY:%d %B %Y}: fits and errors")
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    save_figure(fig, "fig_benchmarks")


def main():
    set_style()
    points = skew_points(POINTS_FILE)
    table, local, numbers = analyse(points)
    table.write_csv(RESULTS_DIR / "benchmarks_monthly.csv")

    # the representative day: the four fits
    tau, psi = curve_on(points, EXAMPLE_DAY)
    curves = {name: fit_model(name, tau, psi)[1] for name in MODELS}
    errors = {name: log_error(psi, curve(tau)) for name, curve in curves.items()}
    numbers["example"] = {"day": str(EXAMPLE_DAY), "n_expiries": len(tau), "errors": errors}
    plot_benchmarks(local, numbers["all"]["H_power_law_median"], tau, psi, curves, errors)

    # robustness: the same analysis with a narrower parabola window
    numbers["robustness_window_1.0"] = analyse(skew_points(POINTS_FILE_ROBUST, WINDOW_SD_ROBUST))[2]

    save_results("benchmarks", numbers)
    a = numbers["all"]
    print(f"{a['n_month_ends']} month-ends; chosen by BIC: "
          + ", ".join(f"{m} {100 * s:.0f}%" for m, s in a["bic_share"].items())
          + f"; concave in {100 * a['share_concave']:.0f}% of {a['n_concavity']}")


if __name__ == "__main__":
    main()
