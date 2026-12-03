"""Section 4: does a rough model fit the SPX skew better than Heston?

At every month-end from 1996 to 2025 we measure the ATM skew of each expiry and fit two models to
psi(tau): the rough power law A tau^(H - 1/2) and the first-order Heston skew. Both have two
parameters and are fitted in logs. The month-end fits take a few minutes, so they are cached in
results/skew_monthly.csv (delete the file to recompute).
Run realized_vol.py first: its estimate of H is used in Figure 7.
Saves Figures 5-8 and results/option_skew.json.
"""
import datetime as dt
import os
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from config import MAX_SHORTEST_DAYS, MIN_EXPIRIES, MIN_LONGEST_TAU, MONTHLY_FILE
from data import load_quotes, load_results, month_ends, save_results
from options import (black_price, fit_heston, fit_parabola, fit_power_law, forward_and_discount,
                     heston_skew, implied_vol, month_end_fit, skew_term_structure, smiles)
from plotting import BLUE, MID, NAVY, PALE, SKY, log_ticks, save_figure, set_style


def monthly_fits() -> pl.DataFrame:
    """Fits at every month-end (computed in parallel the first time, then read from the cache)."""
    if not MONTHLY_FILE.exists():
        with Pool(min(8, os.cpu_count() or 1)) as pool:
            rows = pool.map(month_end_fit, month_ends())
        pl.DataFrame([r for r in rows if r is not None], infer_schema_length=None).write_csv(MONTHLY_FILE)
    return pl.read_csv(MONTHLY_FILE, try_parse_dates=True, infer_schema_length=None)


def usable(months: pl.DataFrame) -> pl.DataFrame:
    """Month-ends with enough expiries, covering both short and long maturities."""
    return months.filter((pl.col("n_expiries") >= MIN_EXPIRIES)
                         & (pl.col("shortest_days") <= MAX_SHORTEST_DAYS)
                         & (pl.col("longest_tau") >= MIN_LONGEST_TAU))


def parity_check(day: dt.date, F: float, D: float, tau: float, atm_vol: float) -> dict:
    """How plausible are the discount factors from put-call parity on `day`?

    Reports the implied rates -log(D)/tau by expiry, and how much the 30-day ATM implied vol
    changes if D is off by 0.003.
    """
    quotes = load_quotes(day, 7, 640)
    days, rates = [], []
    for (expiry,), q in quotes.group_by(["exdate"], maintain_order=True):
        _, D_expiry = forward_and_discount(q)
        if not np.isnan(D_expiry):
            days.append(q["days"][0])
            rates.append(-np.log(D_expiry) / (q["days"][0] / 365))
    days, rates = np.array(days), np.array(rates)

    # undiscounted ATM call price, then re-invert it with a discount factor 0.003 lower
    price = black_price(F, F, tau, atm_vol, True)
    vol_with_error = implied_vol(price * D / (D - 0.003), F, F, tau, True)
    return {"rate_min_beyond_3m": rates[days > 90].min(), "rate_max_beyond_3m": rates[days > 90].max(),
            "rate_median_beyond_3m": np.median(rates[days > 90]),
            "iv_change_for_D_error_0.003": float(vol_with_error) - atm_vol}


def plot_smile(smile: pl.DataFrame, window: float, a: float, b: float, c: float):
    """Appendix figure: the 30-day smile and the parabola fitted inside the window."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    shown = smile.filter(pl.col("k").is_between(-0.25, 0.1))
    ax.axvspan(-window, window, color=PALE, alpha=0.5, lw=0, zorder=0)
    ax.plot(shown["k"], 100 * shown["iv"], "o", ms=1.8, color=SKY)
    k = np.linspace(-window, window, 50)
    ax.plot(k, 100 * (a + b * k + c * k ** 2), color=NAVY, lw=1.5)
    ax.text(window - 0.003, 100 * a + 9, f"window ±{window:.3f}\nslope at k = 0: {b:.2f}",
            ha="right", fontsize=8, color=NAVY)
    ax.set_xlabel("log-moneyness k = log(K/F)")
    ax.set_ylabel("implied volatility, %")
    save_figure(fig, "fig_smile")


def plot_wins_by_year(good: pl.DataFrame) -> dict:
    """Share of month-ends in each year in which the rough fit has the smaller error."""
    by_year = (good.with_columns(year=pl.col("date").dt.year(),
                                 rough_better=(pl.col("error_rough") < pl.col("error_heston")))
               .group_by("year").agg(pl.col("rough_better").mean(), pl.len()).sort("year"))
    years, share = by_year["year"].to_numpy(), by_year["rough_better"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(years, 100 * share, color=BLUE, width=0.75)
    ax.axhline(50, color="0.6", lw=0.8, ls="--")
    ax.text(years[-1] + 0.6, 52, "50%", color="0.45", fontsize=8, va="bottom")
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% of months rough fits better")
    save_figure(fig, "fig_wins")
    return {"years_rough_majority": int((share > 0.5).sum()), "n_years": len(years),
            "years_heston_majority": years[share < 0.5].tolist()}


SIX_DAYS = [(dt.date(2008, 10, 31), "financial crisis"), (dt.date(2011, 8, 31), "US downgrade"),
            (dt.date(2013, 6, 28), "taper tantrum"), (dt.date(2017, 6, 30), "calm market"),
            (dt.date(2020, 3, 31), "COVID crash"), (dt.date(2025, 3, 31), "representative day")]


def six_days() -> list:
    """Skew term structure and both fits on six month-ends in different markets."""
    out = []
    for day, label in SIX_DAYS:
        ts = skew_term_structure(day)
        tau, psi = ts["tau"].to_numpy(), ts["psi"].to_numpy()
        rough, heston = fit_power_law(tau, psi), fit_heston(tau, psi)
        atm_1m = np.interp(np.log(30 / 365), np.log(tau), ts["atm_iv"].to_numpy())
        out.append({"day": day, "label": label, "tau": tau, "psi": psi, "rough": rough, "heston": heston,
                    "atm_1m": atm_1m})
    return out


def plot_six_days(days: list):
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.4), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.38, "wspace": 0.12})
    for ax, d in zip(axes.flat, days):
        tau, psi, rough, heston = d["tau"], d["psi"], d["rough"], d["heston"]
        t = np.geomspace(tau.min() * 0.9, tau.max() * 1.1, 200)
        ax.loglog(365 * t, heston_skew(t, heston["c"], heston["kappa"]), color=SKY, lw=1.4, ls="--")
        ax.loglog(365 * t, rough["A"] * t ** (rough["H"] - 0.5), color=BLUE, lw=1.2)
        ax.loglog(365 * tau, psi, "o", ms=2.2, color=NAVY)
        ax.set_title(f"{d['day']:%d %b %Y}, {d['label']}", fontsize=8)
        ax.text(0.97, 0.95, f"H = {rough['H']:.2f}\nrough {100 * rough['error']:.1f}%\nHeston {100 * heston['error']:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=NAVY)
        ax.set_ylim(0.12, 4)
        log_ticks(ax, "x", [7, 30, 91, 365], ["1w", "1m", "3m", "1y"])
        log_ticks(ax, "y", [0.2, 0.5, 1, 2])
    for ax in axes[1]:
        ax.set_xlabel("maturity")
    for ax in axes[:, 0]:
        ax.set_ylabel("ATM skew ψ")
    save_figure(fig, "fig_six_days")


def plot_H_history(dates, H, H_realized):
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.plot(dates, H, color=BLUE, lw=0.9)
    ax.axhline(0.5, color=SKY, lw=1.1, ls="--")
    ax.axhline(H_realized, color=NAVY, lw=1.1, ls=":")
    ax.text(dates[2], 0.515, "Brownian motion, H = 0.5", color=MID, fontsize=8)
    ax.text(dates[-1], -0.12, f"realized volatility, H = {H_realized:.3f}", ha="right", fontsize=8, color=NAVY)
    ax.set_ylim(-0.15, 0.6)
    ax.set_ylabel("option-implied H")
    save_figure(fig, "fig_H_history")


def main():
    set_style()
    months = monthly_fits()
    good = usable(months)
    H = good["H"].to_numpy()
    error_rough = good["error_rough"].to_numpy()
    error_heston = good["error_heston"].to_numpy()
    H_realized = load_results("realized_vol")["H"]

    # ---- a representative day: the month-end since 2015 whose H is closest to the median
    recent = good.filter(pl.col("date") >= dt.date(2015, 1, 1))
    day = recent.sort((pl.col("H") - np.median(H)).abs())["date"][0]
    ts = skew_term_structure(day)
    tau, psi = ts["tau"].to_numpy(), ts["psi"].to_numpy()
    rough, heston = fit_power_law(tau, psi), fit_heston(tau, psi)

    one_month = ts.sort((pl.col("days") - 30).abs()).row(0, named=True)
    smile = smiles(day).filter(pl.col("exdate") == one_month["exdate"])
    a, b, c, n_strikes = fit_parabola(smile["k"].to_numpy(), smile["iv"].to_numpy(), one_month["window"])
    F, D = smile["F"][0], smile["D"][0]
    parity = parity_check(day, F, D, one_month["tau"], a)
    print(f"representative day {day}: H = {rough['H']:.3f}, error rough {rough['error']:.3f}, "
          f"Heston {heston['error']:.3f}")

    plot_smile(smile, one_month["window"], a, b, c)
    days6 = six_days()
    plot_six_days(days6)
    wins = plot_wins_by_year(good)
    plot_H_history(good["date"].to_numpy(), H, H_realized)

    # ---- summary statistics over all month-ends
    episode = (pl.col("date") >= dt.date(2022, 7, 1)) & (pl.col("date") <= dt.date(2023, 12, 31))
    in_episode = good.filter(episode)
    results = {
        "example": {"day": str(day), "smile_days": one_month["days"], "F": F, "D": D,
                    "window": one_month["window"], "n_strikes": n_strikes, "atm_iv": a, "psi": abs(b),
                    "n_expiries": len(tau), "shortest_days": int(ts["days"].min()), "longest_days": int(ts["days"].max()),
                    "psi_shortest": psi[0], "psi_1y": np.exp(np.interp(0, np.log(tau), np.log(psi))),
                    "H": rough["H"], "r2": rough["r2"], "error_rough": rough["error"],
                    "error_heston": heston["error"], "kappa": heston["kappa"],
                    "half_life_days": heston["half_life_days"]},
        "windows": {str(d): ts.sort((pl.col("days") - d).abs()).select("days", "atm_iv", "window", "n_strikes", "psi").row(0, named=True)
                    for d in (7, 30, 365)},
        "parity": parity,
        "n_month_ends": months.height, "n_used": good.height,
        "first": str(good["date"][0]), "last": str(good["date"][-1]),
        "H_median": np.median(H), "H_mean": H.mean(),
        "H_p10": np.quantile(H, 0.1), "H_p90": np.quantile(H, 0.9),
        "share_H_below_0.25": np.mean(H < 0.25), "share_H_below_0.5": np.mean(H < 0.5),
        "r2_median": good["r2"].median(), "share_r2_above_0.9": np.mean(good["r2"].to_numpy() > 0.9),
        "share_rough_better": np.mean(error_rough < error_heston),
        "error_rough_median": np.median(error_rough), "error_heston_median": np.median(error_heston),
        "H_realized": H_realized,
        "episode_2022_23": {"n": in_episode.height, "H_median": in_episode["H"].median(),
                            "r2_median": in_episode["r2"].median(),
                            "share_rough_better": np.mean(in_episode["error_rough"].to_numpy()
                                                          < in_episode["error_heston"].to_numpy())},
        "wins_by_year": wins,
        "negative_H": {"n_months": int((H < 0).sum()), "min": H.min(),
                       "max_expiries": int(good.filter(pl.col("H") < 0)["n_expiries"].max()),
                       "min_shortest_days": int(good.filter(pl.col("H") < 0)["shortest_days"].min())},
        "six_days": [{"day": str(d["day"]), "label": d["label"], "n_expiries": len(d["tau"]),
                      "atm_vol_1m": d["atm_1m"], "psi_shortest": d["psi"][0], "psi_longest": d["psi"][-1],
                      "H": d["rough"]["H"], "r2": d["rough"]["r2"], "error_rough": d["rough"]["error"],
                      "error_heston": d["heston"]["error"], "kappa": d["heston"]["kappa"]} for d in days6],
        "H_median_by_year": {year: good.filter(pl.col("date").dt.year() == year)["H"].median()
                             for year in (2022, 2023, 2024, 2025)},
    }
    save_results("option_skew", results)
    print(f"{good.height} month-ends: median H {np.median(H):.3f}, "
          f"rough better in {100 * results['share_rough_better']:.0f}% of months")


if __name__ == "__main__":
    main()
