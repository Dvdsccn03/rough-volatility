"""Section 3: is S&P 500 realized volatility rough?

1. Estimate H from the regression of log m(Delta) on log Delta (slope = 2H).
2. Check 1: the correlation of consecutive daily changes against 2^(2H-1) - 1.
3. Check 2: run the same estimator on simulated fBm paths with known H.
Saves Figures 2-4 and results/realized_vol.json.
"""
import matplotlib.pyplot as plt
import numpy as np

from config import H_SIMULATION, LAGS, N_SIMULATED_PATHS, NOISE_REALISTIC
from data import load_realized_vol, save_results
from plotting import BLUE, MID, NAVY, SKY, log_ticks, save_figure, set_style
from roughness import estimate_hurst, fbm_lag1_correlation, lag1_correlation, simulate_fbm


def simulation_check(n_days: int, vol_of_vol: float) -> dict:
    """Estimate H on simulated fBm paths of the same length and daily vol-of-vol as the data."""
    results = {}
    for H in H_SIMULATION:
        paths = vol_of_vol * simulate_fbm(n_days - 1, H, seeds=range(N_SIMULATED_PATHS))
        estimates = [estimate_hurst(path, LAGS)["H"] for path in paths]
        results[H] = {"mean": np.mean(estimates), "sd": np.std(estimates)}
        print(f"true H = {H:.2f}: mean estimate {results[H]['mean']:.4f}, sd {results[H]['sd']:.4f}")
    return results


def noisy_path(n: int, seed: int, noise_sd: float, change_var: float, phi: float = 1.0, level_var: float = 0.0):
    """Observed log-volatility = true log-volatility + independent measurement noise.

    phi = 1: the true log-volatility is a Brownian motion (H = 1/2) whose daily changes have variance
    change_var - 2 noise_sd^2, so that the observed daily changes have variance change_var, as in the data.
    phi < 1: the true log-volatility is a mean-reverting AR(1) (Heston-like) with stationary variance
    level_var - noise_sd^2, so that the observed series has variance level_var.
    """
    rng = np.random.default_rng(seed)
    noise = noise_sd * rng.standard_normal(n)
    if phi == 1.0:
        steps = np.sqrt(change_var - 2 * noise_sd ** 2) * rng.standard_normal(n - 1)
        return np.concatenate([[0.0], np.cumsum(steps)]) + noise
    sd_true = np.sqrt(level_var - noise_sd ** 2)
    shocks = sd_true * np.sqrt(1 - phi ** 2) * rng.standard_normal(n)
    z = np.empty(n)
    z[0] = sd_true * rng.standard_normal()
    for t in range(1, n):
        z[t] = phi * z[t - 1] + shocks[t]
    return z + noise


def calibrate_mean_reversion_and_noise(change_var: float, level_var: float, rho: float):
    """AR(1) + noise matching the data's variance of daily changes, variance of log-volatility and lag-1
    correlation of changes. For an AR(1) with stationary variance v plus noise with variance s2:
      var of daily change = 2 v (1 - phi) + 2 s2,   var of level = v + s2,
      covariance of consecutive changes = -v (1 - phi)^2 - s2.
    The first two give v as a function of phi; we then solve the third for phi."""
    from scipy.optimize import brentq

    def v(phi):
        return (2 * level_var - change_var) / (2 * phi)

    def gap(phi):
        s2 = level_var - v(phi)
        return (-v(phi) * (1 - phi) ** 2 - s2) / change_var - rho

    phi = brentq(gap, 0.5, 0.9999)
    return phi, np.sqrt(level_var - v(phi))


def noise_check(n_days: int, change_var: float, level_var: float, rho: float) -> dict:
    """Can a smooth (Brownian or mean-reverting) volatility plus measurement noise look rough?"""
    phi, noise_matched = calibrate_mean_reversion_and_noise(change_var, level_var, rho)
    rho_bm = -rho * change_var                                    # noise variance that matches rho for a Brownian vol
    scenarios = {
        "brownian_noise_realistic": dict(noise_sd=NOISE_REALISTIC, phi=1.0),
        "brownian_noise_matching_corr": dict(noise_sd=np.sqrt(rho_bm), phi=1.0),
        "mean_reverting_noise_matching_all": dict(noise_sd=noise_matched, phi=phi),
    }
    out = {}
    for name, sc in scenarios.items():
        H, corr, growth = [], [], []
        for seed in range(N_SIMULATED_PATHS):
            y = noisy_path(n_days, seed, sc["noise_sd"], change_var, sc["phi"], level_var)
            fit = estimate_hurst(y, LAGS)
            H.append(fit["H"])
            corr.append(lag1_correlation(np.diff(y)))
            growth.append(fit["m"][-1] / fit["m"][0])
        out[name] = {"noise_sd": sc["noise_sd"], "noise_share_of_daily_var": 2 * sc["noise_sd"] ** 2 / change_var,
                     "phi": sc["phi"], "half_life_days": np.log(0.5) / np.log(sc["phi"]) if sc["phi"] < 1 else None,
                     "H_mean": np.mean(H), "H_sd": np.std(H), "corr_mean": np.mean(corr), "growth_mean": np.mean(growth)}
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[name].items()})
    return out


def plot_volatility(dates, vol):
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    ax.plot(dates, 100 * vol, color=BLUE, lw=0.35)
    ax.set_yscale("log")
    ax.set_ylim(2, 150)
    log_ticks(ax, "y", [2, 5, 10, 20, 50, 100])
    ax.set_ylabel("volatility, % per year")
    save_figure(fig, "fig_vol")


def plot_scaling(fit):
    m = fit["m"]
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    ax.loglog(LAGS, m[0] * LAGS, color=SKY, lw=1.2, ls="--")                       # Brownian: slope 1
    ax.loglog(LAGS, np.exp(fit["intercept"]) * LAGS ** fit["slope"], color=BLUE, lw=1.4)
    ax.loglog(LAGS, m, "o", ms=3, color=NAVY)
    ax.text(13, m[0] * 13 * 1.25, "Brownian motion: slope 1", color=MID, fontsize=8, ha="right")
    ax.text(48, 0.14, f"S&P 500: slope {fit['slope']:.2f}, H = {fit['H']:.3f}", color=NAVY, fontsize=8, ha="right")
    log_ticks(ax, "x", [1, 2, 5, 10, 20, 50])
    log_ticks(ax, "y", [0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xlabel("horizon Δ, trading days")
    ax.set_ylabel("mean squared change of log volatility")
    save_figure(fig, "fig_scaling")


def plot_checks(changes, rho_measured, rho_predicted, simulation):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={"wspace": 0.35})

    # (a) today's change against tomorrow's; with equal variances the OLS slope is the correlation
    left.scatter(changes[:-1], changes[1:], s=1.2, color=SKY, alpha=0.5, lw=0)
    x = np.array([-1.3, 1.3])
    left.plot(x, rho_measured * x, color=NAVY, lw=1.3)
    left.axhline(0, color="0.7", lw=0.4)
    left.axvline(0, color="0.7", lw=0.4)
    left.set_xlim(-1.3, 1.3)
    left.set_ylim(-1.3, 1.3)
    left.text(1.25, 1.15, f"measured  {rho_measured:.3f}\npredicted  {rho_predicted:.3f}",
              ha="right", va="top", fontsize=8, color=NAVY)
    left.set_xlabel("change on day t")
    left.set_ylabel("change on day t + 1")
    left.set_title("(a) Consecutive daily changes")

    # (b) estimated against true H, with +-2 standard deviations across paths
    true_H = list(simulation)
    means = [simulation[H]["mean"] for H in true_H]
    sds = [simulation[H]["sd"] for H in true_H]
    right.plot([0, 0.55], [0, 0.55], color=SKY, lw=1, ls="--")
    right.errorbar(true_H, means, yerr=2 * np.array(sds), fmt="o", ms=4, color=NAVY,
                   ecolor=MID, elinewidth=1.2, capsize=2.5)
    right.set_xlim(0, 0.55)
    right.set_ylim(0, 0.55)
    right.set_xlabel("true H")
    right.set_ylabel("estimated H")
    right.set_title("(b) Estimator on simulated paths")
    save_figure(fig, "fig_checks")


def main():
    set_style()
    dates, vol = load_realized_vol()
    log_vol = np.log(vol)
    changes = np.diff(log_vol)
    vol_of_vol = np.std(changes)

    # the regression
    fit = estimate_hurst(log_vol, LAGS)
    print(f"slope {fit['slope']:.4f}, H = {fit['H']:.4f}, R2 = {fit['r2']:.3f}")
    fit_gjr = estimate_hurst(log_vol, LAGS, all_starts=True)      # GJR's version, for comparison only
    print(f"averaging over all starting days (GJR): H = {fit_gjr['H']:.4f}, R2 = {fit_gjr['r2']:.3f}")

    # check 1
    rho_measured = lag1_correlation(changes)
    rho_predicted = fbm_lag1_correlation(fit["H"])
    print(f"correlation of consecutive changes: measured {rho_measured:.3f}, predicted {rho_predicted:.3f}")

    # check 2
    simulation = simulation_check(len(log_vol), vol_of_vol)

    # check 3: measurement noise
    noise = noise_check(len(log_vol), np.mean(changes ** 2), np.var(log_vol), rho_measured)
    two_day = np.mean((log_vol[2:] - log_vol[:-2]) ** 2)              # all overlapping two-day changes

    plot_volatility(dates, vol)
    plot_scaling(fit)
    plot_checks(changes, rho_measured, rho_predicted, simulation)

    # practical reading of the regression: typical move of volatility at a few horizons
    horizons = {}
    for lag in (1, 5, 20, 50):
        m = fit["m"][lag - 1]
        horizons[lag] = {"n_changes": len(np.diff(log_vol[::lag])), "m": m, "typical_move": np.sqrt(m),
                         "typical_move_brownian": np.sqrt(fit["m"][0] * lag)}
    # one change as an example: from the first day to five trading days later
    example_change = {"date_0": str(dates[0])[:10], "vol_0": vol[0], "x_0": log_vol[0],
                      "date_5": str(dates[5])[:10], "vol_5": vol[5], "x_5": log_vol[5],
                      "change": log_vol[5] - log_vol[0], "relative_change": vol[5] / vol[0] - 1}

    save_results("realized_vol", {
        "intercept": fit["intercept"], "vol_of_vol_from_intercept": np.exp(fit["intercept"] / 2),
        "horizons": {str(k): v for k, v in horizons.items()}, "example_change": example_change,
        "n_days": len(vol), "start": str(dates[0])[:10], "end": str(dates[-1])[:10],
        "vol_median": np.median(vol), "vol_min": vol.min(), "vol_max": vol.max(),
        "vol_of_vol_daily": vol_of_vol,
        "slope": fit["slope"], "H": fit["H"], "r2": fit["r2"],
        "H_all_starting_days": fit_gjr["H"], "r2_all_starting_days": fit_gjr["r2"],
        "fitted_growth_1_to_50_days": 50 ** fit["slope"],
        "noise_check": noise, "growth_data": fit["m"][-1] / fit["m"][0],
        "m2_overlapping": two_day, "rho_from_m1_m2": two_day / (2 * np.mean(changes ** 2)) - 1,
        "rho_measured": rho_measured, "rho_predicted": rho_predicted, "n_pairs": len(changes) - 1,
        "simulation": {str(H): v for H, v in simulation.items()},
        "simulation_max_bias": max(abs(v["mean"] - H) for H, v in simulation.items()),
    })


if __name__ == "__main__":
    main()
