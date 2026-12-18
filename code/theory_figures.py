"""Section 2: the two theory figures.

Figure 1: fBm paths with H = 0.1, 0.5 and 0.9 from the same random numbers.
Figure 2: the ATM skew against maturity, rough (tau^(H - 1/2)) against Heston.
"""
import matplotlib.pyplot as plt
import numpy as np

from options import fit_heston, heston_skew
from data import save_results
from plotting import BLUE, MID, NAVY, SKY, log_ticks, save_figure, set_style
from roughness import simulate_fbm

N_STEPS = 1000
SEED = 7
H_ROUGH = 0.1
KAPPA = 2.0          # Heston mean-reversion speed: half-life of a shock = ln 2 / 2 years = 4 months


def plot_fbm_paths():
    time = np.linspace(0, 1, N_STEPS + 1)
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 3.4), sharex=True, gridspec_kw={"hspace": 0.15})
    for ax, H, color in zip(axes, [0.1, 0.5, 0.9], [NAVY, MID, SKY]):
        path = simulate_fbm(N_STEPS, H, seeds=[SEED], step=1 / N_STEPS)[0]
        ax.plot(time, path, color=color, lw=0.8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(f"H = {H}", rotation=0, ha="right", va="center", fontsize=8.5)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False)
    axes[-1].set_xlabel("time")
    save_figure(fig, "fig_fbm_paths")


def best_heston_to_rough():
    """Fit the Heston skew (both parameters) to a rough skew tau^(H - 1/2) on the maturities of our data,
    7 days to 1.75 years, exactly as the two models are fitted to the SPX skews in Section 4."""
    tau_fit = np.geomspace(7 / 365, 1.75, 60)
    return fit_heston(tau_fit, tau_fit ** (H_ROUGH - 0.5))


def plot_skew_shapes(heston):
    """Rough skew tau^(H - 1/2), scaled to 1 at one year, and the best Heston curve fitted to it."""
    tau = np.geomspace(1 / 365, 2, 300)
    skew_rough = tau ** (H_ROUGH - 0.5)
    skew_heston = heston_skew(tau, heston["c"], heston["kappa"])

    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    ax.axvspan(7, 365 * 1.75, color="0.95", lw=0, zorder=0)
    ax.loglog(365 * tau, skew_heston, color=SKY, lw=1.6, ls="--")
    ax.loglog(365 * tau, skew_rough, color=BLUE, lw=1.5)
    ax.text(20, 7.0, f"rough (H = {H_ROUGH}): straight line", color=BLUE, fontsize=8)
    ax.text(1.2, 0.62, f"best Heston fit (κ = {heston['kappa']:.1f}):\nflat, then falls", color=MID, fontsize=8)
    log_ticks(ax, "x", [1, 7, 30, 365], ["1d", "1w", "1m", "1y"])
    log_ticks(ax, "y", [0.3, 1, 3, 10])
    ax.set_xlabel("maturity τ (log scale)")
    ax.set_ylabel("ATM skew, relative to one year (log scale)")
    save_figure(fig, "fig_response")


def heston_numbers() -> dict:
    """How much steeper is the one-week skew than the one-year skew, in Heston and in the rough model?"""
    from scipy.optimize import brentq

    def ratio(kappa):
        return heston_skew(1 / 52, 1.0, kappa) / heston_skew(1.0, 1.0, kappa)

    kappa_for_4 = brentq(lambda k: ratio(k) - 4.0, 0.5, 50)
    return {"kappa": KAPPA, "half_life_days": np.log(2) / KAPPA * 365,
            "ratio_1w_1y_heston": ratio(KAPPA), "ratio_1w_1y_rough": 52 ** (0.5 - H_ROUGH),
            "kappa_for_ratio_4": kappa_for_4, "half_life_days_for_ratio_4": np.log(2) / kappa_for_4 * 365,
            "ratio_1d_1w_heston_at_that_kappa": heston_skew(1 / 365, 1.0, kappa_for_4) / heston_skew(1 / 52, 1.0, kappa_for_4)}


def main():
    set_style()
    heston = best_heston_to_rough()
    numbers = heston_numbers()
    numbers["best_heston_to_rough"] = {"kappa": heston["kappa"], "half_life_days": heston["half_life_days"],
                                       "error": heston["error"]}
    save_results("theory", numbers)
    plot_fbm_paths()
    plot_skew_shapes(heston)


if __name__ == "__main__":
    main()
