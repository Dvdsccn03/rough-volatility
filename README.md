# Is Volatility Rough?

Group project, Advanced Derivatives (20245), Bocconi University, A.Y. 2026/27

We test the claim of Gatheral, Jaisson and Rosenbaum (2018) that the volatility of equity indices behaves like a
fractional Brownian motion with Hurst exponent H around 0.1, using two independent data sets:

1. **S&P 500 realized volatility** (2000-2020): the mean squared change of log-volatility grows like Δ^0.29, so H = 0.145;
   two checks (correlation of consecutive changes, simulated paths) and a measurement-noise test.
2. **SPX option skew** (348 month-ends, 1996-2025): the rough power law τ^(H-1/2) fits the ATM skew term structure
   better than Heston in 78% of months, with a median implied H of 0.124.
3. **Stronger benchmarks** (Section 4.4): the skew bends on log axes in 95% of the month-ends with at
   least eight expiries, so the single power law (the
   simplest rough model) is rejected; roughness survives once mean reversion is added (median H = 0.20). But a two-factor
   Bergomi model, which is not rough, fits equally well (fast factor with a half-life of about 8 days), and the option data
   cannot tell the two apart. Option prices are therefore consistent with roughness but do not prove it on their own.

Taken together, the results suggest that the volatility of the S&P 500 is rough. The strongest evidence is realized volatility,
where none of the smooth models tested reproduces the estimate of H; Heston describes neither source.

This repository contains everything needed to reproduce every figure and number of the report.

## Quick start

```bash
git clone https://github.com/Dvdsccn03/rough-volatility.git
cd rough-volatility
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python code/run_all.py             # ~1 minute, uses the cached skew of every expiry
python code/run_all.py --fresh     # recomputes everything from the raw data (a few minutes)
```

Python 3.10 or later. Figures are written to `figures/` (PDF for LaTeX, PNG for Word), numbers to `results/*.json`.

## Layout

```
code/        the analysis (see below)
data/        the two data sets + where they come from (data/README.md)
figures/     every figure of the report, PDF and PNG
results/     every number quoted in the report (JSON), benchmarks_monthly.csv (the four fits at each month-end) and
             skew_points.csv, skew_points_w10.csv (cache: the skew of every expiry at the 356 month-ends, two windows)
report/      Is_Volatility_Rough.pdf (the report), rough_volatility.tex (LaTeX source)
```

| file | content |
|---|---|
| `code/config.py` | paths and every parameter (horizons, windows, filters): change things here |
| `code/data.py` | loading realized volatility and option quotes, saving results |
| `code/roughness.py` | exact fBm simulation (Cholesky), estimator of H, lag-1 correlation |
| `code/options.py` | put-call parity (forward and discount factor), Black implied vol, ATM skew, rough and Heston fits, the cached skew of every month-end |
| `code/plotting.py` | figure style and colours |
| `code/theory_figures.py` | Section 2: Figures 1-2, Heston vs rough skew (`results/theory.json`) |
| `code/realized_vol.py` | Section 3: H from realized volatility, checks 1-3 (Figures 3-5, Tables 1-3) |
| `code/option_skew.py` | Section 4: H from the SPX skew, rough vs Heston (Figures 6-9, Table 4) |
| `code/benchmarks.py` | Section 4.4: the power law against two-factor Bergomi and rough + mean reversion; BIC, out-of-sample test, local H, robustness check (Figure 10, Table 5, `results/benchmarks.json`) |
| `code/run_all.py` | runs the four scripts in order |

`option_skew.py` uses the H saved by `realized_vol.py`, so run them in this order (`run_all.py` does).
`option_skew.py` and `benchmarks.py` read the same cached skew points (`options.skew_points`); `benchmarks.py` can be run on its own.

## Where each figure comes from

| report | file | script |
|---|---|---|
| Fig. 1 fBm paths | `fig_fbm_paths` | `theory_figures.py` |
| Fig. 2 skew term structure, rough vs Heston | `fig_response` | `theory_figures.py` |
| Fig. 3 S&P 500 realized volatility | `fig_vol` | `realized_vol.py` |
| Fig. 4 scaling regression | `fig_scaling` | `realized_vol.py` |
| Fig. 5 checks | `fig_checks` | `realized_vol.py` |
| Fig. 6 smile and parabola window | `fig_smile` | `option_skew.py` |
| Fig. 7 six month-ends | `fig_six_days` | `option_skew.py` |
| Fig. 8 share of months rough wins | `fig_wins` | `option_skew.py` |
| Fig. 9 implied H over time | `fig_H_history` | `option_skew.py` |
| Fig. 10 local H by maturity; four fits on 31 March 2025 | `fig_benchmarks` | `benchmarks.py` |

## Building the report

- **LaTeX**: `report/rough_volatility.tex` reads the figures from `../figures/`. Build with
  `pdflatex rough_volatility.tex` (twice) or `tectonic rough_volatility.tex`, or upload `report/` and `figures/` to Overleaf
  (keep the folder structure, or change `\graphicspath`).
