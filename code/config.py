"""Paths and parameters used throughout the project."""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

OPTIONS_FILE = DATA_DIR / "options_SPX_month_ends.parquet"  # OptionMetrics SPX quotes, 1996-2025, month-ends only (see data/README.md)
RV_FILE = DATA_DIR / "spx_rv5_oxfordman.csv"           # Oxford-Man 5-minute realized variance, 2000-2020
MONTHLY_FILE = RESULTS_DIR / "skew_monthly.csv"        # cache of the month-end skew fits (slow to compute)

FIG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- realized volatility (Section 3)
TRADING_DAYS = 252
LAGS = np.arange(1, 51)                      # horizons Delta = 1, ..., 50 trading days
H_SIMULATION = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
N_SIMULATED_PATHS = 20
# sampling error of log realized volatility from 78 five-minute returns: sd(log RV) = sqrt(2/78) = 0.16,
# so sd(log sigma) = 0.16 / 2 = 0.08 (constant volatility within the day)
NOISE_REALISTIC = 0.08

# ---------------------------------------------------------------- option skew (Section 4)
MIN_DAYS = 7                  # shortest expiry used, in calendar days
MAX_DAYS = 638                # longest expiry used (1.75 years)
PARITY_BAND = 0.10            # strikes within +-10% of the forward enter the parity regression
PILOT_WINDOW = 0.08           # |k| window of the first parabola, used only to get the ATM vol
WINDOW_SD = 1.5               # final window: |k| < 1.5 sigma_ATM sqrt(tau)
MIN_STRIKES = 5               # minimum number of strikes in a parabola fit

# a month-end is used if it has enough expiries with a skew, covering short and long maturities
MIN_EXPIRIES = 6
MAX_SHORTEST_DAYS = 45
MIN_LONGEST_TAU = 0.5
