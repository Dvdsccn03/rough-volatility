"""Loading the two data sets and saving results."""
import datetime as dt
import json

import numpy as np
import polars as pl

from config import OPTIONS_FILE, RESULTS_DIR, RV_FILE, TRADING_DAYS


def load_realized_vol():
    """Daily S&P 500 realized volatility (annualised), with its dates."""
    rv = pl.read_csv(RV_FILE, try_parse_dates=True)
    dates = rv["date"].to_numpy()
    vol = np.sqrt(TRADING_DAYS * rv["rv5"].to_numpy())
    return dates, vol


def load_quotes(day: dt.date, min_days: int, max_days: int) -> pl.DataFrame:
    """All SPX option quotes on one day, with mid price and calendar days to expiry.

    We drop quotes with a zero bid or a crossed market. Some expiry dates have both a monthly
    series (settled at the open) and a weekly one (settled at the close); we keep the series
    with more strikes, so that each expiry date gives a single smile. If both have the same
    number of strikes we keep the monthly one, so that the choice does not depend on row order.
    """
    quotes = (
        pl.scan_parquet(OPTIONS_FILE)
        .filter(pl.col("date") == day)
        .filter((pl.col("best_bid") > 0) & (pl.col("best_offer") > pl.col("best_bid")))
        .with_columns(
            mid=(pl.col("best_bid") + pl.col("best_offer")) / 2,
            days=(pl.col("exdate") - pl.col("date")).dt.total_days(),
        )
        .filter(pl.col("days").is_between(min_days, max_days))
        .collect()
    )
    if quotes.is_empty():
        raise ValueError(f"no option quotes on {day}")

    counts = quotes.group_by(["exdate", "am_settlement"]).len()
    larger_series = (counts.sort(["len", "am_settlement"], descending=True, maintain_order=True)
                     .unique("exdate", keep="first", maintain_order=True))
    return quotes.join(larger_series.select("exdate", "am_settlement"), on=["exdate", "am_settlement"])


def month_ends() -> list:
    """Last trading day of every month in the option data."""
    dates = pl.scan_parquet(OPTIONS_FILE).select("date").unique().collect()
    last = dates.group_by(pl.col("date").dt.strftime("%Y-%m").alias("month")).agg(pl.col("date").max())
    return last.sort("date")["date"].to_list()


def save_results(name: str, numbers: dict):
    """Save the numbers quoted in the report to results/<name>.json."""
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(numbers, f, indent=2, default=float)


def load_results(name: str) -> dict:
    with open(RESULTS_DIR / f"{name}.json") as f:
        return json.load(f)
