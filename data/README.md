# Data

| file | content | source |
|---|---|---|
| `spx_rv5_oxfordman.csv` | daily 5-minute realized variance of the S&P 500 (`date`, `rv5`), 2000-2020 | Oxford-Man Institute Realized Library, as shipped in the CRAN package `rumidas` (the Oxford-Man site is offline) |
| `options_SPX_month_ends.parquet` | end-of-day SPX option quotes (bid, ask, strike, expiry, call/put, AM/PM settlement) on the last trading day of every month, 1996-2025 (356 days, 2.0 million quotes) | OptionMetrics IvyDB, via WRDS |

The analysis only uses month-end quotes, so the option file is the month-end subset of the full daily
OptionMetrics file (188 MB, too large for GitHub). It keeps every quote of those days, so all results are
identical to the ones computed on the full file. `make_month_end_subset.py` documents how it was made
(it needs the full file, which is not in this repository).

**Licence.** OptionMetrics data are licensed through WRDS to Bocconi users and may not be redistributed:
keep this repository **private** and share it only with the group.
