"""How options_SPX_month_ends.parquet was made from the full OptionMetrics file (not in the repository).

    python data/make_month_end_subset.py path/to/options_SPX.parquet
"""
import sys
from pathlib import Path

import polars as pl

full = pl.scan_parquet(sys.argv[1])
dates = full.select("date").unique().collect()
month_ends = dates.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("date").max())["date"]
(full.filter(pl.col("date").is_in(month_ends.implode()))
     .collect()
     .write_parquet(Path(__file__).parent / "options_SPX_month_ends.parquet", compression="zstd", compression_level=19))
