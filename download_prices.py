"""Refresh the daily USD adjusted-close snapshot from Yahoo Finance."""
import json
import subprocess
from pathlib import Path

import pandas as pd

ASSETS = ["SPY", "EFA", "IEF", "GLD", "VNQ"]
PRICE_FILE = Path(__file__).with_name("prices.csv")


def download():
    columns = {}
    for symbol in [*ASSETS, "BIL"]:
        # UTC midnight bounds, 2005-01-01 inclusive to 2026-01-01 exclusive.
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               "?period1=1104537600&period2=1767225600&interval=1d")
        raw = subprocess.check_output(["curl", "-A", "Mozilla/5.0", "--retry", "3", "-fsSL", url])
        chart = json.loads(raw)["chart"]["result"][0]
        dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True).normalize().tz_localize(None)
        columns[symbol] = pd.Series(chart["indicators"]["adjclose"][0]["adjclose"], index=dates)
    prices = pd.DataFrame(columns).sort_index()
    if prices.index.has_duplicates or prices[ASSETS].isna().any().any() or (
        prices.loc["2008":, "BIL"].isna().any() or (prices <= 0).any().any()
        or prices.index[0] != pd.Timestamp("2005-01-03")
        or prices.index[-1] != pd.Timestamp("2025-12-31")
    ):
        raise ValueError("Incomplete daily price history")
    prices.to_csv(PRICE_FILE, index_label="Date", float_format="%.8f")


if __name__ == "__main__":
    download()
