"""Quarterly walk-forward comparison on a fixed ETF universe."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_prices import ASSETS, PRICE_FILE
from optimizers import targets

REGIMES = {"2009–2019": (2009, 2019), "2020–2021": (2020, 2021),
           "2022": (2022, 2022), "2023–2025": (2023, 2025)}


def backtest(prices, views):
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Expected unique dates in ascending order")
    if (not np.isfinite(prices[ASSETS]).all().all()
            or not np.isfinite(prices.loc["2008":, "BIL"]).all() or (prices <= 0).any().any()):
        raise ValueError("Expected complete positive prices")
    returns = prices.pct_change(fill_method=None)
    oos = returns.loc["2009":"2025"]
    paths, trades, holdings = [], [], {}
    for _, quarter in oos.groupby(oos.index.to_period("Q")):
        i = returns.index.get_loc(quarter.index[0])
        # Trade at the previous close using information through the close before that.
        history = returns[ASSETS].iloc[i-757:i-1]
        if len(history) != 756 or history.isna().any().any():
            raise ValueError("Need 756 complete observations before execution")
        growth = (1 + quarter[ASSETS]).cumprod().to_numpy()
        daily = {}
        for method, target in targets(history, views).items():
            turnover = np.abs(target - holdings[method]).sum() / 2 if method in holdings else 0
            trades.append([quarter.index[0], returns.index[i-1], method, turnover, *target])
            positions = growth * target
            wealth = positions.sum(axis=1)
            daily[method] = wealth / np.r_[1, wealth[:-1]] - 1
            holdings[method] = positions[-1] / wealth[-1]
        paths.append(pd.DataFrame(daily, index=quarter.index))
    return pd.concat(paths), pd.DataFrame(trades, columns=[
        "first_return", "trade_date", "method", "turnover", *ASSETS])


def summarize(daily, trades, cash):
    records = []
    periods = {"Full sample": (2009, 2025), **REGIMES}
    for period, (start, end) in periods.items():
        frame = daily.loc[str(start):str(end)]
        traded = trades.loc[trades.first_return.dt.year.between(start, end)]
        for method, r in frame.items():
            excess = r - cash.loc[r.index]
            wealth = np.r_[1., (1 + r).cumprod()]
            drawdown = wealth / np.maximum.accumulate(wealth) - 1
            records.append([period, method, np.sqrt(252) * excess.mean() / excess.std(),
                            drawdown.min(), traded.loc[traded.method == method, "turnover"].sum()
                            / (end-start+1)])
    return pd.DataFrame(records, columns=["period", "method", "Sharpe", "max_drawdown", "annual_turnover"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=Path(__file__).with_name("views.json"))
    args = parser.parse_args()
    prices = pd.read_csv(PRICE_FILE, index_col="Date", parse_dates=True)
    daily, trades = backtest(prices, json.loads(args.views.read_text()))
    if len(daily.index.to_period("Q").unique()) != 68 or daily.index[-1] != pd.Timestamp("2025-12-31"):
        raise ValueError("Incomplete 17-year comparison")
    metrics = summarize(daily, trades, prices.BIL.pct_change(fill_method=None))
    out = Path("results")
    out.mkdir(exist_ok=True)
    daily.to_csv(out / "daily_returns.csv")
    trades.to_csv(out / "rebalances.csv", index=False)
    metrics.to_csv(out / "comparison.csv", index=False)
    print(metrics.round(4).to_string(index=False))
