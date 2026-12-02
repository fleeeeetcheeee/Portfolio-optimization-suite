import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from backtest import ASSETS, PRICE_FILE, backtest, summarize
from optimizers import hrp, posterior, targets


class PortfolioChecks(unittest.TestCase):
    def test_optimizer_invariants(self):
        rng = np.random.default_rng(12)
        history = pd.DataFrame(rng.normal(size=(756, 5)) * np.linspace(.005, .02, 5), columns=ASSETS)
        portfolios = targets(history, [])
        for w in portfolios.values():
            self.assertTrue(np.all(w >= 0))
            self.assertAlmostEqual(w.sum(), 1)
        cov = LedoitWolf().fit(history).covariance_
        w = portfolios["ERC"]
        np.testing.assert_allclose(w * (cov @ w) / (w @ cov @ w), .2, atol=1e-4)
        np.testing.assert_allclose(portfolios["Black-Litterman"], .2, atol=1e-5)
        np.testing.assert_allclose(hrp(np.diag([1., 4.])), [.8, .2])

    def test_view_confidence(self):
        cov = np.diag([.04, .01])
        for c in (0, .5, 1):
            view = {"exposure": {"A": 1, "B": -1}, "annual_excess_return": .09, "confidence": c}
            mu = posterior(cov, ["A", "B"], [view], 3)
            self.assertAlmostEqual(mu[0] - mu[1], (1-c)*.045 + c*.09)
        with self.assertRaises(ValueError):
            posterior(cov, ["A", "B"], [view, dict(view, annual_excess_return=.1)], 3)

    def test_execution_drift_and_turnover(self):
        prices = pd.read_csv(PRICE_FILE, index_col="Date", parse_dates=True).loc[:"2009-04-01"]
        w = np.array([.6, 0, .4, 0, 0])
        with patch("backtest.targets", return_value={"fixed": w}) as optimizer:
            daily, trades = backtest(prices, [])
        self.assertEqual(optimizer.call_args_list[0].args[0].index[-1], pd.Timestamp("2008-12-30"))
        self.assertEqual(optimizer.call_args_list[1].args[0].index[-1], pd.Timestamp("2009-03-30"))
        positions = w * (prices.loc["2009-03-31", ASSETS] / prices.loc["2008-12-31", ASSETS])
        self.assertAlmostEqual((1+daily.fixed.iloc[:-1]).prod(), positions.sum())
        self.assertAlmostEqual(trades.turnover.iloc[1], abs(w-positions/positions.sum()).sum()/2)
        self.assertEqual(trades.turnover.iloc[0], 0)

    def test_metrics_include_initial_loss(self):
        dates = pd.to_datetime(["2009-01-02", "2009-01-05"])
        daily = pd.DataFrame({"A": [-.1, .2]}, index=dates)
        trades = pd.DataFrame({"first_return": dates, "method": "A", "turnover": [0, .4]})
        row = summarize(daily, trades, pd.Series(.01, index=dates)).iloc[0]
        self.assertAlmostEqual(row.max_drawdown, -.1)
        self.assertAlmostEqual(row.Sharpe, np.sqrt(252)*.04/np.std([-.11, .19], ddof=1))
        self.assertAlmostEqual(row.annual_turnover, .4/17)


if __name__ == "__main__":
    unittest.main()
