# Portfolio optimization suite

Four long-only portfolios held the same five ETFs over 17 out-of-sample years. Equal Risk Contribution (ERC) earned the highest Sharpe and traded the least. Hierarchical Risk Parity (HRP) had the shallowest daily peak-to-trough loss. Markowitz delivered the best Sharpe in the final three years, but its worst drawdown over the full period was 31%.

## Results

The backtest covers January 2, 2009 through December 31, 2025, with 4,276 daily returns and 68 quarterly allocations. Sharpe is annualized using daily excess returns over BIL, a Treasury bill ETF. Maximum drawdown uses daily closing values. Annual turnover is the average one-way share of the portfolio traded each year.

| Method | OOS Sharpe | Maximum drawdown | Annual turnover |
|---|---:|---:|---:|
| Markowitz | 0.713 | −31.34% | 66.75% |
| Black–Litterman | 0.659 | −24.50% | 12.10% |
| HRP | 0.627 | −19.20% | 10.64% |
| ERC | **0.781** | −19.48% | **8.35%** |

### Where the rankings changed

| Calendar period | Markowitz Sharpe | Black–Litterman Sharpe | HRP Sharpe | ERC Sharpe |
|---|---:|---:|---:|---:|
| 2009–2019 | 0.70 | 0.86 | 0.79 | **1.04** |
| 2020–2021 | 0.37 | 0.51 | **1.02** | 0.85 |
| 2022 | **−0.88** | −1.26 | −1.49 | −1.40 |
| 2023–2025 | **1.81** | 1.05 | 0.94 | 1.11 |

- **ERC in 2009–2019.** Balancing each asset’s contribution to estimated risk gave Treasuries a 53% average target weight. HRP averaged 71% in Treasuries. Both benefited as Treasuries gained 44% cumulatively, while ERC kept more exposure to appreciating equities and REITs. ERC’s drawdown was 9.1% in this window, close to HRP’s 8.4%.
- **Black–Litterman in a broad rally.** It led in four individual calendar years (2009, 2016, 2017 and 2021), though never across an entire row of the regime table. In 2017 its Sharpe was 2.68 versus 2.30 for ERC. Its prior and moderate relative view left average targets of 25% in U.S. equities and 20% in international equities. Those assets gained 22% and 25%. Markowitz averaged nearly zero international equity exposure, while ERC and HRP carried larger Treasury weights.
- **HRP through the 2020 shock and recovery.** The recursive risk split averaged 66% in Treasuries and 4% in REITs. Its 8.6% drawdown over 2020–2021 was much shallower than the 31.3% Markowitz loss. That mix preserved capital through the selloff while retaining some exposure to the recovery. The same bond concentration hurt in 2022, when Treasuries lost 15% and HRP had the lowest Sharpe.
- **Markowitz in 2022 and 2023–2025.** In 2022 its Sharpe was the least negative, yet its 22.6% drawdown was the deepest. Its average gold allocation was 34% that year and gold lost about 1%. Over the following three years Markowitz averaged 53% in U.S. equities and 47% in gold, which gained 85% and 134%, respectively. Concentration paid off when those estimates continued to favor the eventual leaders. It also left more than 99% in one ETF at 24 of the 68 rebalances. Shrinking covariance still leaves the optimizer sensitive to noisy return estimates.

These calendar windows describe realized outcomes. The models had no regime labels when choosing weights. Average targets and cumulative asset returns help explain exposure, but do not establish causal attribution.

## Reproduce the comparison

Tested with Python 3.13. The included price snapshot supports offline runs once dependencies are installed.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python backtest.py
```

The run prints full-period and regime-level metrics. It writes daily portfolio returns, quarterly targets and drift-adjusted turnover, and comparison metrics to `results/daily_returns.csv`, `results/rebalances.csv`, and `results/comparison.csv`. Each rebalance records the execution date and first holding-period return date. Regime tables count a trade toward the quarter it funds.

### Universe and timing

The snapshot contains daily USD adjusted closes from 2005–2025 for SPY (U.S. equities), EFA (developed international equities), IEF (7–10 year U.S. Treasuries), GLD (gold) and VNQ (U.S. REITs). BIL supplies the cash proxy during evaluation. Its pre-inception entries are blank. Adjusted prices account for splits and distributions. To refresh the fixed date range, run `python download_prices.py` with internet access and curl installed. Vendor revisions can change rerun results. [Yahoo Finance historical prices](https://finance.yahoo.com/quote/SPY/history/)

Each optimizer receives the same 756 daily returns and annualized Ledoit–Wolf covariance estimate. Orders execute at the last close before each calendar quarter, using data ending one trading session before execution. The first fit ends December 30, 2008 and executes December 31. Holdings drift with daily prices until the next rebalance. Turnover equals half the sum of absolute differences between target and drifted weights. Initial funding is excluded. Drawdown includes the initial wealth level and resets at the beginning of each reported window.

### Allocations and views

- **Markowitz** maximizes expected return minus 1.5 times portfolio variance, using annualized arithmetic sample means and risk aversion of 3. The fully invested constraint makes subtracting a common cash return immaterial to weights.
- **Black–Litterman** starts with returns implied by a 20%-per-asset reference allocation and risk aversion of 3. This is an explicit policy prior, without historical market-cap estimates. The posterior blends that prior with user views using diagonal Idzorek-style view uncertainty. It feeds the updated mean into the same constrained optimizer with the same return covariance. [Confidence model](https://pyportfolioopt.readthedocs.io/en/stable/BlackLitterman.html)
- **HRP** builds a single-linkage tree from correlation distances, orders the assets by the tree leaves, then recursively bisects that order. Each split allocates by inverse cluster variance, estimated using inverse-variance weights within the cluster. [López de Prado’s HRP paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678)
- **ERC** uses CVXPY to minimize half the portfolio variance minus the average log position size over positive positions. Normalizing the solution to sum to one gives each asset a 20% share of estimated portfolio variance. [Convex risk-budget formulation](https://www.cvxgrp.org/cvx_short_course/docs/exercises/notebooks/13.20.html)

The fixed example in `views.json` assumes SPY earns three percentage points more per year than IEF with 50% confidence. To run a different scenario, copy the file and run `python backtest.py --views my_views.json`. Each view supplies ticker exposures, an annual excess-return forecast in decimal units, and confidence from 0 to 1. A single +1 exposure defines an absolute view above cash. A +1/−1 pair defines a relative view. Zero confidence ignores a view, full confidence imposes it on the posterior mean, and an empty list uses the prior alone. The same views apply throughout history, so a view inspired by later outcomes introduces hindsight.

## Interpretation limits

Results are gross of trading costs, slippage and taxes. Higher turnover exposes Markowitz to more trading costs. Gold represents the commodity allocation, so the test says little about energy or agricultural futures. The fixed universe comprises surviving ETFs. Rankings depend on this universe, the sample dates, the BL view and the estimation window. Small differences, such as the 0.28 percentage-point gap between HRP and ERC drawdowns, warrant that context.
