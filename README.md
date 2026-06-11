# NIFTY-50 Investment Intelligence Platform

Transforms historical NIFTY-50 market data into actionable investment insights:
performance analytics, price forecasting, risk assessment, portfolio optimization,
and ML-driven market intelligence — in an interactive Streamlit dashboard.

## Quick start

```bash
pip install -r requirements.txt
# put your CSV files in ./data  (see "Data" below)
streamlit run app.py
```

## Data

The loader auto-detects the bundled layout:

```
data/data/                    Kaggle NIFTY-50 per-stock CSVs (NIFTY50_all.csv preferred)
data/Data(additional)/INDEX/  54 NSE benchmark indices (NIFTY 50, sectoral, VIX, ...)
data/Data(additional)/SCRIP/  full NSE universe (1,756 stocks, loadable on demand)
```

Legacy ticker renames (TISCO→TATASTEEL, HEROHONDA→HEROMOTOCO, ...) are stitched
automatically so each company keeps its full 2000–2021 history. Any benchmark index
can be selected in the sidebar (beta/alpha and market regime are computed against it),
and extra stocks from the full NSE universe can be added to the analysis on the fly.

Other layouts also work: generic per-stock OHLCV CSVs, a single combined CSV with a
Symbol column, or yfinance exports. Only `Date` and a close-price column are required.

## Dashboard pages

| Page | What it does |
|---|---|
| Market Overview | Universe equity curve, top/bottom performers, risk-return map, full performance table (CAGR, Sharpe, Sortino, beta, alpha, drawdown), auto-generated plain-English insights |
| Stock Explorer | Candlestick + SMA 50/200, Bollinger Bands, RSI, MACD, drawdown chart, per-stock metrics |
| Forecasting | Drift / Holt linear trend / AR-on-log-returns / Ensemble models with 95% volatility bands, walk-forward backtest with MAPE model comparison |
| Risk Analysis | Historical/parametric VaR & CVaR, correlation heatmap, per-stock risk contribution, rolling volatility, worst historical stress windows |
| Portfolio Optimizer | Long-only Markowitz: max-Sharpe / min-variance weights, efficient frontier vs 2,000 random portfolios, rupee allocation table, buy-and-hold backtest vs equal weight |
| ML Insights | k-means clustering into investor-friendly profiles, momentum/trend signal scores, volatility regime detection (Calm/Normal/Turbulent) |

## Design notes

- All quantitative methods (Markowitz optimization via projected gradient on the
  simplex, AR forecasting via OLS, k-means, VaR) are implemented from scratch in
  numpy/pandas — only `streamlit` and `plotly` are needed beyond the scientific basics.
- Forecast bands scale with realized volatility (`sigma * sqrt(t)`), and every forecast
  is validated out-of-sample via walk-forward backtesting.
- Risk-free rate defaults to 6.5% (Indian 10y G-sec, configurable in `views/common.py`).

## Tests

```bash
python tests/test_core.py          # analytics engine: 30+ assertions on synthetic data
python tests/test_app_headless.py  # renders all 6 dashboard pages headlessly
```

## Project structure

```
app.py               # Streamlit entry point / router
core/                # pure numpy/pandas analytics engine
  data_loader.py     # format-flexible CSV ingestion
  analytics.py       # indicators + performance stats
  forecasting.py     # models + walk-forward backtesting
  risk.py            # VaR/CVaR, risk contributions, stress tests
  portfolio.py       # Markowitz optimization, efficient frontier
  ml_insights.py     # clustering, signals, regime detection
  insights.py        # natural-language insight generation
views/               # one module per dashboard page
tests/               # engine + headless UI tests
```

*Educational analytics — not investment advice.*
