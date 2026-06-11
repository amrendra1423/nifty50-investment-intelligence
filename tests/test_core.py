"""Smoke + sanity tests for the analytics engine (numpy/pandas only).
Run: python tests/test_core.py  (from repo root)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from core import analytics, forecasting, risk, portfolio, ml_insights, insights
from core.data_loader import _normalize, close_matrix


def synth_panel(n_days=900, n_stocks=8, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    frames = []
    for i in range(n_stocks):
        mu, sig = rng.uniform(-0.0002, 0.001), rng.uniform(0.01, 0.03)
        r = rng.normal(mu, sig, n_days)
        close = 100 * np.exp(np.cumsum(r))
        frames.append(pd.DataFrame({
            "Date": dates, "Symbol": f"STK{i}", "Open": close * 0.999,
            "High": close * 1.01, "Low": close * 0.99, "Close": close,
            "Volume": rng.integers(1e5, 1e6, n_days),
        }))
    return pd.concat(frames, ignore_index=True)


def main():
    panel = synth_panel()
    close = close_matrix(panel)
    rets = close.pct_change()

    # loader normalization on odd headers
    odd = pd.DataFrame({"DATE": ["2024-01-01", "2024-01-02"], "Closing Price": ["1,000", "1,010"],
                        "VOL": [10, 20]})
    norm = _normalize(odd, "TEST")
    assert list(norm["Close"]) == [1000.0, 1010.0], "loader: comma-number parse"

    # analytics
    perf = analytics.perf_table(close)
    assert len(perf) == 8 and perf["Ann. Volatility"].between(0.05, 1.0).all()
    s = close.iloc[:, 0]
    assert -1 <= analytics.max_drawdown(s) <= 0
    r = analytics.rsi(s).dropna()
    assert r.between(0, 100).all(), "RSI bounds"

    # forecasting
    fc = forecasting.forecast_with_bands(s, 21)
    assert len(fc) == 21 and (fc["Upper95"] >= fc["Forecast"]).all() and (fc["Lower95"] <= fc["Forecast"]).all()
    bt, avg = forecasting.backtest(s, horizon=21, folds=3)
    assert len(bt) == 3 and 0 < avg < 100, f"backtest MAPE sane, got {avg}"
    cmp_ = forecasting.compare_models(s, folds=2)
    assert len(cmp_) == 4

    # risk
    v = risk.var_historical(rets.iloc[:, 0])
    cv = risk.cvar_historical(rets.iloc[:, 0])
    assert cv >= v > 0, "CVaR >= VaR > 0"
    w_eq = np.full(8, 1 / 8)
    rc = risk.risk_contributions(w_eq, rets.dropna())
    assert abs(rc.sum() - 1) < 1e-6, "risk contributions sum to 1"
    st = risk.stress_scenarios(rets.dropna(), w_eq)
    assert (st["Return %"] <= 0).all()

    # portfolio
    R = rets.dropna()
    w_mv = portfolio.min_variance(R)
    w_ms = portfolio.max_sharpe(R)
    for w in (w_mv, w_ms):
        assert abs(w.sum() - 1) < 1e-6 and (w.values >= -1e-9).all(), "valid long-only weights"
    m_mv = portfolio.portfolio_metrics(w_mv, R)
    m_eq = portfolio.portfolio_metrics(pd.Series(w_eq, index=R.columns), R)
    assert m_mv["Ann. Vol"] <= m_eq["Ann. Vol"] + 1e-6, "min-var beats equal-weight vol"
    m_ms = portfolio.portfolio_metrics(w_ms, R)
    assert m_ms["Sharpe"] >= m_eq["Sharpe"] - 1e-6, "max-sharpe beats equal-weight"
    ef = portfolio.efficient_frontier(R, points=10)
    assert len(ef) >= 5
    rp = portfolio.random_portfolios(R, n=500)
    assert rp["Sharpe"].max() <= m_ms["Sharpe"] + 0.05, "optimizer ~dominates random portfolios"
    growth = portfolio.backtest_weights(w_ms, close)
    assert growth.iloc[0] > 0 and len(growth) == len(close)

    # ml insights
    cl = ml_insights.cluster_stocks(R)
    assert "Profile" in cl.columns and cl["Cluster"].nunique() >= 2
    sig = ml_insights.momentum_signals(close)
    assert "Signal Score" in sig.columns and len(sig) == 8
    reg = ml_insights.detect_regimes(R.mean(axis=1))
    assert set(reg["Regime"].dropna().unique()) <= {"Calm", "Normal", "Turbulent"}
    rs = ml_insights.regime_summary(R.mean(axis=1), reg)
    assert rs["Days"].sum() > 0

    # insights text
    txt = insights.generate_insights(perf, sig, "Normal", float(R.corr().values[np.triu_indices(8, 1)].mean()))
    assert len(txt) >= 4 and all(isinstance(t, str) for t in txt)

    print("ALL TESTS PASSED")
    print(f"  max-sharpe Sharpe={m_ms['Sharpe']:.2f} vs equal-weight {m_eq['Sharpe']:.2f}")
    print(f"  min-var vol={m_mv['Ann. Vol']:.3f} vs equal-weight {m_eq['Ann. Vol']:.3f}")
    print(f"  ensemble 21d backtest MAPE={avg:.2f}%")


if __name__ == "__main__":
    main()
