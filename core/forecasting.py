"""Forecasting models in pure numpy/pandas: Holt's linear trend, AR(p) via OLS,
drift, and a walk-forward backtest harness."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- models: each takes price series, returns (forecast array, fitted desc) ----------

def forecast_drift(close: pd.Series, horizon: int) -> np.ndarray:
    c = close.dropna().values
    drift = (c[-1] - c[0]) / (len(c) - 1)
    return c[-1] + drift * np.arange(1, horizon + 1)


def forecast_holt(close: pd.Series, horizon: int, alpha=0.3, beta=0.1) -> np.ndarray:
    c = close.dropna().values
    level, trend = c[0], c[1] - c[0]
    for x in c[1:]:
        prev = level
        level = alpha * x + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return level + trend * np.arange(1, horizon + 1)


def _fit_ar_on_returns(returns: np.ndarray, p: int):
    """OLS AR(p) on returns. Returns (intercept, coefs)."""
    y = returns[p:]
    X = np.column_stack([returns[p - i - 1 : len(returns) - i - 1] for i in range(p)])
    X = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[0], coef[1:]


def forecast_ar(close: pd.Series, horizon: int, p: int = 5) -> np.ndarray:
    """AR(p) on log returns, iterated forward (ARIMA(p,1,0)-style)."""
    c = close.dropna().values
    r = np.diff(np.log(c))
    if len(r) < p + 30:
        return forecast_drift(close, horizon)
    c0, coefs = _fit_ar_on_returns(r, p)
    hist = list(r[-p:])
    preds, price = [], c[-1]
    for _ in range(horizon):
        r_hat = c0 + np.dot(coefs, hist[::-1][:p])
        price *= np.exp(r_hat)
        preds.append(price)
        hist.append(r_hat)
    return np.array(preds)


def forecast_ensemble(close: pd.Series, horizon: int) -> np.ndarray:
    return (
        forecast_drift(close, horizon)
        + forecast_holt(close, horizon)
        + forecast_ar(close, horizon)
    ) / 3.0


MODELS = {
    "Ensemble": forecast_ensemble,
    "AR (log-returns)": forecast_ar,
    "Holt linear trend": forecast_holt,
    "Drift": forecast_drift,
}


def forecast_with_bands(close: pd.Series, horizon: int, model: str = "Ensemble"):
    """Point forecast + ~95% bands from historical daily vol (sqrt-time scaling)."""
    fn = MODELS[model]
    point = fn(close, horizon)
    sigma = np.diff(np.log(close.dropna().values))[-252:].std()
    t = np.arange(1, horizon + 1)
    upper = point * np.exp(1.96 * sigma * np.sqrt(t))
    lower = point * np.exp(-1.96 * sigma * np.sqrt(t))
    last = close.dropna().index[-1]
    idx = pd.bdate_range(last, periods=horizon + 1)[1:]
    return pd.DataFrame({"Forecast": point, "Upper95": upper, "Lower95": lower}, index=idx)


def backtest(close: pd.Series, horizon: int = 21, folds: int = 5, model: str = "Ensemble"):
    """Walk-forward backtest. Returns per-fold MAPE and a summary."""
    c = close.dropna()
    fn = MODELS[model]
    results = []
    for k in range(folds, 0, -1):
        cut = len(c) - k * horizon
        if cut < 120:
            continue
        train, actual = c.iloc[:cut], c.iloc[cut : cut + horizon]
        pred = fn(train, len(actual))
        mape = float(np.mean(np.abs(pred - actual.values) / actual.values)) * 100
        results.append({"fold_end": str(actual.index[-1].date()), "MAPE %": round(mape, 2)})
    df = pd.DataFrame(results)
    return df, (float(df["MAPE %"].mean()) if len(df) else np.nan)


def compare_models(close: pd.Series, horizon: int = 21, folds: int = 4) -> pd.DataFrame:
    rows = {}
    for name in MODELS:
        _, avg = backtest(close, horizon, folds, name)
        rows[name] = {"Avg MAPE %": round(avg, 2) if not np.isnan(avg) else np.nan}
    return pd.DataFrame(rows).T.sort_values("Avg MAPE %")
