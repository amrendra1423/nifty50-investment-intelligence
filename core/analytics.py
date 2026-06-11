"""Technical indicators, performance stats, and EDA helpers (numpy/pandas only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w).mean()


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, w: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / w, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / w, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, w: int = 20, k: float = 2.0):
    mid = sma(close, w)
    sd = close.rolling(w).std()
    return mid + k * sd, mid, mid - k * sd


def annualized_return(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    total = (1 + r).prod()
    return total ** (TRADING_DAYS / len(r)) - 1


def annualized_vol(returns: pd.Series) -> float:
    return returns.dropna().std() * np.sqrt(TRADING_DAYS)


def sharpe(returns: pd.Series, rf: float = 0.065) -> float:
    """rf: annual risk-free rate (default ~Indian 10y G-sec)."""
    ar, av = annualized_return(returns), annualized_vol(returns)
    return (ar - rf) / av if av and not np.isnan(av) and av > 0 else np.nan


def sortino(returns: pd.Series, rf: float = 0.065) -> float:
    r = returns.dropna()
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    ar = annualized_return(r)
    return (ar - rf) / downside if downside and downside > 0 else np.nan


def max_drawdown(close: pd.Series) -> float:
    cum = close / close.cummax()
    return float(cum.min() - 1.0)


def drawdown_series(close: pd.Series) -> pd.Series:
    return close / close.cummax() - 1.0


def cagr(close: pd.Series) -> float:
    c = close.dropna()
    if len(c) < 2 or c.iloc[0] <= 0:
        return np.nan
    years = (c.index[-1] - c.index[0]).days / 365.25
    return (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan


def beta_alpha(stock_ret: pd.Series, market_ret: pd.Series, rf: float = 0.065):
    df = pd.concat([stock_ret, market_ret], axis=1).dropna()
    if len(df) < 30:
        return np.nan, np.nan
    x, y = df.iloc[:, 1].values, df.iloc[:, 0].values
    b = np.cov(y, x)[0, 1] / np.var(x)
    daily_rf = rf / TRADING_DAYS
    a = (y.mean() - daily_rf) - b * (x.mean() - daily_rf)
    return float(b), float(a * TRADING_DAYS)  # annualized alpha


def perf_table(close: pd.DataFrame, rf: float = 0.065,
               market_ret: pd.Series | None = None) -> pd.DataFrame:
    """Summary stats for each symbol from wide close matrix.
    Beta/alpha vs `market_ret` (benchmark index) or equal-weight proxy."""
    rets = close.pct_change()
    rows = {}
    mkt = market_ret if market_ret is not None else rets.mean(axis=1)
    for sym in close.columns:
        c, r = close[sym].dropna(), rets[sym]
        if len(c) < 60:
            continue
        b, a = beta_alpha(r, mkt, rf)
        rows[sym] = {
            "CAGR": cagr(c),
            "Ann. Return": annualized_return(r),
            "Ann. Volatility": annualized_vol(r),
            "Sharpe": sharpe(r, rf),
            "Sortino": sortino(r, rf),
            "Max Drawdown": max_drawdown(c),
            "Beta": b,
            "Alpha (ann.)": a,
            "Last Close": float(c.iloc[-1]),
        }
    return pd.DataFrame(rows).T.sort_values("Sharpe", ascending=False)
