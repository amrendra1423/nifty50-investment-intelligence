"""Risk analytics: VaR/CVaR, rolling vol, correlation, portfolio risk decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def var_historical(returns: pd.Series, level: float = 0.95) -> float:
    r = returns.dropna()
    return float(-np.percentile(r, (1 - level) * 100)) if len(r) else np.nan


def cvar_historical(returns: pd.Series, level: float = 0.95) -> float:
    r = returns.dropna()
    if not len(r):
        return np.nan
    cut = np.percentile(r, (1 - level) * 100)
    tail = r[r <= cut]
    return float(-tail.mean()) if len(tail) else np.nan


def var_parametric(returns: pd.Series, level: float = 0.95) -> float:
    z = {0.90: 1.2816, 0.95: 1.6449, 0.99: 2.3263}.get(round(level, 2), 1.6449)
    r = returns.dropna()
    return float(z * r.std() - r.mean()) if len(r) else np.nan


def rolling_volatility(returns: pd.DataFrame | pd.Series, window: int = 21) -> pd.DataFrame:
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def portfolio_var(weights: np.ndarray, returns: pd.DataFrame, level: float = 0.95):
    pr = (returns.fillna(0) @ weights).rename("portfolio")
    return {
        "Hist VaR (daily)": var_historical(pr, level),
        "CVaR (daily)": cvar_historical(pr, level),
        "Param VaR (daily)": var_parametric(pr, level),
        "Ann. Vol": float(pr.std() * np.sqrt(TRADING_DAYS)),
    }


def risk_contributions(weights: np.ndarray, returns: pd.DataFrame) -> pd.Series:
    """Percent contribution of each asset to total portfolio volatility."""
    cov = returns.cov().values * TRADING_DAYS
    w = np.asarray(weights)
    port_var = w @ cov @ w
    if port_var <= 0:
        return pd.Series(0.0, index=returns.columns)
    mrc = cov @ w
    rc = w * mrc / port_var
    return pd.Series(rc, index=returns.columns).sort_values(ascending=False)


def stress_scenarios(returns: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Worst historical windows for the given portfolio."""
    pr = returns.fillna(0) @ weights
    cum = (1 + pr).cumprod()
    out = []
    for days, label in [(1, "Worst day"), (5, "Worst week"), (21, "Worst month"), (63, "Worst quarter")]:
        roll = cum.pct_change(days).dropna()
        if len(roll):
            i = roll.idxmin()
            out.append({"Scenario": label, "Return %": round(roll.min() * 100, 2), "Ended": str(i.date())})
    return pd.DataFrame(out)
