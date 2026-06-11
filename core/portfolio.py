"""Markowitz portfolio optimization in pure numpy.

Long-only optimization uses projected gradient ascent on the Sharpe / min-variance
objectives (no scipy dependency).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _stats(returns: pd.DataFrame):
    mu = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    return mu, cov


def _project_simplex(w: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = 1}."""
    u = np.sort(w)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(w) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(w - theta, 0)


def _optimize(grad_fn, n, iters=3000, lr=0.05, w0=None):
    w = np.full(n, 1.0 / n) if w0 is None else w0.copy()
    for i in range(iters):
        w = _project_simplex(w + lr * grad_fn(w))
        if i == iters // 2:
            lr *= 0.2
    return w


def min_variance(returns: pd.DataFrame) -> pd.Series:
    _, cov = _stats(returns)
    w = _optimize(lambda w: -2 * cov @ w, len(cov))
    return pd.Series(w, index=returns.columns)


def max_sharpe(returns: pd.DataFrame, rf: float = 0.065) -> pd.Series:
    mu, cov = _stats(returns)
    ex = mu - rf

    def grad(w):
        v = w @ cov @ w
        if v <= 1e-12:
            return ex
        s = np.sqrt(v)
        return ex / s - (ex @ w) * (cov @ w) / (s * v)

    w = _optimize(grad, len(mu))
    return pd.Series(w, index=returns.columns)


def max_return_at_vol(returns: pd.DataFrame, target_vol: float) -> pd.Series:
    """Max return subject to ann. vol <= target (penalty method)."""
    mu, cov = _stats(returns)

    def grad(w):
        vol = np.sqrt(max(w @ cov @ w, 1e-12))
        pen = 200.0 * max(vol - target_vol, 0)
        return mu - pen * (cov @ w) / vol

    w = _optimize(grad, len(mu))
    return pd.Series(w, index=returns.columns)


def portfolio_metrics(weights: pd.Series, returns: pd.DataFrame, rf: float = 0.065) -> dict:
    mu, cov = _stats(returns)
    w = weights.reindex(returns.columns).fillna(0).values
    ret = float(mu @ w)
    vol = float(np.sqrt(w @ cov @ w))
    return {"Ann. Return": ret, "Ann. Vol": vol, "Sharpe": (ret - rf) / vol if vol > 0 else np.nan}


def efficient_frontier(returns: pd.DataFrame, points: int = 25, rf: float = 0.065) -> pd.DataFrame:
    """Long-only frontier traced between min-var vol and max single-asset vol."""
    mu, cov = _stats(returns)
    w_mv = min_variance(returns).values
    vol_lo = float(np.sqrt(w_mv @ cov @ w_mv))
    vol_hi = float(np.sqrt(np.diag(cov)).max())
    rows = []
    for tv in np.linspace(vol_lo, vol_hi, points):
        w = max_return_at_vol(returns, tv).values
        ret = float(mu @ w)
        vol = float(np.sqrt(w @ cov @ w))
        rows.append({"Vol": vol, "Return": ret, "Sharpe": (ret - rf) / vol if vol > 0 else np.nan})
    return pd.DataFrame(rows).sort_values("Vol").drop_duplicates(subset="Vol")


def random_portfolios(returns: pd.DataFrame, n: int = 3000, rf: float = 0.065, seed: int = 7) -> pd.DataFrame:
    mu, cov = _stats(returns)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu)), size=n)
    rets = W @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    return pd.DataFrame({"Vol": vols, "Return": rets, "Sharpe": (rets - rf) / vols})


def backtest_weights(weights: pd.Series, close: pd.DataFrame, initial: float = 100000.0) -> pd.Series:
    """Buy-and-hold growth of `initial` with given weights."""
    c = close[weights.index].dropna()
    rets = c.pct_change().fillna(0)
    port = (1 + rets @ weights.values).cumprod() * initial
    return port
