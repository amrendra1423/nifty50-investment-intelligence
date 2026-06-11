"""ML insights with numpy-only implementations: k-means clustering of stocks,
momentum/trend signals, volatility-regime detection, and signal scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------- k-means clustering of stocks ----------------

def _kmeans(X: np.ndarray, k: int, iters: int = 100, seed: int = 7):
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), k, replace=False)]
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                cent[j] = X[labels == j].mean(0)
    return labels


def cluster_stocks(returns: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Cluster on (ann. return, ann. vol, beta-to-equal-weight, max 1y drawdown)."""
    feats = {}
    eq = returns.mean(axis=1)
    for sym in returns.columns:
        r = returns[sym].dropna()
        if len(r) < 120:
            continue
        cum = (1 + r).cumprod()
        feats[sym] = [
            r.mean() * TRADING_DAYS,
            r.std() * np.sqrt(TRADING_DAYS),
            np.cov(r, eq.reindex(r.index).fillna(0))[0, 1] / max(eq.var(), 1e-12),
            float((cum / cum.cummax() - 1).min()),
        ]
    df = pd.DataFrame(feats, index=["AnnRet", "AnnVol", "Beta", "MaxDD"]).T
    X = (df - df.mean()) / df.std().replace(0, 1)
    k = min(k, max(2, len(df) // 3))
    df["Cluster"] = _kmeans(X.values, k)
    # human-readable labels by cluster character
    names = {}
    for c, g in df.groupby("Cluster"):
        ret_rank = (g["AnnRet"].mean() > df["AnnRet"].median())
        vol_rank = (g["AnnVol"].mean() > df["AnnVol"].median())
        names[c] = {
            (True, False): "Steady compounders",
            (True, True): "High-growth / high-risk",
            (False, False): "Defensive / low-beta",
            (False, True): "Volatile underperformers",
        }[(ret_rank, vol_rank)]
    df["Profile"] = df["Cluster"].map(names)
    return df.sort_values(["Cluster", "AnnRet"], ascending=[True, False])


# ---------------- momentum & trend signals ----------------

def momentum_signals(close: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for sym in close.columns:
        c = close[sym].dropna()
        if len(c) < 260:
            continue
        sma50 = c.rolling(50).mean().iloc[-1]
        sma200 = c.rolling(200).mean().iloc[-1]
        mom_12_1 = c.iloc[-22] / c.iloc[-252] - 1  # 12m momentum excluding last month
        mom_3 = c.iloc[-1] / c.iloc[-63] - 1
        d = c.diff()
        gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        rsi = 100 - 100 / (1 + gain / loss) if loss > 0 else 100.0
        trend = "Uptrend" if c.iloc[-1] > sma50 > sma200 else (
            "Downtrend" if c.iloc[-1] < sma50 < sma200 else "Sideways")
        score = (
            40 * np.tanh(mom_12_1 * 2)
            + 30 * np.tanh(mom_3 * 4)
            + 15 * (1 if c.iloc[-1] > sma200 else -1)
            + 15 * (1 if sma50 > sma200 else -1)
        )
        rows[sym] = {
            "12-1M Momentum": mom_12_1, "3M Momentum": mom_3, "RSI(14)": rsi,
            "Trend": trend, "Above 200-DMA": c.iloc[-1] > sma200,
            "Signal Score": round(float(score), 1),
        }
    df = pd.DataFrame(rows).T
    return df.sort_values("Signal Score", ascending=False)


# ---------------- volatility regime detection ----------------

def detect_regimes(market_ret: pd.Series, window: int = 21) -> pd.DataFrame:
    """Quantile-based 3-state vol regime on a market (equal-weight) return series."""
    vol = market_ret.rolling(window).std() * np.sqrt(TRADING_DAYS)
    q1, q2 = vol.quantile(0.33), vol.quantile(0.67)
    regime = pd.cut(vol, [-np.inf, q1, q2, np.inf], labels=["Calm", "Normal", "Turbulent"])
    return pd.DataFrame({"Volatility": vol, "Regime": regime})


def regime_summary(market_ret: pd.Series, regimes: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([market_ret.rename("ret"), regimes["Regime"]], axis=1).dropna()
    g = df.groupby("Regime", observed=True)["ret"]
    return pd.DataFrame({
        "Days": g.count(),
        "Ann. Return": g.mean() * TRADING_DAYS,
        "Ann. Vol": g.std() * np.sqrt(TRADING_DAYS),
        "Worst Day": g.min(),
    })
