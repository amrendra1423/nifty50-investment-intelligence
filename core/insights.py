"""Natural-language investment insight generation from computed analytics."""
from __future__ import annotations

import pandas as pd


def generate_insights(perf: pd.DataFrame, signals: pd.DataFrame,
                      regime_now: str, corr_mean: float) -> list[str]:
    out = []
    if len(perf):
        top = perf.head(3)
        out.append(
            "Best risk-adjusted performers (Sharpe): "
            + ", ".join(f"{s} ({perf.loc[s,'Sharpe']:.2f})" for s in top.index) + "."
        )
        worst_dd = perf["Max Drawdown"].idxmin()
        out.append(
            f"{worst_dd} had the deepest drawdown ({perf.loc[worst_dd,'Max Drawdown']:.0%}) — "
            "size positions accordingly."
        )
        low_beta = perf[perf["Beta"] < 0.8]
        if len(low_beta):
            out.append(
                f"{len(low_beta)} stocks show beta < 0.8 (e.g. "
                + ", ".join(low_beta.index[:3]) + ") — useful as portfolio stabilizers."
            )
    if len(signals):
        ups = signals[signals["Trend"] == "Uptrend"]
        downs = signals[signals["Trend"] == "Downtrend"]
        out.append(
            f"Market breadth: {len(ups)} of {len(signals)} stocks in an uptrend, "
            f"{len(downs)} in a downtrend."
        )
        hot = signals[signals["RSI(14)"] > 70]
        if len(hot):
            out.append("Overbought (RSI > 70): " + ", ".join(hot.index[:5]) + " — momentum may be stretched.")
        cold = signals[signals["RSI(14)"] < 30]
        if len(cold):
            out.append("Oversold (RSI < 30): " + ", ".join(cold.index[:5]) + " — watch for mean-reversion setups.")
    out.append(
        f"Current market regime: {regime_now}. "
        + {"Calm": "Low volatility favors trend-following and fuller equity allocations.",
           "Normal": "Average volatility — balanced allocation is reasonable.",
           "Turbulent": "Elevated volatility — consider reducing position sizes and tightening risk limits.",
           }.get(regime_now, "")
    )
    if corr_mean > 0.5:
        out.append(
            f"Average pairwise correlation is high ({corr_mean:.2f}) — diversification within "
            "the index is limited; consider cross-asset hedges."
        )
    else:
        out.append(
            f"Average pairwise correlation is moderate ({corr_mean:.2f}) — stock selection and "
            "diversification can meaningfully reduce risk."
        )
    out.append("Educational analytics, not investment advice. Past performance does not guarantee future results.")
    return out
