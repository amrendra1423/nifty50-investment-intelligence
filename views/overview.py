import numpy as np
import plotly.express as px
import streamlit as st

from core import analytics, ml_insights
from core.insights import generate_insights
from views.common import RF, pct, styled


def render(panel, close, rets, symbols, market_ret):
    st.title("Market Overview")
    bench_name = market_ret.name or "Market"
    perf = analytics.perf_table(close, RF, market_ret=market_ret)
    mkt_curve = (1 + market_ret.fillna(0)).cumprod()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{bench_name} CAGR", pct(analytics.annualized_return(market_ret)))
    c2.metric(f"{bench_name} Volatility", pct(analytics.annualized_vol(market_ret)))
    c3.metric(f"{bench_name} Sharpe", f"{analytics.sharpe(market_ret, RF):.2f}")
    c4.metric("Worst Drawdown", pct(analytics.max_drawdown(mkt_curve)))

    fig = px.line(mkt_curve, title=f"{bench_name} — Growth of ₹1")
    fig.update_layout(showlegend=False, yaxis_title="Growth", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        top = perf.nlargest(10, "CAGR")["CAGR"]
        st.plotly_chart(px.bar(top[::-1], orientation="h", title="Top 10 by CAGR")
                        .update_layout(showlegend=False, xaxis_tickformat=".0%"),
                        use_container_width=True)
    with col2:
        bot = perf.nsmallest(10, "CAGR")["CAGR"]
        st.plotly_chart(px.bar(bot[::-1], orientation="h", title="Bottom 10 by CAGR")
                        .update_layout(showlegend=False, xaxis_tickformat=".0%"),
                        use_container_width=True)

    st.subheader("Risk vs Return")
    fig = px.scatter(perf, x="Ann. Volatility", y="Ann. Return", text=perf.index,
                     color="Sharpe", color_continuous_scale="RdYlGn", height=520)
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance Table")
    st.dataframe(styled(perf, {
        "CAGR": "{:.1%}", "Ann. Return": "{:.1%}", "Ann. Volatility": "{:.1%}",
        "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Max Drawdown": "{:.1%}",
        "Beta": "{:.2f}", "Alpha (ann.)": "{:.1%}", "Last Close": "₹{:,.1f}",
    }), use_container_width=True, height=420)
    st.caption(f"Beta and alpha are measured against {bench_name}.")

    st.subheader("💡 Generated Insights")
    sigs = ml_insights.momentum_signals(close)
    regimes = ml_insights.detect_regimes(market_ret)
    valid = regimes["Regime"].dropna()
    regime_now = str(valid.iloc[-1]) if len(valid) else "Normal"
    corr_mean = float(rets.corr().values[np.triu_indices(len(symbols), 1)].mean())
    for line in generate_insights(perf, sigs, regime_now, corr_mean):
        st.markdown(f"- {line}")
