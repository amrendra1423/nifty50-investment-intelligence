import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import portfolio
from views.common import RF, pct, styled


def render(panel, close, rets, symbols, eq_ret):
    st.title("Portfolio Optimizer (Markowitz, long-only)")
    sel = st.multiselect("Investable universe", symbols,
                         default=symbols[: min(15, len(symbols))])
    if len(sel) < 3:
        st.warning("Select at least 3 stocks.")
        st.stop()
    R = rets[sel].dropna()
    objective = st.radio("Objective", ["Max Sharpe", "Min Variance"], horizontal=True)
    amount = st.number_input("Investment amount (₹)", 10000, 100000000, 100000, step=10000)

    with st.spinner("Optimizing..."):
        w = portfolio.max_sharpe(R, RF) if objective == "Max Sharpe" else portfolio.min_variance(R)
        m = portfolio.portfolio_metrics(w, R, RF)
        ef = portfolio.efficient_frontier(R, points=20, rf=RF)
        rp = portfolio.random_portfolios(R, n=2000, rf=RF)

    c1, c2, c3 = st.columns(3)
    c1.metric("Expected Ann. Return", pct(m["Ann. Return"]))
    c2.metric("Expected Ann. Vol", pct(m["Ann. Vol"]))
    c3.metric("Sharpe", f"{m['Sharpe']:.2f}")

    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rp["Vol"], y=rp["Return"], mode="markers",
                                 name="Random portfolios",
                                 marker=dict(size=4, color=rp["Sharpe"],
                                             colorscale="Viridis", opacity=0.45)))
        fig.add_trace(go.Scatter(x=ef["Vol"], y=ef["Return"], name="Efficient frontier",
                                 line=dict(color="red", width=2)))
        fig.add_trace(go.Scatter(x=[m["Ann. Vol"]], y=[m["Ann. Return"]], mode="markers",
                                 name=objective, marker=dict(size=14, symbol="star",
                                                             color="gold")))
        fig.update_layout(height=480, xaxis_title="Ann. Volatility",
                          yaxis_title="Ann. Return", xaxis_tickformat=".0%",
                          yaxis_tickformat=".0%", title="Efficient Frontier")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        ww = w[w > 0.005].sort_values(ascending=False)
        st.plotly_chart(px.pie(values=ww.values, names=ww.index,
                               title="Optimal Weights", hole=0.45),
                        use_container_width=True)

    alloc = pd.DataFrame({"Weight": w[w > 0.005].sort_values(ascending=False)})
    alloc["Amount (₹)"] = (alloc["Weight"] * amount).round(0)
    last_px = close[alloc.index].ffill().iloc[-1]
    alloc["~Shares"] = (alloc["Amount (₹)"] / last_px).round(1)
    st.dataframe(styled(alloc, {"Weight": "{:.1%}", "Amount (₹)": "₹{:,.0f}"}),
                 use_container_width=True)

    st.subheader("Historical Backtest (buy & hold optimal weights)")
    g_opt = portfolio.backtest_weights(w, close[sel], amount)
    g_eq = portfolio.backtest_weights(pd.Series(1 / len(sel), index=sel), close[sel], amount)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g_opt.index, y=g_opt, name=objective))
    fig.add_trace(go.Scatter(x=g_eq.index, y=g_eq, name="Equal weight"))
    fig.update_layout(height=380, yaxis_title="Portfolio value (₹)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("In-sample backtest — weights were fitted on this same history. "
               "Educational, not advice.")
