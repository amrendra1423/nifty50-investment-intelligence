import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import analytics
from views.common import RF, pct


def render(panel, close, rets, symbols, eq_ret):
    st.title("Stock Explorer")
    sym = st.selectbox("Stock", symbols)
    c = close[sym].dropna()
    sub = panel[panel["Symbol"] == sym].set_index("Date").reindex(c.index)
    r = c.pct_change()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Close", f"₹{c.iloc[-1]:,.1f}",
              pct(c.iloc[-1] / c.iloc[-2] - 1, 2) if len(c) > 1 else None)
    c2.metric("CAGR", pct(analytics.cagr(c)))
    c3.metric("Volatility", pct(analytics.annualized_vol(r)))
    c4.metric("Sharpe", f"{analytics.sharpe(r, RF):.2f}")
    c5.metric("Max Drawdown", pct(analytics.max_drawdown(c)))

    lookback = st.slider("Lookback (trading days)", 60, len(c), min(len(c), 756))
    cc = c.iloc[-lookback:]
    has_ohlc = {"Open", "High", "Low"}.issubset(sub.columns) and sub["Open"].notna().any()

    fig = go.Figure()
    if has_ohlc:
        o = sub.iloc[-lookback:]
        fig.add_trace(go.Candlestick(x=o.index, open=o["Open"], high=o["High"],
                                     low=o["Low"], close=o["Close"], name="OHLC"))
    else:
        fig.add_trace(go.Scatter(x=cc.index, y=cc, name="Close"))
    for w, color in [(50, "orange"), (200, "purple")]:
        fig.add_trace(go.Scatter(x=cc.index, y=c.rolling(w).mean().iloc[-lookback:],
                                 name=f"SMA {w}", line=dict(color=color, width=1)))
    ub, mid, lb = analytics.bollinger(c)
    fig.add_trace(go.Scatter(x=cc.index, y=ub.iloc[-lookback:], name="BB upper",
                             line=dict(color="gray", width=0.5)))
    fig.add_trace(go.Scatter(x=cc.index, y=lb.iloc[-lookback:], name="BB lower",
                             line=dict(color="gray", width=0.5), fill="tonexty",
                             fillcolor="rgba(128,128,128,0.08)"))
    fig.update_layout(height=520, xaxis_rangeslider_visible=False,
                      title=f"{sym} — Price & Indicators")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        rsi_s = analytics.rsi(c).iloc[-lookback:]
        fig = px.line(rsi_s, title="RSI(14)")
        fig.add_hline(y=70, line_color="red", line_dash="dot")
        fig.add_hline(y=30, line_color="green", line_dash="dot")
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        line, sig, hist = analytics.macd(c)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cc.index, y=hist.iloc[-lookback:], name="Hist"))
        fig.add_trace(go.Scatter(x=cc.index, y=line.iloc[-lookback:], name="MACD"))
        fig.add_trace(go.Scatter(x=cc.index, y=sig.iloc[-lookback:], name="Signal"))
        fig.update_layout(title="MACD", height=300)
        st.plotly_chart(fig, use_container_width=True)

    dd = analytics.drawdown_series(c)
    fig = px.area(dd, title="Drawdown from Peak")
    fig.update_layout(showlegend=False, yaxis_tickformat=".0%", height=280)
    st.plotly_chart(fig, use_container_width=True)
