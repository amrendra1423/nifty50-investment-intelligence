import plotly.express as px
import streamlit as st

from core import ml_insights
from views.common import styled


def render(panel, close, rets, symbols, market_ret):
    st.title("ML Insights")

    st.subheader("Stock Clustering (k-means on risk/return features)")
    k = st.slider("Clusters", 2, 6, 4)
    cl = ml_insights.cluster_stocks(rets, k)
    fig = px.scatter(cl, x="AnnVol", y="AnnRet", color="Profile", text=cl.index,
                     hover_data=["Beta", "MaxDD"], height=500)
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      xaxis_title="Ann. Volatility", yaxis_title="Ann. Return")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(styled(cl, {"AnnRet": "{:.1%}", "AnnVol": "{:.1%}",
                             "Beta": "{:.2f}", "MaxDD": "{:.1%}"}),
                 use_container_width=True, height=350)

    st.subheader("Momentum & Trend Signals")
    sig = ml_insights.momentum_signals(close)
    st.dataframe(styled(sig, {"12-1M Momentum": "{:.1%}", "3M Momentum": "{:.1%}",
                              "RSI(14)": "{:.0f}", "Signal Score": "{:.1f}"},
                        gradient=["Signal Score"]),
                 use_container_width=True, height=420)

    st.subheader("Market Volatility Regimes")
    regimes = ml_insights.detect_regimes(market_ret)
    dfp = regimes.dropna().reset_index().rename(columns={"index": "Date"})
    fig = px.scatter(dfp, x="Date", y="Volatility", color="Regime",
                     color_discrete_map={"Calm": "green", "Normal": "orange",
                                         "Turbulent": "red"},
                     height=380)
    fig.update_traces(marker_size=4)
    fig.update_layout(yaxis_tickformat=".0%",
                      title=f"{market_ret.name or 'Market'} — Rolling Volatility Regime")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(styled(ml_insights.regime_summary(market_ret, regimes), {
        "Ann. Return": "{:.1%}", "Ann. Vol": "{:.1%}", "Worst Day": "{:.2%}"}),
        use_container_width=True)
    st.caption("Regimes are classified by rolling 21-day volatility terciles.")
