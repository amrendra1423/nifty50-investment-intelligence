import numpy as np
import plotly.express as px
import streamlit as st

from core import risk
from views.common import pct


def render(panel, close, rets, symbols, eq_ret):
    st.title("Risk Analysis")
    sel = st.multiselect("Portfolio stocks (equal-weight)", symbols,
                         default=symbols[: min(10, len(symbols))])
    if len(sel) < 2:
        st.warning("Select at least 2 stocks.")
        st.stop()
    R = rets[sel].dropna()
    w = np.full(len(sel), 1 / len(sel))
    level = st.select_slider("Confidence level", [0.90, 0.95, 0.99], 0.95)

    pv = risk.portfolio_var(w, R, level)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Hist VaR {level:.0%} (1d)", pct(pv["Hist VaR (daily)"], 2))
    c2.metric(f"CVaR {level:.0%} (1d)", pct(pv["CVaR (daily)"], 2))
    c3.metric("Parametric VaR (1d)", pct(pv["Param VaR (daily)"], 2))
    c4.metric("Ann. Volatility", pct(pv["Ann. Vol"]))

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.imshow(R.corr(), color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, title="Return Correlation"),
                        use_container_width=True)
    with col2:
        rc = risk.risk_contributions(w, R)
        st.plotly_chart(px.bar(rc, title="Risk Contribution (share of portfolio variance)")
                        .update_layout(showlegend=False, yaxis_tickformat=".0%"),
                        use_container_width=True)

    pr = (R @ w)
    rv = risk.rolling_volatility(pr.rename("portfolio"), 21)
    fig = px.line(rv, title="Rolling 21-day Annualized Volatility")
    fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Stress Scenarios")
    st.dataframe(risk.stress_scenarios(R, w), use_container_width=True, hide_index=True)
