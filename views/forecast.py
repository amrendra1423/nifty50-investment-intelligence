import plotly.graph_objects as go
import streamlit as st

from core import forecasting
from views.common import pct


def render(panel, close, rets, symbols, eq_ret):
    st.title("Price Forecasting")
    col1, col2, col3 = st.columns(3)
    sym = col1.selectbox("Stock", symbols)
    horizon = col2.slider("Horizon (trading days)", 5, 126, 21)
    model = col3.selectbox("Model", list(forecasting.MODELS))
    c = close[sym].dropna()

    fc = forecasting.forecast_with_bands(c, horizon, model)
    hist = c.iloc[-252:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="History"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Upper95"], name="95% band",
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Lower95"], name="95% band",
                             line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(255,140,0,0.18)"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Forecast"], name="Forecast",
                             line=dict(color="orangered", dash="dash")))
    fig.update_layout(height=500, title=f"{sym} — {horizon}-day forecast ({model})")
    st.plotly_chart(fig, use_container_width=True)

    chg = fc["Forecast"].iloc[-1] / c.iloc[-1] - 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Last Close", f"₹{c.iloc[-1]:,.1f}")
    c2.metric(f"Point forecast (+{horizon}d)", f"₹{fc['Forecast'].iloc[-1]:,.1f}", pct(chg, 2))
    c3.metric("95% range", f"₹{fc['Lower95'].iloc[-1]:,.0f} – ₹{fc['Upper95'].iloc[-1]:,.0f}")

    st.subheader("Walk-Forward Backtest")
    with st.spinner("Backtesting all models..."):
        cmp_ = forecasting.compare_models(c, horizon=min(horizon, 42), folds=4)
        bt, avg = forecasting.backtest(c, horizon=min(horizon, 42), folds=5, model=model)
    col1, col2 = st.columns(2)
    col1.dataframe(cmp_, use_container_width=True)
    col2.dataframe(bt, use_container_width=True, hide_index=True)
    st.caption(f"{model}: average out-of-sample MAPE {avg:.2f}% across {len(bt)} folds. "
               "Bands reflect historical volatility; forecasts are statistical "
               "extrapolations, not guarantees.")
