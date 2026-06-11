"""NIFTY-50 Investment Intelligence Platform — Streamlit dashboard.

Run:  streamlit run app.py
Data: ./data  (Kaggle NIFTY-50 per-stock CSVs; optional Data(additional)
      INDEX benchmarks and SCRIP full-NSE universe are auto-detected)
"""
import os

import streamlit as st

from core.data_loader import (close_matrix, list_indices, list_scrips,
                              load_data, load_index)
from views import explorer, forecast, ml_view, optimizer, overview, risk_view

st.set_page_config(page_title="NIFTY-50 Investment Intelligence",
                   page_icon="📈", layout="wide")

DATA_DIR = os.environ.get(
    "N50_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)

PAGES = {
    "Market Overview": overview,
    "Stock Explorer": explorer,
    "Forecasting": forecast,
    "Risk Analysis": risk_view,
    "Portfolio Optimizer": optimizer,
    "ML Insights": ml_view,
}


@st.cache_data(show_spinner="Loading market data...")
def get_data(extra: tuple = ()):
    panel = load_data(DATA_DIR, extra_symbols=list(extra))
    close = close_matrix(panel)
    rets = close.pct_change()
    return panel, close, rets


@st.cache_data(show_spinner=False)
def get_benchmark(name: str):
    return load_index(DATA_DIR, name)


st.sidebar.title("📈 NIFTY-50 Intelligence")
page = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.markdown("---")

# optional: pull extra stocks from the full NSE universe (SCRIP folder)
scrips = list_scrips(DATA_DIR)
extra = ()
if scrips:
    extra = tuple(st.sidebar.multiselect(
        f"Add stocks from full NSE universe ({len(scrips):,} available)", scrips))

try:
    panel, close, rets = get_data(extra)
except FileNotFoundError:
    st.error(f"No CSV data found. Put your NIFTY-50 CSV files in: {DATA_DIR}")
    st.stop()

symbols = list(close.columns)

# benchmark index for beta/alpha, market regime and overview
indices = list_indices(DATA_DIR)
market_ret = rets.mean(axis=1).rename("Equal-Weight Universe")
if indices:
    default = indices.index("NIFTY 50") if "NIFTY 50" in indices else 0
    bench_name = st.sidebar.selectbox("Benchmark index", indices, index=default)
    bench = get_benchmark(bench_name)
    if bench is not None and len(bench) > 60:
        market_ret = bench.pct_change().reindex(close.index).rename(bench_name)

st.sidebar.markdown("---")
d0, d1 = close.index.min().date(), close.index.max().date()
st.sidebar.caption(f"{len(symbols)} stocks · {d0} → {d1} · {len(close):,} trading days")
st.sidebar.caption("Educational analytics — not investment advice.")

PAGES[page].render(panel, close, rets, symbols, market_ret)
