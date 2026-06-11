"""Headless smoke test for app.py: stubs streamlit + plotly, runs every page
against synthetic data, and fails on any exception in page logic.
Run: python tests/test_app_headless.py"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd


# ---------------- stub plotly ----------------
class _Fig:
    def __getattr__(self, name):
        def fn(*a, **k):
            return self
        return fn


def _fig(*a, **k):
    return _Fig()

px = types.ModuleType("plotly.express")
for f in ["line", "bar", "scatter", "area", "imshow", "pie"]:
    setattr(px, f, _fig)
go = types.ModuleType("plotly.graph_objects")
go.Figure = _fig
for f in ["Scatter", "Bar", "Candlestick"]:
    setattr(go, f, lambda *a, **k: None)
plotly = types.ModuleType("plotly")
plotly.express, plotly.graph_objects = px, go
sys.modules.update({"plotly": plotly, "plotly.express": px, "plotly.graph_objects": go})


# ---------------- stub streamlit ----------------
class StopExc(Exception):
    pass


class _Col:
    def metric(self, *a, **k):
        for v in list(a)[1:] + list(k.values()):
            assert v is None or isinstance(v, str), f"metric got non-str: {v!r}"

    def selectbox(self, label, options, **k):
        return list(options)[0]

    def slider(self, label, mn, mx, value=None, **k):
        return value if value is not None else mn

    def __getattr__(self, name):
        def fn(*a, **k):
            return None
        return fn

    def __enter__(self): return self
    def __exit__(self, *a): return False


class _St(types.ModuleType):
    PAGE = "Market Overview"
    stopped = False

    def __init__(self):
        super().__init__("streamlit")
        self.sidebar = self

    def radio(self, label, options, **k):
        return self.PAGE if label == "Navigate" else options[0]

    def selectbox(self, label, options, **k):
        return list(options)[0]

    def select_slider(self, label, options, value=None, *a, **k):
        return value if value is not None else (a[0] if a else list(options)[0])

    def slider(self, label, mn, mx, value=None, **k):
        return value if value is not None else mn

    def multiselect(self, label, options, default=None, **k):
        return default if default is not None else list(options)

    def number_input(self, label, mn, mx, value, **k):
        return value

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Col() for _ in range(n)]

    def cache_data(self, *a, **k):
        def deco(fn):
            return fn
        return deco(a[0]) if (a and callable(a[0])) else deco

    def stop(self):
        raise StopExc()

    def spinner(self, *a, **k):
        return _Col()

    def __getattr__(self, name):
        def fn(*a, **k):
            return None
        return fn


st_stub = _St()
sys.modules["streamlit"] = st_stub


# ---------------- synthetic data into a temp data dir ----------------
def make_data(data_dir, n_days=900, n_stocks=10, seed=11):
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    for i in range(n_stocks):
        mu, sig = rng.uniform(-0.0002, 0.001), rng.uniform(0.01, 0.03)
        c = 100 * np.exp(np.cumsum(rng.normal(mu, sig, n_days)))
        pd.DataFrame({
            "Date": dates, "Symbol": f"STK{i}", "Open": c * 0.999, "High": c * 1.012,
            "Low": c * 0.988, "Close": c, "Volume": rng.integers(1e5, 1e6, n_days),
        }).to_csv(os.path.join(data_dir, f"STK{i}.csv"), index=False)


def run_page(page):
    _St.PAGE = page
    src = open(os.path.join(ROOT, "app.py")).read()
    code = compile(src, "app.py", "exec")
    g = {"__name__": "__main__", "__file__": os.path.join(ROOT, "app.py")}
    try:
        exec(code, g)
    except StopExc:
        raise AssertionError(f"page '{page}' called st.stop()")


def main():
    import shutil
    import tempfile
    data_dir = tempfile.mkdtemp(prefix="n50_test_")
    os.environ["N50_DATA_DIR"] = data_dir
    make_data(data_dir)
    try:
        for page in ["Market Overview", "Stock Explorer", "Forecasting",
                     "Risk Analysis", "Portfolio Optimizer", "ML Insights"]:
            run_page(page)
            print(f"  ok: {page}")
        print("ALL PAGES PASSED")
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
