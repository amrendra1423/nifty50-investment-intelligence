"""Flexible NIFTY-50 data loader.

Understands the layout:
    data/data/                      Kaggle NIFTY-50 per-stock CSVs (+ NIFTY50_all.csv)
    data/Data(additional)/INDEX/    NSE index benchmarks (NIFTY 50, sectoral, VIX...)
    data/Data(additional)/SCRIP/    full NSE stock universe (one CSV per scrip)

Falls back to scanning any CSVs recursively for other layouts.
"""
from __future__ import annotations

import glob
import os

import pandas as pd

DATE_CANDIDATES = ["date", "datetime", "timestamp"]
CLOSE_CANDIDATES = ["close", "adj close", "adj_close", "closing price", "close price", "ltp"]
SYMBOL_CANDIDATES = ["symbol", "ticker", "stock", "name", "company"]
OHLCV = {
    "open": ["open"],
    "high": ["high"],
    "low": ["low"],
    "close": CLOSE_CANDIDATES,
    "volume": ["volume", "vol", "qty", "quantity", "total traded quantity"],
}
SKIP_NAMES = ("meta", "_synthetic")

# NSE ticker renames in the Kaggle NIFTY-50 dataset — stitch legacy symbols
# onto their successors so each company keeps its full history.
RENAMES = {
    "MUNDRAPORT": "ADANIPORTS", "UTIBANK": "AXISBANK", "BAJAUTOFIN": "BAJFINANCE",
    "BHARTI": "BHARTIARTL", "HEROHONDA": "HEROMOTOCO", "HINDALC0": "HINDALCO",
    "HINDLEVER": "HINDUNILVR", "INFOSYSTCH": "INFY", "JSWSTL": "JSWSTEEL",
    "KOTAKMAH": "KOTAKBANK", "TELCO": "TATAMOTORS", "TISCO": "TATASTEEL",
    "UNIPHOS": "UPL", "SESAGOA": "VEDL", "SSLT": "VEDL", "ZEETELE": "ZEEL",
}


def _find_col(cols, candidates):
    low = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for c in cols:  # partial match fallback
        for cand in candidates:
            if cand in c.lower():
                return c
    return None


def _normalize(df: pd.DataFrame, symbol_hint: str | None = None) -> pd.DataFrame:
    """Return tidy frame: Date, Symbol, Open, High, Low, Close, Volume."""
    date_col = _find_col(df.columns, DATE_CANDIDATES)
    if date_col is None:
        raise ValueError("No date column found")
    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(df[date_col], errors="coerce")
    if out["Date"].isna().mean() > 0.5:
        out["Date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)

    sym_col = _find_col(df.columns, SYMBOL_CANDIDATES)
    if sym_col is not None and df[sym_col].nunique() >= 1:
        out["Symbol"] = df[sym_col].astype(str).str.strip()
    else:
        out["Symbol"] = symbol_hint or "STOCK"

    for std, cands in OHLCV.items():
        col = _find_col(df.columns, cands)
        if col is not None:
            out[std.capitalize()] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )
    if "Close" not in out.columns:
        raise ValueError("No close-price column found")
    return out.dropna(subset=["Date", "Close"]).sort_values("Date")


def _read(path: str, symbol_hint: str | None = None) -> pd.DataFrame | None:
    try:
        return _normalize(pd.read_csv(path), symbol_hint)
    except Exception:
        return None


def _find_dir(data_dir: str, *parts: str) -> str | None:
    """Locate a sub-directory case-insensitively, e.g. ('data',) or ('INDEX',)."""
    target = parts[-1].lower()
    for root, dirs, _ in os.walk(data_dir):
        for d in dirs:
            if d.lower() == target:
                return os.path.join(root, d)
    return None


def stocks_dir(data_dir: str) -> str | None:
    return _find_dir(data_dir, "data")


def index_dir(data_dir: str) -> str | None:
    return _find_dir(data_dir, "INDEX")


def scrip_dir(data_dir: str) -> str | None:
    return _find_dir(data_dir, "SCRIP")


def load_data(data_dir: str, extra_symbols: list[str] | None = None) -> pd.DataFrame:
    """Load the NIFTY-50 stock panel (plus optional extra scrips) as a tidy frame."""
    frames = []
    sdir = stocks_dir(data_dir)
    if sdir:
        combined = os.path.join(sdir, "NIFTY50_all.csv")
        if os.path.isfile(combined):  # one read instead of 50
            f = _read(combined)
            if f is not None:
                frames.append(f)
        if not frames:
            for path in sorted(glob.glob(os.path.join(sdir, "*.csv"))):
                base = os.path.splitext(os.path.basename(path))[0]
                if any(s in base.lower() for s in SKIP_NAMES) or base == "NIFTY50_all":
                    continue
                f = _read(path, base.upper())
                if f is not None:
                    frames.append(f)
    else:  # generic fallback: every CSV under data_dir
        for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
            low = path.lower()
            if any(s in low for s in SKIP_NAMES) or os.sep + "index" + os.sep in low \
                    or os.sep + "scrip" + os.sep in low:
                continue
            base = os.path.splitext(os.path.basename(path))[0]
            f = _read(path, base.upper())
            if f is not None:
                frames.append(f)

    for sym in extra_symbols or []:
        f = load_scrip(data_dir, sym)
        if f is not None:
            frames.append(f)

    if not frames:
        raise FileNotFoundError(f"No usable CSV files found in {data_dir}")
    panel = pd.concat(frames, ignore_index=True)
    panel["Symbol"] = panel["Symbol"].replace(RENAMES)
    panel = panel.drop_duplicates(subset=["Date", "Symbol"]).sort_values(["Symbol", "Date"])
    return panel.reset_index(drop=True)


def list_indices(data_dir: str) -> list[str]:
    idir = index_dir(data_dir)
    if not idir:
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(idir) if f.endswith(".csv"))


def load_index(data_dir: str, name: str) -> pd.Series | None:
    """Close series of a benchmark index (e.g. 'NIFTY 50')."""
    idir = index_dir(data_dir)
    if not idir:
        return None
    path = os.path.join(idir, f"{name}.csv")
    f = _read(path, name) if os.path.isfile(path) else None
    if f is None:
        return None
    return f.set_index("Date")["Close"].rename(name)


def list_scrips(data_dir: str) -> list[str]:
    sdir = scrip_dir(data_dir)
    if not sdir:
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(sdir) if f.endswith(".csv"))


def load_scrip(data_dir: str, symbol: str) -> pd.DataFrame | None:
    sdir = scrip_dir(data_dir)
    if not sdir:
        return None
    path = os.path.join(sdir, f"{symbol}.csv")
    return _read(path, symbol) if os.path.isfile(path) else None


def close_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """Wide matrix of close prices: index=Date, columns=Symbol."""
    m = panel.pivot_table(index="Date", columns="Symbol", values="Close", aggfunc="last")
    return m.sort_index()


def returns_matrix(panel: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    import numpy as np
    m = close_matrix(panel)
    if log:
        return np.log(m / m.shift(1)).dropna(how="all")
    return m.pct_change().dropna(how="all")
