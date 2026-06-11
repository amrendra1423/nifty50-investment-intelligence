"""Shared helpers for dashboard views."""
import pandas as pd

RF = 0.065  # annual risk-free rate (Indian 10y G-sec approx)


def pct(x, d=1):
    return f"{x*100:.{d}f}%" if pd.notna(x) else "—"


def styled(df, fmt, gradient=None):
    """df.style.format(...) with graceful fallback if jinja2/matplotlib missing."""
    try:
        s = df.style.format(fmt)
        if gradient:
            try:
                import matplotlib  # noqa: F401  (needed by background_gradient)
                s = s.background_gradient(subset=gradient, cmap="RdYlGn")
            except ImportError:
                pass
        return s
    except (AttributeError, ImportError):
        return df
