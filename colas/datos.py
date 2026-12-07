"""BTC-USD diario de Yahoo Finance, con caché local para que el estudio sea reproducible."""
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "datos" / "btc_usd.csv"


def bajar(fin="2026-12-04", refrescar=False):
    """Cierres diarios (00:00 UTC, 7 días por semana) hasta `fin` inclusive y r = 100·ln(C_t / C_{t-1}).

    La primera vez descarga de Yahoo y guarda datos/btc_usd.csv. Después lee ese archivo.
    """
    if CACHE.exists() and not refrescar:
        d = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        d = yf.download("BTC-USD", start="2014-09-01", interval="1d", progress=False, auto_adjust=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Close"]].dropna()
        d.index = pd.to_datetime(d.index).tz_localize(None)
        CACHE.parent.mkdir(exist_ok=True)
        d.to_csv(CACHE)
    d = d[d.index <= fin].copy()
    d["r"] = 100 * np.log(d.Close).diff()
    return d.dropna(subset=["r"])
