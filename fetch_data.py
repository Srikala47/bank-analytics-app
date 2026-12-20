"""
Run this once on your own laptop:   python fetch_data.py
It saves 5 years of daily adjusted close prices to data/prices_5y.csv.
Commit that file to GitHub so the app still works during the demo even if
Yahoo Finance blocks the Streamlit Cloud server.
Edit TICKERS to your group's four banks (same as DEFAULT_TICKERS in app.py).
"""
from pathlib import Path

import yfinance as yf

TICKERS = ["CENTRALBK.NS", "IOB.NS", "CANBK.NS", "UCOBANK.NS"]

raw = yf.download(TICKERS, period="5y", interval="1d", auto_adjust=True, progress=False)
close = raw["Close"][TICKERS].dropna(how="all").ffill().dropna()
close.columns = [t.replace(".NS", "") for t in close.columns]
close.index.name = "Date"

out = Path(__file__).parent / "data" / "prices_5y.csv"
out.parent.mkdir(exist_ok=True)
close.to_csv(out, float_format="%.4f")
print(f"Saved {len(close)} rows, {close.index.min().date()} to {close.index.max().date()} -> {out}")
