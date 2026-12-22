"""
Finlytix – PSU bank analytics
Portfolio Optimisation · ARDL · Algorithmic Trading  (1-Year & 5-Year)

Navigation works like a folder explorer: open a folder in the sidebar, then
click an item to see one chart at a time with an auto-generated summary.
Run locally:   streamlit run app.py
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as _dt, timezone as _tz
from pathlib import Path
import re as _re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import analytics as an
import ml_lab as ml

st.set_page_config(
    page_title="FINLYTIX",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="auto",
)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# Every bank offered in the dropdowns. To offer another one, add its name and NSE symbol here.
BANK_UNIVERSE = {
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Axis Bank": "AXISBANK.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "Bank of Baroda": "BANKBARODA.NS",
    "Punjab National Bank": "PNB.NS",
    "Canara Bank": "CANBK.NS",
    "Union Bank of India": "UNIONBANK.NS",
    "Indian Bank": "INDIANB.NS",
    "Bank of India": "BANKINDIA.NS",
    "Bank of Maharashtra": "MAHABANK.NS",
    "Indian Overseas Bank": "IOB.NS",
    "UCO Bank": "UCOBANK.NS",
    "Central Bank of India": "CENTRALBK.NS",
    "Punjab & Sind Bank": "PSB.NS",
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "Federal Bank": "FEDERALBNK.NS",
    "AU Small Finance Bank": "AUBANK.NS",
    "Bandhan Bank": "BANDHANBNK.NS",
    "Yes Bank": "YESBANK.NS",
    "RBL Bank": "RBLBANK.NS",
}
DEFAULT_BANKS = ["Central Bank of India", "Indian Overseas Bank", "Canara Bank", "UCO Bank"]
MIN_BANKS, MAX_BANKS = 2, 8  # correlation and portfolios need two; charts have eight distinct colours
MAX_ARDL_X = 3  # each extra variable multiplies the number of lag combinations to test
APP_TITLE = "FINLYTIX"
APP_TAGLINE = "PSU bank analytics"
PERIODS = {"1 Year": 1, "5 Years": 5}
BUNDLED = Path(__file__).parent / "data" / "prices_5y.csv"
# One colour per bank, used on every page. The order is checked for colour-blind separation.
COLORS = ["#0E9494", "#4A5BC4", "#C77700", "#B32D5E", "#7A5CC0", "#4F7F2A", "#0077B6", "#A0522D"]
TEAL, INDIGO, AMBER, INK, MUTED = "#0E9494", "#4A5BC4", "#C77700", "#0b192c", "#64748b"
GAIN, LOSS = "#15803d", "#b91c1c"
# Loss -> neutral -> gain, always centred on zero
DIVERGING = ["#b91c1c", "#f0b4ae", "#f3f5f7", "#a5d6bb", "#15803d"]
ARDL_FORMS = ["Log returns (stationary)", "Log prices (levels)"]

SECTIONS = {
    "ml": ("", "Smart Suggestions", "Buy, hold or sell? Three machine learning models and three plain checks, turned into one clear suggestion."),
    "market": ("", "Market & NIFTY", "Live prices, comparison with NIFTY, beta, returns by year and a bank explorer."),
    "research": ("", "Research & Alerts", "Market movers, a screener, company fundamentals, news sentiment and price alerts."),
    "data": ("", "Data & EDA", "Prices, returns, risk, correlation and drawdowns for your chosen banks."),
    "portfolio": ("", "Portfolio Optimisation", "Markowitz mean-variance: Max Sharpe, Min Variance, efficient frontier."),
    "ardl": ("", "ARDL Model", "How one bank's returns depend on its own past and on the other banks."),
    "algo": ("", "Algorithmic Trading", "Rule-based strategies backtested against buy-and-hold."),
    "compare": ("", "1Y vs 5Y", "Every analysis side by side for both time windows."),
}

VIEWS = {
    "ml": [
        ("advice", "What should I do?", "A suggestion for your money, with the reasons and the risk"),
        ("clues", "Numbers that matter", "What to look at for returns, safety or calm, and how every bank scores"),
        ("predict", "ML predictions", "What three models expect for each bank"),
        ("tree", "Inside the decision tree", "Follow the yes/no questions for any bank"),
        ("drivers", "What the models look at", "Which clues matter most"),
        ("score", "Can you trust them?", "Test results against plain guessing"),
    ],
    "data": [
        ("prices", "Price trend", "How each bank's share price moved"),
        ("stats", "Risk–return table", "Return, volatility, Sharpe, drawdown"),
        ("corr", "Correlation", "How closely the banks move together"),
        ("dist", "Return distribution", "Spread and extremes of daily returns"),
        ("dd", "Drawdowns", "Falls from previous peaks"),
        ("download", "Download data", "Get the price data as CSV"),
    ],
    "portfolio": [
        ("frontier", "Efficient frontier", "Best possible risk–return trade-offs"),
        ("weights", "Optimal weights", "How much to put in each bank"),
        ("scorecard", "Portfolio scorecard", "Return, risk and Sharpe compared"),
        ("growth", "Growth of ₹1", "What your money would have become, year by year"),
        ("forecast", "Forecast", "Simulated future value of each portfolio"),
        ("inputs", "Model inputs", "Expected returns and covariance matrix"),
    ],
    "ardl": [
        ("adf", "Stationarity test", "ADF unit-root test on prices and returns"),
        ("model", "Model & coefficients", "Selected lags and what is significant"),
        ("fit", "Actual vs fitted", "How well the model tracks the data"),
        ("diag", "Diagnostics", "Residual checks for a valid model"),
        ("bounds", "Bounds test", "Is there a long-run relationship?"),
        ("lag", "Distributed lag test", "Does another bank's past price help explain this one?"),
        ("lagsum", "Lag results: 1 and 5 years", "Every bank pair, live and from our report"),
        ("output", "Full output", "Complete statsmodels summary"),
    ],
    "algo": [
        ("signals", "Price & signals", "Where the strategy bought and sold"),
        ("equity", "Equity curve", "Strategy vs buy-and-hold growth"),
        ("drawdown", "Drawdown", "Worst losses along the way"),
        ("metrics", "Performance metrics", "Return, Sharpe, win rate and more"),
        ("trades", "Trade log", "Every round-trip trade"),
        ("scoreboard", "Strategy scoreboard", "All strategies on every chosen bank"),
        ("heatmap", "Parameter heat-map", "How sensitive results are to settings"),
    ],
    "market": [
        ("value", "Live P/E and P/B", "Is each share cheap or expensive right now, compared with its own past?"),
        ("live", "Live market", "Today's prices, moves and the bank sector heatmap"),
        ("vs_nifty", "Banks vs NIFTY", "Performance against NIFTY 50, BANK or PSU BANK"),
        ("beta", "Beta & alpha", "How strongly each bank moves with the market"),
        ("returns", "Returns by year", "Calendar-year, custom-period and rolling returns"),
        ("explorer", "Bank explorer", "Compare any of 23 banks on growth, risk, falls and more"),
        ("chart", "Candlestick chart", "Price candles, volume and moving averages"),
    ],
    "research": [
        ("movers", "Market movers", "Top gainers, losers and most active banks today"),
        ("screener", "Stock screener", "Find banks that fit your goal, such as cheap or high dividend"),
        ("fundamentals", "Company fundamentals", "Key ratios, profit and dividends in plain words"),
        ("news", "News & sentiment", "Latest headlines tagged positive, neutral or negative"),
        ("alerts", "Price alerts", "Watchlist, target prices and % move notifications"),
    ],
    "compare": [
        ("risk", "Risk & return", "Returns and risk in both windows"),
        ("weights", "Portfolio weights", "How optimal weights shift"),
        ("ardl", "ARDL results", "Model fit for each bank, both windows"),
        ("trading", "Trading results", "Strategy returns in both windows"),
    ],
}

# ---------------------------------------------------------------------------
# STYLING
# ---------------------------------------------------------------------------
def star_tile(seed: int, count: int, size: tuple, glints: int, w: int = 900, h: int = 700) -> str:
    """One seamless tile of stars as an inline image. Every star stays clear of the edges so tiles join invisibly."""
    rng = np.random.default_rng(seed)
    tint = ["#ffffff", "#ffffff", "#ffffff", "#a5f3e4", "#b9c6ff", "#ffe3bf"]
    out = ""
    for k in range(count):
        x, y, rad = rng.uniform(16, w - 16), rng.uniform(16, h - 16), rng.uniform(*size)
        c, o = tint[rng.integers(len(tint))], rng.uniform(0.35, 0.95)
        if k < glints:  # brighter stars get a soft halo and four thin rays
            g = rad * rng.uniform(5, 8)
            out += (f"<circle cx='{x:.0f}' cy='{y:.0f}' r='{rad * 3.2:.1f}' fill='{c}' opacity='.13'/>"
                    f"<path d='M{x:.1f} {y - g:.1f}L{x + rad * .45:.1f} {y:.1f}L{x:.1f} {y + g:.1f}L{x - rad * .45:.1f} {y:.1f}Z"
                    f"M{x - g:.1f} {y:.1f}L{x:.1f} {y + rad * .45:.1f}L{x + g:.1f} {y:.1f}L{x:.1f} {y - rad * .45:.1f}Z' fill='{c}' opacity='.75'/>")
            o = 1
        out += f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{rad:.2f}' fill='{c}' opacity='{o:.2f}'/>"
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}'>{out}</svg>"
    return 'url("data:image/svg+xml,' + svg.replace("%", "%25").replace("#", "%23").replace("<", "%3C").replace(">", "%3E") + '")'


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, p, li, label, input, button {
  font-family: 'Inter', sans-serif;
}
h1, h2, h3, h4 {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  letter-spacing: -0.025em;
}
#MainMenu, footer { visibility: hidden; }

/* Background image + subtle geometric financial grid */
.stApp {
  background: #f2f5f7 !important;
  color: #0b192c !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"], section.main {
  background: transparent !important;
}
.block-container {
  /* 4.25rem clears Streamlit's 60px toolbar, which would otherwise catch clicks */
  padding: 4.25rem clamp(1rem, 2.4vw, 3rem) 3rem !important;
  max-width: 2200px !important;
  width: 100% !important;
}

/* ---------- Sidebar scrolling fix & dark teal theme ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #091d26 0%, #0d2e3a 55%, #081820 100%) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
  height: 100vh !important;
  max-height: 100vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
}
section[data-testid="stSidebar"] > div:first-child {
  height: 100vh !important;
  max-height: 100vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  scrollbar-width: thin;
  scrollbar-color: rgba(45, 212, 191, 0.45) transparent;
}
section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
  width: 6px;
}
section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
  background: rgba(45, 212, 191, 0.45);
  border-radius: 999px;
}
[data-testid="stSidebarContent"] {
  padding-top: 0.65rem !important;
  padding-bottom: 2.5rem !important;
  overflow-y: auto !important;
}
section[data-testid="stSidebar"] * { color: #d6eaed !important; }
.sb-brand {
  display: flex; align-items: center; gap: 12px; padding: 4px 2px 16px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09); margin-bottom: 12px;
}
.sb-logo {
  width: 44px; height: 44px; flex: 0 0 44px; border-radius: 13px;
  background: #0b7a7a;
  display: flex; align-items: center; justify-content: center;
  
}
section[data-testid="stSidebar"] .sb-name {
  font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.55rem;
  color: #ffffff !important; letter-spacing: -0.02em; line-height: 1.2;
}
section[data-testid="stSidebar"] .fx { color: #ffffff !important; }
section[data-testid="stSidebar"] .sb-sub { font-size: 0.72rem; color: #84b0b5 !important; margin-top: 2px; }
section[data-testid="stSidebar"] .sb-label {
  font-size: 0.66rem; font-weight: 700; color: #5eead4 !important;
  margin: 16px 0 6px 6px;
}
.sb-mkt {
  background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 14px; padding: 10px 12px; margin-bottom: 4px;
}
.sb-mkt-top {
  display: flex; justify-content: space-between; align-items: center; font-size: 0.68rem;
  font-weight: 700; margin-bottom: 4px;
}
section[data-testid="stSidebar"] .sb-mkt-top > span:first-child { color: #5eead4 !important; }
.sb-live { display: flex; align-items: center; gap: 6px; font-size: 0.64rem; }
.sb-live i { width: 7px; height: 7px; border-radius: 50%; background: #f87171; display: inline-block; }
.sb-live.on i { background: #22c55e; animation: mkPulse 1.6s infinite; }
.sb-mkt-row {
  display: flex; justify-content: space-between; align-items: center; padding: 5px 0;
  font-size: 0.8rem; border-top: 1px solid rgba(255, 255, 255, 0.07);
}
section[data-testid="stSidebar"] .sb-mkt-row b {
  color: #ffffff !important; font-weight: 700; margin-right: 8px; font-variant-numeric: tabular-nums;
}
section[data-testid="stSidebar"] .sb-mkt-row em { font-style: normal; font-weight: 700; font-size: 0.76rem; }
section[data-testid="stSidebar"] .sb-mkt-row em.u { color: #4ade80 !important; }
section[data-testid="stSidebar"] .sb-mkt-row em.d { color: #f87171 !important; }
section[data-testid="stSidebar"] .stButton button {
  background: transparent !important; border: 1px solid transparent !important;
  border-radius: 12px !important; padding: 0.5rem 0.75rem !important; justify-content: flex-start !important;
  box-shadow: none !important; transition: all 0.16s ease !important; min-height: 40px;
}
section[data-testid="stSidebar"] .stButton button:hover {
  background: rgba(255, 255, 255, 0.08) !important; border-color: rgba(94, 234, 212, 0.25) !important;
}
section[data-testid="stSidebar"] .stButton button p { color: #d6eaed !important; font-weight: 500 !important; font-size: 0.94rem !important; }
section[data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"],
section[data-testid="stSidebar"] .stButton button span[class*="material"] { color: #5eead4 !important; }
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, rgba(0, 163, 163, 0.30), rgba(60, 72, 143, 0.22)) !important;
  border: 1px solid rgba(94, 234, 212, 0.42) !important; box-shadow: inset 3px 0 0 #2dd4bf !important;
}
section[data-testid="stSidebar"] button[kind="primary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
  color: #ffffff !important; font-weight: 700 !important;
}
section[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button,
section[data-testid="stSidebar"] [data-testid="column"] .stButton button {
  min-height: 34px; padding: 0.3rem 0.7rem !important; border-radius: 0 10px 10px 0 !important;
  border: 0 !important; border-left: 1px solid rgba(255, 255, 255, 0.16) !important;
}
section[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button p,
section[data-testid="stSidebar"] [data-testid="column"] .stButton button p {
  font-size: 0.84rem !important; color: #a7c7cb !important;
}
section[data-testid="stSidebar"] [data-testid="stColumn"] button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stColumn"] button[data-testid="stBaseButton-primary"] {
  background: rgba(45, 212, 191, 0.18) !important; border-left: 2px solid #2dd4bf !important; box-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stColumn"] button[kind="primary"] p,
section[data-testid="stSidebar"] [data-testid="stColumn"] button[data-testid="stBaseButton-primary"] p {
  color: #ffffff !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] {
  background: rgba(255, 255, 255, 0.06); border-radius: 12px; padding: 4px; gap: 4px !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] {
  flex: 1; justify-content: center; margin: 0 !important; border-radius: 9px; padding: 6px 10px;
  transition: background 0.15s ease; cursor: pointer;
}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] > div:first-child { display: none !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
  background: #2dd4bf; box-shadow: 0 4px 12px rgba(45, 212, 191, 0.32);
}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) * {
  color: #06252b !important; font-weight: 700 !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] {
  background: rgba(255, 255, 255, 0.05) !important; border: 1px solid rgba(255, 255, 255, 0.10) !important;
  border-radius: 14px !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { background: transparent !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] * { color: #d6eaed !important; }
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
  color: #0b192c !important; -webkit-text-fill-color: #0b192c !important;
}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button * { color: #00A3A3 !important; }
section[data-testid="stSidebar"] .sb-foot {
  margin-top: 18px; padding-top: 12px; border-top: 1px solid rgba(255, 255, 255, 0.08);
  font-size: 0.7rem; line-height: 1.7; color: #7ca7ac !important;
}
section[data-testid="stSidebar"] .sb-foot div { color: #7ca7ac !important; }

/* ---------- Live Market Command Bar (Static Grid replacing horizontal marquee) ---------- */
.mk-command { background: #0b192c; border-radius: 14px; padding: 12px 16px; margin-bottom: 20px; }
.mk-cmd-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
.mk-cmd-title { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.9rem; font-weight: 700; color: #ffffff !important; }
.mk-status {
  display: inline-flex; align-items: center; gap: 8px; font-size: 0.78rem; font-weight: 600;
  color: #e2e8f0 !important; background: rgba(255, 255, 255, 0.08); border-radius: 999px;
  padding: 4px 12px; white-space: nowrap;
}
.mk-dot { width: 8px; height: 8px; border-radius: 50%; background: #94a3b8; }
.mk-status.open .mk-dot { background: #22c55e; animation: mkPulse 1.6s infinite; }
.mk-status.closed .mk-dot { background: #f87171; }
@keyframes mkPulse {
  0% { box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.65); }
  70% { box-shadow: 0 0 0 8px rgba(34, 197, 94, 0); }
  100% { box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
}
.mk-grid-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(136px, 1fr)); gap: 12px 0; }
.mk-pill-card { padding: 2px 12px; white-space: nowrap; border-left: 3px solid var(--c, #475569); }
.mk-pill-top {
  display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 3px;
}
.mk-pill-sym {
  font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.78rem; font-weight: 700; color: #cbd5e1 !important;
}
.mk-pill-px {
  font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.02rem; font-weight: 800; color: #ffffff !important;
  font-variant-numeric: tabular-nums;
}
.mk-up { color: #16a34a !important; font-weight: 700; }
.mk-dn { color: #dc2626 !important; font-weight: 700; }
.mk-command .mk-up { color: #4ade80 !important; font-size: 0.75rem; }
.mk-command .mk-dn { color: #f87171 !important; font-size: 0.75rem; }

/* ---------- Hero & Home Header ---------- */
.hero { padding: 6px 0 16px; margin-bottom: 18px; border-bottom: 1px solid #d5dee6; }
.hero h1 { color: #0b192c !important; font-weight: 800 !important; font-size: 2.2rem !important; line-height: 1.15; margin: 0; padding: 0; }
.hero p { color: #475569 !important; margin: 6px 0 0; font-size: 1.05rem; }
.hero-meta { display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 14px; font-size: 0.86rem; color: #475569; }
.hero-meta span { display: inline-flex; align-items: center; }
.hero-meta b { color: #0b192c; font-weight: 600; }
.home-head {
  display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding: 8px 0 18px; border-bottom: 1px solid #cbd7e2; margin-bottom: 20px;
}
.home-head h1 { color: #0b192c !important; font-size: 2.15rem; font-weight: 800 !important; margin: 0; }
.home-head p { color: #3d5163 !important; margin: 5px 0 0; font-size: 1rem; }
.home-pill {
  background: rgba(255, 255, 255, 0.92); border: 1px solid #cbd7e2; border-radius: 999px;
  padding: 6px 14px; font-size: 0.85rem; font-weight: 600; color: #0b192c;
  box-shadow: 0 4px 12px rgba(11, 25, 44, 0.05);
}

/* ---------- Buttons everywhere ---------- */
[data-testid="stMain"] .stButton button,
section.main .stButton button,
[data-testid="stMain"] .stDownloadButton button {
  border-radius: 12px !important;
  border: 1.5px solid #cbd7e2 !important;
  background: rgba(255, 255, 255, 0.95) !important;
  color: #0b192c !important;
  font-weight: 700 !important;
  padding: 0.55rem 1.1rem !important;
  box-shadow: none !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}
[data-testid="stMain"] .stButton button:hover,
[data-testid="stMain"] .stDownloadButton button:hover {
  background: #e6f3f3 !important;
  border-color: #0b7a7a !important;
}
[data-testid="stMain"] button[kind="primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
  background: #0b7a7a !important;
  border: none !important;
  color: #ffffff !important;
  box-shadow: none !important;
}
[data-testid="stMain"] button[kind="primary"] p,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] p {
  color: #ffffff !important; font-weight: 700 !important;
}
[data-testid="stMain"] button[kind="primary"]:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {
  background: #075e5e !important;
}

/* ---------- Cards, Metrics, Charts, Tables ---------- */
.sec-title {
  font-family: 'Plus Jakarta Sans', sans-serif !important; font-weight: 800 !important; font-size: 1.35rem !important;
  color: #0b192c; margin: 6px 0 14px !important; display: flex; align-items: center; gap: 10px;
}
.sec-count {
  font-family: 'Inter', sans-serif; font-weight: 700; font-size: 0.78rem; color: #0f5f5f;
  background: #dff3f2; border-radius: 999px; padding: 3px 10px;
}
.sec-title2 { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.25rem; color: #0b192c; margin: 22px 0 4px; }
.sec-note { color: #475569; font-size: 0.92rem; margin-bottom: 12px; }
.input-heading { font-size: 1.35rem; font-weight: 800; color: #0b192c; margin: 0 0 14px; line-height: 1.3; }

.tick { background: #ffffff; border: 1px solid #d5dee6; border-top: 4px solid var(--c, #0e9494); border-radius: 14px; padding: 16px 18px 14px; }
.tick-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
.tick-sym { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.08rem; color: #0b192c; }
.tick-name { font-size: 0.8rem; color: #5b6b7a; margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tick-px { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.55rem; color: #0b192c; margin: 10px 0 2px; }
.tick-pill { font-size: 0.8rem; font-weight: 700; padding: 3px 10px; border-radius: 999px; white-space: nowrap; }
.tick-pill.up { background: #dcfce7; color: #166534; }
.tick-pill.down { background: #fee2e2; color: #991b1b; }
.tick svg { display: block; width: 100%; height: 52px; margin: 4px 0 6px; }
.tick-meta {
  display: flex; justify-content: space-between; font-size: 0.78rem; color: #5b6b7a;
  border-top: 1px solid #e2e8f0; padding-top: 8px;
}
.tick-meta b { color: #0b192c; font-weight: 700; }
.mk-chg { font-size: 0.82rem; font-weight: 600; margin: -2px 0 4px; }
.mk-chg.pos { color: #15803d; }
.mk-chg.neg { color: #b91c1c; }
.mk-range { display: flex; align-items: center; gap: 8px; font-size: 0.72rem; color: #5b6b7a; margin-top: 4px; }
.mk-rbar { flex: 1; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #fecaca, #e2e8f0, #bbf7d0); position: relative; }
.mk-rbar i { position: absolute; top: -3px; width: 3px; height: 11px; border-radius: 2px; background: #0b192c; transform: translateX(-50%); }


[class*="st-key-tile_"] {
  background: #ffffff !important; border: 1px solid #cbd7e2 !important; border-top: 4px solid #00A3A3 !important;
  border-radius: 20px !important; padding: 26px 24px 20px !important; min-height: 280px;
  box-shadow: 0 8px 24px rgba(11, 25, 44, 0.07) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}
[class*="st-key-tile_"]:hover { transform: translateY(-4px); box-shadow: 0 16px 34px rgba(11, 25, 44, 0.13) !important; }
.tile-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.45rem; color: #0b192c; margin: 2px 0 8px; }
.tile-desc { color: #475569; font-size: 0.98rem; line-height: 1.55; min-height: 3.2rem; }
.tile-stat {
  display: inline-block; background: #e6f5f5; color: #0f5f5f; border-radius: 999px;
  padding: 5px 12px; font-size: 0.85rem; font-weight: 700; margin: 12px 0 10px;
}
[class*="st-key-tile_"] .stButton button {
  background: linear-gradient(135deg, #007b80 0%, #3C488F 100%) !important;
  border: none !important; min-height: 48px;
}
[class*="st-key-tile_"] .stButton button p { color: #ffffff !important; }

[class*="st-key-sub_"] {
  background: #ffffff; border: 1px solid #cbd7e2; border-radius: 20px; padding: 24px 24px 22px; min-height: 245px;
  box-shadow: 0 6px 20px rgba(11, 25, 44, 0.06); position: relative; overflow: hidden;
  transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}
[class*="st-key-sub_"]::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
  background: linear-gradient(180deg, #00A3A3, #3C488F);
}
[class*="st-key-sub_"]:hover { transform: translateY(-4px); border-color: #00A3A3; box-shadow: 0 16px 32px rgba(11, 25, 44, 0.12); }
.sub-tag { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b; font-weight: 700; }
.sub-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
.sub-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.25rem; color: #0b192c; margin-bottom: 6px; }
.sub-desc { color: #475569; font-size: 0.94rem; line-height: 1.5; min-height: 2.9rem; margin-bottom: 8px; }
[class*="st-key-sub_"] .stButton button {
  min-height: 42px; border: 1.5px solid #0b7a7a !important; background: #ffffff !important;
}
[class*="st-key-sub_"] .stButton button p { color: #0b7a7a !important; }
[class*="st-key-sub_"]:hover .stButton button {
  background: linear-gradient(135deg, #007b80, #3C488F) !important; border-color: transparent !important;
}
[class*="st-key-sub_"]:hover .stButton button p { color: #ffffff !important; }

.insight { background: #e8f2f2; border-radius: 16px; padding: 20px 24px; margin: 14px 0 20px; }
.insight .ttl { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: #0b192c; margin-bottom: 8px; font-size: 1.1rem; }
.insight ul { margin: 0; padding-left: 1.1rem; }
.insight li { margin: 6px 0; color: #1e293b; line-height: 1.55; max-width: 78ch; }
.insight li:first-child { list-style: none; margin-left: -1.1rem; font-size: 1.08rem; }
.insight .how { margin-top: 10px; padding-top: 10px; border-top: 1px solid #c9dede; color: #475569; font-size: 0.9rem; }

[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #d5dee6; border-radius: 14px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #475569 !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { color: #0b192c !important; font-family: 'Plus Jakarta Sans', sans-serif !important; font-weight: 800 !important; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background: #ffffff; border-radius: 16px; padding: 0; overflow: hidden; box-sizing: border-box;
  border: 1px solid #d5dee6;
}
[data-testid="stMain"] [data-testid="stExpander"] {
  background: #ffffff; border-radius: 14px; border: 1px solid #cbd7e2;
}

/* Portfolio & Forecast cards */
.pf-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 22px; margin: 6px 0 18px; }
.pfc { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 20px; padding: 22px 18px 10px; }
.pfc-name { text-align: center; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.35rem; color: #0b192c; margin-bottom: 16px; }
.pfc-sub { text-align: center; font-size: 0.8rem; color: #64748b; margin: -12px 0 14px; min-height: 1.2em; }
.pfc-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; }
.pfc-box.hl { border-color: #99f6e4; background: #f0fdfa; }
.pfc-lbl { font-size: 0.75rem; font-weight: 700; color: #64748b; }
.pfc-val { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.7rem; margin-top: 4px; display: flex; align-items: center; gap: 8px; }
.pfc-val svg { width: 22px; height: 22px; }
.pos { color: #15803d; } .neg { color: #dc2626; } .navy { color: #0b192c; } .indigo { color: #3C488F; }

.fc-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 4px 0 16px; }
.fc-card { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 16px; padding: 14px 16px; }
.fc-card.hl { border-color: #99f6e4; background: #f0fdfa; }
.fc-lbl { font-size: 0.72rem; font-weight: 700; color: #64748b; }
.fc-val { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.45rem; margin-top: 4px; }
.fc-sub { font-size: 0.8rem; color: #64748b; margin-top: 2px; }

.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }

.return-panel, .matrix-wrap { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 14px; padding: 12px; color: #0b192c; }
.return-row { display: flex; justify-content: space-between; align-items: center; padding: 14px 8px; border-bottom: 1px solid #e2e8f0; }
.return-row:last-child { border-bottom: 0; }
.return-row strong { font-size: 1.25rem; color: #0b7a7a; }
.matrix-wrap { overflow-x: auto; }
.matrix { width: 100%; border-collapse: collapse; text-align: center; font-variant-numeric: tabular-nums; color: #0b192c; }
.matrix th, .matrix td { padding: 12px 8px; border: 1px solid #cbd7e2; }
.matrix th { background: #e6f5f5; font-weight: 700; }
.matrix td { background: #f8fafc; }
.matrix td.diag { background: #ccfbf1; font-weight: 700; }

.guide { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 16px; padding: 16px 22px; margin: 6px 0 14px; }
.guide .gt { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.02rem; color: #0b192c; margin-bottom: 8px; }
.guide-row { display: flex; gap: 12px; align-items: flex-start; padding: 7px 0; border-bottom: 1px dashed #e2e8f0; color: #1e293b; font-size: 0.94rem; }
.guide-row:last-child { border-bottom: 0; }
.guide-key { flex: 0 0 150px; font-weight: 700; color: #0b192c; }
.formula { background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 12px; padding: 12px 16px; margin-top: 10px; color: #1e293b; font-size: 0.94rem; }
.formula b.f { color: #3C488F; }

.mv-card { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 18px; padding: 16px 16px 8px; }
.mv-h { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.05rem; color: #0b192c; margin-bottom: 8px; }
.mv-h.up { color: #15803d; } .mv-h.dn { color: #b91c1c; }
.mv-row { display: flex; align-items: center; gap: 12px; padding: 9px 2px; border-top: 1px solid #e2e8f0; }
.mv-rank { width: 24px; height: 24px; border-radius: 8px; background: #e6f5f5; color: #0b7a7a; font-size: 0.78rem; font-weight: 700; display: flex; align-items: center; justify-content: center; }
.mv-name { flex: 1; display: flex; flex-direction: column; }
.mv-name b { color: #0b192c; }
.mv-name span { font-size: 0.76rem; color: #64748b; }

.co-head { display: flex; justify-content: space-between; align-items: center; background: #ffffff; border: 1px solid #cbd7e2; border-radius: 18px; padding: 18px 22px; margin: 6px 0 14px; }
.co-name { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.45rem; color: #0b192c; }
.co-sub { color: #5b6b7a; font-size: 0.88rem; }
.co-px { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.8rem; color: #0b7a7a; }
.ev-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 0 0 14px; }
.ev { background: #e6f5f5; border-radius: 12px; padding: 10px 16px; display: flex; flex-direction: column; }
.ev span { font-size: 0.74rem; color: #0f5f5f; font-weight: 700; }
.ev b { color: #0b192c; }

.nw { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 14px; padding: 12px 16px; margin-bottom: 10px; }
.nw-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
.nw-tag { font-size: 0.72rem; font-weight: 700; border-radius: 999px; padding: 2px 10px; }
.nw-tag.positive { background: #dcfce7; color: #166534; }
.nw-tag.negative { background: #fee2e2; color: #991b1b; }
.nw-tag.neutral { background: #eef2f6; color: #475569; }
.nw-who { font-size: 0.74rem; font-weight: 700; color: #0b192c; background: #e6f5f5; border-radius: 6px; padding: 2px 8px; }
.nw-meta { font-size: 0.76rem; color: #64748b; margin-left: auto; }
.nw-title a, .nw-title { font-weight: 600; color: #0b192c !important; text-decoration: none; font-size: 0.98rem; }
.nw-title a:hover { color: #00A3A3 !important; text-decoration: underline; }
.nw-sum { color: #475569; font-size: 0.86rem; margin-top: 4px; }

.al-status { display: flex; align-items: center; gap: 8px; font-size: 0.86rem; color: #334155; background: #ffffff; border: 1px solid #cbd7e2; border-radius: 999px; padding: 6px 14px; width: fit-content; margin: 6px 0 10px; }
.al-row { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; background: #ffffff; border: 1px solid #cbd7e2; border-radius: 12px; padding: 10px 14px; }
.al-dist { color: #64748b !important; font-size: 0.82rem !important; margin-left: auto; }
.al-chip { font-size: 0.74rem; font-weight: 700; border-radius: 999px; padding: 3px 10px; }
.al-chip.hit { background: #dcfce7; color: #166534 !important; }
.al-chip.wait { background: #eef2f6; color: #475569 !important; }

/* Light inputs everywhere */
[data-testid="stNumberInputContainer"], [data-baseweb="input"], [data-baseweb="base-input"] {
  background: #ffffff !important; border: 1px solid #cbd7e2 !important; border-radius: 10px !important;
}
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
  background: #ffffff !important; color: #0b192c !important; -webkit-text-fill-color: #0b192c !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  background: #ffffff !important; border: 1px solid #cbd7e2 !important; border-radius: 10px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] div, [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stMultiSelect"] [data-baseweb="select"] div {
  background-color: transparent !important; color: #0b192c !important; -webkit-text-fill-color: #0b192c !important;
}
/* ---------- Graphics: icons, illustrations, motion ---------- */
.ic { display:inline-block; vertical-align:middle; flex:0 0 auto; }
.sec-ic { color:#0b7a7a; display:inline-flex; }
.sub-ic { width:46px; height:46px; border-radius:14px; display:inline-flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#e6f5f5,#e8ebf7); color:#008080; border:1px solid #cdeaea; transition:all .18s ease; }
[class*="st-key-sub_"]:hover .sub-ic { background:linear-gradient(135deg,#00A3A3,#3C488F); color:#ffffff;
  border-color:transparent; transform:rotate(-6deg) scale(1.06); box-shadow:0 8px 18px rgba(0,163,163,.3); }
.tile-art { display:block; width:100%; height:86px; margin:-4px 0 8px; }
.insight .ttl { display:flex; align-items:center; gap:10px; }
.ins-ic { width:30px; height:30px; border-radius:9px; display:inline-flex; align-items:center; justify-content:center;
  background:#ffffff; color:#0b7a7a; flex:0 0 30px; }
.insight .how { display:flex; gap:8px; align-items:flex-start; }
.how-ic { color:#0b7a7a; margin-top:2px; flex:0 0 auto; }
[data-testid="stMain"] .stButton button [data-testid="stIconMaterial"],
[data-testid="stMain"] .stDownloadButton button [data-testid="stIconMaterial"] { color:#0b7a7a !important; font-size:1.15rem; }
[data-testid="stMain"] button[kind="primary"] [data-testid="stIconMaterial"],
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"],
[class*="st-key-tile_"] .stButton button [data-testid="stIconMaterial"],
[class*="st-key-sub_"]:hover .stButton button [data-testid="stIconMaterial"] { color:#ffffff !important; }
[class*="st-key-quick_"] .stButton button { min-height:58px; justify-content:flex-start !important; padding-left:18px !important; }
[class*="st-key-quick_"] .stButton button [data-testid="stIconMaterial"] { background:#e6f5f5; border-radius:9px; padding:5px; }
/* ---------- Use the whole screen ---------- */
/* the style sheet itself is an element on the page: take it out of the layout so it leaves no gap */
[data-testid="stMain"] div:has(> [data-testid="stMarkdown"] style) { position: absolute !important; height: 0 !important; }
.insight li { max-width: 92ch; }
@media (min-width: 1500px) {
  .insight ul:has(li:nth-child(3)) { columns: 2; column-gap: 56px; }
  .insight li { break-inside: avoid; }
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { height: 2.5rem !important; min-height: 0 !important; padding: 0.4rem 0.6rem 0 !important; margin: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:not(:has(> p)) { margin-bottom: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.3rem !important; }
section[data-testid="stSidebar"] .stButton button > div,
section[data-testid="stSidebar"] .stButton button > span:has(p) { width: 100%; justify-content: flex-start !important; text-align: left; }
section[data-testid="stSidebar"] .stButton button p { text-align: left; }
section[data-testid="stSidebar"] [data-testid="stRadio"], section[data-testid="stSidebar"] [role="radiogroup"] { width: 100%; }
section[data-testid="stSidebar"] .sb-label { margin: 12px 0 2px 6px; }

/* Home: chart beside the summary */
.note { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 16px; padding: 22px 24px; height: 100%; box-sizing: border-box; }
.note h3 { font-size: 1.1rem !important; margin: 0 0 6px !important; padding: 0 !important; color: #0b192c !important; }
.note-row { padding: 13px 0; border-top: 1px solid #e2e8f0; font-size: 0.9rem; color: #475569; line-height: 1.45; } .note-row:first-of-type { border-top: 0; }
.note-row b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.22rem; color: #0b192c; }

/* ---------- Bento grid: every page is one 12-column grid ---------- */
[class*="st-key-pg_"] { display: grid !important; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 18px !important; align-items: stretch; }
[class*="st-key-pg_"] > div { grid-column: 1 / -1; min-width: 0; width: 100% !important; }
[class*="st-key-pg_"] [data-testid="stMarkdownContainer"]:not(:has(> p)) { margin-bottom: 0 !important; }
@media (min-width: 1100px) {
[class*="st-key-pg_"] > div:has(.st-key-bt_hero), [class*="st-key-pg_"] > .st-key-bt_hero { grid-column: span 4; grid-row: span 2; }
[class*="st-key-pg_"] > div:has(.st-key-bt_live), [class*="st-key-pg_"] > .st-key-bt_live { grid-column: span 8;  }
[class*="st-key-pg_"] > div:has(.st-key-bt_banks), [class*="st-key-pg_"] > .st-key-bt_banks { grid-column: span 8;  }
[class*="st-key-pg_"] > div:has(.st-key-bt_chart), [class*="st-key-pg_"] > .st-key-bt_chart { grid-column: span 8; grid-row: span 2; }
[class*="st-key-pg_"] > div:has(.st-key-bt_mix), [class*="st-key-pg_"] > .st-key-bt_mix { grid-column: span 4;  }
[class*="st-key-pg_"] > div:has(.st-key-bt_notes), [class*="st-key-pg_"] > .st-key-bt_notes { grid-column: span 4;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_ml), [class*="st-key-pg_"] > .st-key-tile_ml { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-wl_hero), [class*="st-key-pg_"] > .st-key-wl_hero { grid-column: span 5; }
[class*="st-key-pg_"] > div:has(.st-key-wl_chart), [class*="st-key-pg_"] > .st-key-wl_chart { grid-column: span 7; }
[class*="st-key-pg_"] > div:has([class*="st-key-wl_who"]), [class*="st-key-pg_"] > [class*="st-key-wl_who"] { grid-column: span 4; }
[class*="st-key-pg_"] > div:has([class*="st-key-wl_ask"]), [class*="st-key-pg_"] > [class*="st-key-wl_ask"] { grid-column: span 6; }
[class*="st-key-pg_"] > div:has(.st-key-tile_portfolio), [class*="st-key-pg_"] > .st-key-tile_portfolio { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_ardl), [class*="st-key-pg_"] > .st-key-tile_ardl { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_algo), [class*="st-key-pg_"] > .st-key-tile_algo { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_market), [class*="st-key-pg_"] > .st-key-tile_market { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_research), [class*="st-key-pg_"] > .st-key-tile_research { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_data), [class*="st-key-pg_"] > .st-key-tile_data { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has(.st-key-tile_compare), [class*="st-key-pg_"] > .st-key-tile_compare { grid-column: span 3;  }
[class*="st-key-pg_"] > div:has([class*="st-key-sub_s3_"]), [class*="st-key-pg_"] > [class*="st-key-sub_s3_"] { grid-column: span 3; }
[class*="st-key-pg_"] > div:has([class*="st-key-sub_s4_"]), [class*="st-key-pg_"] > [class*="st-key-sub_s4_"] { grid-column: span 4; }
[class*="st-key-pg_"] > div:has([class*="st-key-sub_s5_"]), [class*="st-key-pg_"] > [class*="st-key-sub_s5_"] { grid-column: span 5; }
[class*="st-key-pg_"] > div:has([class*="st-key-sub_s6_"]), [class*="st-key-pg_"] > [class*="st-key-sub_s6_"] { grid-column: span 6; }
[class*="st-key-pg_"] > div:has([class*="st-key-sub_s7_"]), [class*="st-key-pg_"] > [class*="st-key-sub_s7_"] { grid-column: span 7; }
/* a chart followed by its explanation becomes a wide tile with a narrow one beside it */
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]):not(:has([data-testid="stHorizontalBlock"])):has(+ div .insight),
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]):not(:has([data-testid="stHorizontalBlock"])):has(+ div .guide) { grid-column: span 8; }
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]):not(:has([data-testid="stHorizontalBlock"])) + div:has(.insight),
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]):not(:has([data-testid="stHorizontalBlock"])) + div:has(.guide) { grid-column: span 4; }
[class*="st-key-pg_"] > div:has(.chk):has(+ div .insight) { grid-column: span 7; }
[class*="st-key-pg_"] > div:has(.chk) + div:has(.insight) { grid-column: span 5; }
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]) + div .insight ul, [class*="st-key-pg_"] > div:has(.chk) + div .insight ul { columns: 1 !important; }
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]) + div .guide-row { flex-direction: column; gap: 1px; }
[class*="st-key-pg_"] > div:has([data-testid="stPlotlyChart"]) + div .guide-key { flex: none; }
/* side tiles are as tall as the tile they sit beside */
[class*="st-key-pg_"] > div:has(.insight), [class*="st-key-pg_"] > div:has(.guide), [class*="st-key-pg_"] > div:has(.insight) > *, [class*="st-key-pg_"] > div:has(.guide) > *,
[class*="st-key-pg_"] > div > [data-testid="stMarkdown"]:has(.insight, .guide) > [data-testid="stMarkdownContainer"] { height: 100%; }
}
@media (min-width: 700px) and (max-width: 1099px) {
[class*="st-key-pg_"] > div:has([class*="st-key-tile_"]), [class*="st-key-pg_"] > [class*="st-key-tile_"],
[class*="st-key-pg_"] > div:has([class*="st-key-sub_"]), [class*="st-key-pg_"] > [class*="st-key-sub_"] { grid-column: span 6; }
}
.insight, .guide { height: 100%; box-sizing: border-box; margin: 0; border-radius: 22px; }
.home-head, .hero, .sec-title, .sec-note, .kpis, .gr-grid, .picks, .mood, .ladder, .yr-wrap, .breadth, .range52, .ckey, .byo { margin-top: 0 !important; margin-bottom: 0 !important; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], .tick, .mv-card, .fc-card, .co-head, .range52, .gr-card, .pick, .yr-wrap, .ladder, .ckey, .matrix-wrap { border-radius: 22px !important; }

[class*="st-key-bt_"] { height: 100%; box-sizing: border-box; }
.st-key-bt_hero { background: #0b5f63; border-radius: 26px; padding: 34px 32px 30px; justify-content: space-between; gap: 20px !important; }
.bh-top { color: #cfe8e8; font-size: 0.92rem; }
.bh h1 { color: #ffffff !important; font-size: 2.5rem !important; line-height: 1.08 !important; font-weight: 800 !important; margin: 14px 0 14px !important; padding: 0 !important; }
.bh p { color: #dcefef; font-size: 1.02rem; line-height: 1.55; margin: 0; }
.bh-fig { border-top: 1px solid rgba(255, 255, 255, 0.28); padding-top: 18px; margin-top: 26px; color: #dcefef; font-size: 0.98rem; line-height: 1.5; }
.bh-fig b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 3.4rem; line-height: 1.05; letter-spacing: -0.03em; color: #ffffff; margin-bottom: 6px; }
[data-testid="stMain"] .st-key-bt_hero .stButton button { background: #ffffff !important; border: 0 !important; min-height: 50px; }
[data-testid="stMain"] .st-key-bt_hero .stButton button p { color: #0b4a4d !important; font-weight: 700 !important; }
.st-key-bt_live .mk-command { margin: 0; border-radius: 26px; padding: 22px 24px 18px; }
.st-key-bt_live .mk-grid-bar { grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 16px 0; margin-top: 14px; }
.bk-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 18px; height: 100%; }
.bk-grid .tick { display: flex; flex-direction: column; } .bk-grid .tick svg { flex: 1 1 60px; min-height: 52px; }
.st-key-bt_banks > div, .st-key-bt_banks > div > div, .st-key-bt_banks [data-testid="stMarkdownContainer"],
.st-key-bt_notes > div, .st-key-bt_notes > div > div, .st-key-bt_notes [data-testid="stMarkdownContainer"] { height: 100%; }
.st-key-bt_chart { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 26px; overflow: hidden; justify-content: center; }
.st-key-bt_chart [data-testid="stPlotlyChart"] { border: 0; border-radius: 0 !important; }
.st-key-bt_mix { background: #0b192c; border-radius: 26px; padding: 26px 26px 22px; justify-content: space-between; }
.mix { color: #c6d5e1; font-size: 0.95rem; line-height: 1.5; } .mix h3 { color: #ffffff !important; font-size: 1.15rem !important; margin: 0 0 4px !important; padding: 0 !important; }
.mix-bar { display: flex; gap: 3px; height: 40px; margin: 18px 0 12px; } .mix-bar div { border-radius: 8px; min-width: 6px; }
.mix-key { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 6px 20px; } .mix-key div { display: flex; align-items: center; } .mix-key b { margin-left: auto; color: #ffffff; }
[data-testid="stMain"] .st-key-bt_mix .stButton button { background: transparent !important; border: 1.5px solid #5b7690 !important; }
[data-testid="stMain"] .st-key-bt_mix .stButton button p, [data-testid="stMain"] .st-key-bt_mix .stButton button [data-testid="stIconMaterial"] { color: #ffffff !important; }
[data-testid="stMain"] .st-key-bt_mix .stButton button:hover { background: #1d3854 !important; }
.note { border-radius: 26px; }
[class*="st-key-tile_"] { box-sizing: border-box; height: 100%; min-height: 0 !important; border-radius: 26px !important; padding: 24px 24px 22px !important; justify-content: space-between; }
.t-top { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; } .t-top .tile-title { margin: 0; font-size: 1.25rem; }
.tile-desc { min-height: 0; }

/* folder pages */
[class*="st-key-sub_"] { box-sizing: border-box; height: 100%; min-height: 230px; border-radius: 26px; justify-content: space-between; padding: 26px 26px 24px 30px; }
[class*="st-key-sub_"] .sub-desc { min-height: 0; margin-bottom: 6px; }
[class*="st-key-sub_s3_"] .sub-wm { display: none; }
.sub-wm { position: absolute; right: -14px; top: 34px; color: #0b7a7a; opacity: 0.09; pointer-events: none; transition: transform 0.25s ease; }
[class*="st-key-sub_"]:hover .sub-wm { transform: scale(1.08) rotate(-4deg); }
[class*="st-key-sub_"][class*="_lead_"] { background: #0b192c; border-color: #0b192c; }
[class*="_lead_"] .sub-title { color: #ffffff; font-size: 1.9rem; } [class*="_lead_"] .sub-desc { color: #c6d5e1; font-size: 1.02rem; }
[class*="_lead_"] .sub-tag { color: #a9bccb; } [class*="_lead_"] .sub-wm { color: #5eead4; opacity: 0.22; }
@media (prefers-reduced-motion: reduce) { .sub-wm { transform: none !important; } }

/* ---------- Breadcrumbs ---------- */
[data-testid="stMain"] .st-key-crumbs { flex-direction: row !important; flex-wrap: wrap; align-items: center; gap: 0 !important; margin-left: -8px; }
.st-key-crumbs > div { width: auto !important; flex: 0 0 auto !important; display: flex; align-items: center; }
.st-key-crumbs > div + div::before { content: "›"; color: #94a3b8; font-size: 1.1rem; margin: 0 6px; }
[data-testid="stMain"] .st-key-crumbs .stButton button {
  width: auto !important; min-height: 32px !important; padding: 4px 8px !important; border: none !important; border-radius: 8px !important;
  background: transparent !important; box-shadow: none !important; transform: none !important;
  align-items: center !important; line-height: 1.4 !important;
}
[data-testid="stMain"] .st-key-crumbs .stButton button p { color: #0b7a7a !important; font-size: 0.9rem !important; font-weight: 600 !important; }
[data-testid="stMain"] .st-key-crumbs .stButton button:hover { background: #dcefee !important; }
[data-testid="stMain"] .st-key-crumbs .stButton button:hover p { text-decoration: underline; text-underline-offset: 3px; }
.st-key-crumbs [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.crumb-now { padding: 4px 8px; font-size: 0.9rem; font-weight: 600; color: #475569; white-space: nowrap; }

/* ---------- Every box lifts on hover, like the folder cards ---------- */
.tick, .mv-card, .fc-card, .co-head, .range52, .nw, .al-row, .pfc, .gr-card, .pick, [class*="st-key-cw_"], .yr-wrap, .mood {
  position: relative; transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease; }
.tick:hover, .mv-card:hover, .fc-card:hover, .co-head:hover, .range52:hover, .nw:hover, .pfc:hover, .gr-card:hover, .pick:hover,
[class*="st-key-cw_"]:hover { transform: translateY(-4px); border-color: #00A3A3; box-shadow: 0 16px 32px rgba(11, 25, 44, 0.12); }
.fc-card, .mv-card, .co-head, .range52, .pick { overflow: hidden; }
.fc-card::before, .mv-card::before, .co-head::before, .range52::before, .pick::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: linear-gradient(180deg, #00A3A3, #3C488F); }
[class*="st-key-cw_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[class*="st-key-cw_"] .cw-top { padding-bottom: 6px; }
[class*="st-key-cw_"] .cw-amt { padding-top: 4px; }

/* Market movers */
.mood { display: grid; grid-template-columns: 7fr 5fr; gap: 36px; align-items: center; background: linear-gradient(120deg, #0b192c, #16395a);
  color: #dbe6ee; border-radius: 22px; padding: 28px 32px; margin-bottom: 22px; }
.mood h3 { color: #ffffff !important; font-size: 1.7rem !important; margin: 0 0 6px !important; padding: 0 !important; }
.mood p { margin: 0 0 18px; color: #b9cad8; }
.mood-bar { display: flex; gap: 3px; height: 14px; } .mood-bar div { border-radius: 7px; }
.mood-key { display: flex; justify-content: space-between; margin-top: 8px; font-size: 0.9rem; font-weight: 600; }
.mood-side { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.mood-side div { background: rgba(255, 255, 255, 0.08); border-radius: 14px; padding: 14px 16px; font-size: 0.86rem; }
.mood-side b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.55rem; color: #ffffff; }
.mood .g { color: #6ee7a0 !important; } .mood .l { color: #fca5a5 !important; }
.mv-card { padding: 20px 20px 12px 24px; }
.mv-sub { font-size: 0.84rem; color: #64748b; margin: -4px 0 10px; }
.mv-line { padding: 10px 0 11px; border-top: 1px solid #e2e8f0; }
.mv-l1 { display: flex; align-items: baseline; gap: 8px; } .mv-l1 b { color: #0b192c; } .mv-l1 small { color: #64748b; font-size: 0.78rem; }
.mv-l1 span:last-child { margin-left: auto; font-weight: 700; font-variant-numeric: tabular-nums; }
.mv-track { height: 6px; border-radius: 3px; background: #edf2f5; margin-top: 7px; overflow: hidden; } .mv-track i { display: block; height: 100%; border-radius: 3px; }
.ladder { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 20px; padding: 20px 24px; margin-bottom: 20px; columns: 2; column-gap: 48px; }
.ld { display: grid; grid-template-columns: 104px 1fr 62px; gap: 10px; align-items: center; padding: 6px 0; font-size: 0.88rem; break-inside: avoid; }
.ld b { color: #0b192c; } .ld em { font-style: normal; text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.ld-ax { position: relative; height: 14px; border-radius: 3px; background: linear-gradient(90deg, transparent calc(50% - 0.5px), #94a3b8 calc(50% - 0.5px), #94a3b8 calc(50% + 0.5px), transparent calc(50% + 0.5px)); }
.ld-ax i { position: absolute; top: 1px; bottom: 1px; border-radius: 3px; }

/* Returns by year */
.yr-wrap { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 20px; padding: 22px 24px; margin-bottom: 18px; overflow-x: auto; }
.yr { width: 100%; min-width: 640px; border-collapse: separate; border-spacing: 5px; font-variant-numeric: tabular-nums; }
.yr th, .yr td { border: 0 !important; }
.yr th { color: #475569; font-weight: 600; font-size: 0.88rem; padding: 4px 6px; text-align: center; } .yr th small { display: block; font-weight: 400; font-size: 0.74rem; }
.yr tbody th { text-align: left; color: #0b192c; font-weight: 700; white-space: nowrap; }
.yr td { text-align: center; border-radius: 10px; padding: 15px 6px !important; font-weight: 700; font-size: 1rem; transition: transform 0.15s ease; }
.yr td.cell:hover { transform: scale(1.06); } .yr td.sum { background: #0b192c; color: #ffffff; }
.yr td.best { box-shadow: inset 0 0 0 2px #0b192c; }

/* Growth, screener and chart keys */
.gr-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 18px; margin: 6px 0 20px; }
.gr-card { background: #ffffff; border: 1px solid #cbd7e2; border-top: 5px solid var(--c); border-radius: 20px; padding: 20px 22px 18px; }
.gr-name { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-weight: 700; color: #0b192c; }
.gr-win { font-size: 0.74rem; background: #0b192c; color: #ffffff; border-radius: 999px; padding: 3px 10px; white-space: nowrap; }
.gr-val { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.85rem; color: #0b192c; margin: 8px 0 0; font-variant-numeric: tabular-nums; }
.gr-prof { font-weight: 600; font-size: 0.92rem; margin-bottom: 12px; }
.gr-row { display: flex; justify-content: space-between; font-size: 0.88rem; color: #475569; border-top: 1px solid #e2e8f0; padding: 8px 0 0; margin-top: 8px; } .gr-row b { color: #0b192c; }
.picks { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 18px; margin: 4px 0 18px; }
.pick { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 20px; padding: 20px 22px 18px 26px; }
.pick h4 { margin: 0 !important; padding: 0 !important; font-size: 1.15rem !important; color: #0b192c !important; } .pick small { color: #64748b; }
.pick p { margin: 10px 0 0; color: #334155; font-size: 0.94rem; line-height: 1.5; }
.pick-n { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.6rem; color: #0b7a7a; margin-top: 10px; }
.ckey { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px 26px; background: #ffffff; border: 1px solid #cbd7e2; border-radius: 16px; padding: 16px 20px; margin-bottom: 14px; }
.ckey div { display: flex; gap: 12px; align-items: flex-start; font-size: 0.9rem; color: #475569; line-height: 1.45; } .ckey b { color: #0b192c; display: block; }
.ckey svg { flex: 0 0 26px; margin-top: 2px; }
.chk { display: flex; gap: 12px; padding: 10px 0; border-top: 1px solid #e2e8f0; color: #334155; font-size: 0.94rem; } .chk:first-of-type { border-top: 0; }
.chk i { font-style: normal; font-weight: 800; flex: 0 0 22px; } .chk b { color: #0b192c; }
@media (max-width: 900px) { .mood { grid-template-columns: 1fr; gap: 20px; } .ladder { columns: 1; } }

/* ---------- Buttons lift, glow and nudge their arrow on hover ---------- */
[data-testid="stMain"] .stButton button:not(.st-key-crumbs button), [data-testid="stMain"] .stDownloadButton button { transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease, border-color 0.18s ease !important; }
[data-testid="stMain"] .stButton button:not(.st-key-crumbs button):hover, [data-testid="stMain"] .stDownloadButton button:hover { transform: translateY(-3px) !important; box-shadow: 0 10px 22px rgba(0, 128, 128, 0.24) !important; }
[data-testid="stMain"] .stButton button:not(.st-key-crumbs button):active, [data-testid="stMain"] .stDownloadButton button:active { transform: translateY(0) scale(0.98) !important; box-shadow: none !important; }
[data-testid="stMain"] button[kind="primary"]:hover, [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, #007b80, #3C488F) !important; }
[data-testid="stMain"] [class*="st-key-tile_"] .stButton button:hover {
  background: linear-gradient(135deg, #006d72, #2f3a78) !important; border-color: transparent !important; }
[data-testid="stMain"] .stButton button [data-testid="stIconMaterial"] { transition: transform 0.18s ease; }
[data-testid="stMain"] .stButton button:hover [data-testid="stIconMaterial"], [data-testid="stMain"] .stDownloadButton button:hover [data-testid="stIconMaterial"] {
  transform: translateX(3px) rotate(-14deg) scale(1.18); }
/* Home tiles: the section icon tilts and fills, as on the folder cards */
[class*="st-key-tile_"]:hover .sub-ic { background: linear-gradient(135deg, #00A3A3, #3C488F); color: #ffffff; border-color: transparent;
  transform: rotate(-6deg) scale(1.06); box-shadow: 0 8px 18px rgba(0, 163, 163, .3); }
section[data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"] { transition: transform 0.18s ease; }
section[data-testid="stSidebar"] .stButton button:hover [data-testid="stIconMaterial"] { transform: rotate(-10deg) scale(1.12); }
[data-testid="stMain"] [class*="st-key-prev"] .stButton button:hover [data-testid="stIconMaterial"] { transform: translateX(-3px) rotate(14deg) scale(1.18); }
section[data-testid="stSidebar"] .stButton button:hover { transform: translateX(4px); }
@media (prefers-reduced-motion: reduce) { .stApp button:hover, .stApp button:hover *, .stApp .sub-ic { transform: none !important; } }

/* ---------- Animated name: the two i's are candlesticks ---------- */
.fx { --up: #4ade80; --down: #ff2b24; display: inline-flex; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800;
  letter-spacing: 0.01em; line-height: 1.2; white-space: nowrap; }
.fx i { transform: none; position: relative; width: 0.24em; height: 1.2em; margin: 0 0.09em 0 0.07em; --c: var(--up); --d: 0.3s;
  animation: fxRise 2.8s ease-in-out 1.7s infinite; }
.fx i.dn { --c: var(--down); --d: 0.75s; animation-name: fxFall; }
.fx i::before, .fx i::after { content: ""; position: absolute; background: var(--c); transform-origin: bottom;
  animation: fxGrow 0.6s cubic-bezier(.2,.7,.2,1) backwards; }
.fx i::before { left: 50%; width: 0.06em; margin-left: -0.03em; top: 0.08em; bottom: 0.12em; animation-delay: var(--d); }
.fx i::after { left: 0; right: 0; top: 0.25em; bottom: 0.28em; border-radius: 0.06em; animation-delay: calc(var(--d) + 0.25s); }
/* after growing in, green climbs while red drops, then both return level and it repeats */
@keyframes fxRise { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-0.24em); } }
@keyframes fxFall { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(0.24em); } }
@keyframes fxGrow { from { transform: scaleY(0); } to { transform: none; } }
@media (prefers-reduced-motion: reduce) { .fx i, .fx i::before, .fx i::after { animation: none !important; } }
.st-key-bt_hero .fx { font-size: 1.32em; }
.st-key-bt_hero .fx i::before { background: #ffffff; }
.st-key-bt_hero .fx i::after { box-shadow: 0 0 0 0.035em #ffffff; }

/* ---------- Dropdown tags and help icons ---------- */
.stApp span[data-baseweb="tag"] { background: #d7ecec !important; border-radius: 8px !important; }
.stApp span[data-baseweb="tag"] * { color: #0b192c !important; -webkit-text-fill-color: #0b192c !important; fill: #0b192c !important; }
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg { stroke: #9cc7cb !important; }

/* ---------- Home ticker and page-change motion ---------- */
.lp-px { position: relative; overflow: hidden; line-height: 1.45; }
.lp-px span { display: block; }
.lp-old { position: absolute; left: 0; top: 0; opacity: 0; }
.lp-up { --d: 1; --f: rgba(74, 222, 128, 0.34); } .lp-down { --d: -1; --f: rgba(248, 113, 113, 0.36); }
.lp-track { height: 2px; background: rgba(255, 255, 255, 0.12); margin-top: 12px; border-radius: 2px; overflow: hidden; }
.lp-track i { display: block; height: 100%; background: #2dd4bf; transform-origin: left; }
@keyframes lpIn0 { from { transform: translateY(calc(var(--d) * 100%)); opacity: 0; } to { transform: none; opacity: 1; } }
@keyframes lpOut0 { from { transform: none; opacity: 1; } to { transform: translateY(calc(var(--d) * -100%)); opacity: 0; } }
@keyframes lpFlash0 { from { background: var(--f); } to { background: transparent; } }
@keyframes lpWait0 { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.lp-move0 { animation: lpFlash0 1.8s ease-out; }
.lp-move0 .lp-new { animation: lpIn0 0.5s cubic-bezier(.2,.7,.2,1); }
.lp-move0 .lp-old { animation: lpOut0 0.5s cubic-bezier(.2,.7,.2,1) forwards; }
.lp-wait0 { animation: lpWait0 linear forwards; }
[class*="st-key-pg_fwd0"] > div { animation: pgFwd0 0.42s cubic-bezier(.2,.7,.2,1) backwards; }
[class*="st-key-pg_back0"] > div { animation: pgBack0 0.42s cubic-bezier(.2,.7,.2,1) backwards; }
@keyframes pgFwd0 { from { opacity: 0; transform: translateX(56px); } to { opacity: 1; transform: none; } }
@keyframes pgBack0 { from { opacity: 0; transform: translateX(-56px); } to { opacity: 1; transform: none; } }
@keyframes lpIn1 { from { transform: translateY(calc(var(--d) * 100%)); opacity: 0; } to { transform: none; opacity: 1; } }
@keyframes lpOut1 { from { transform: none; opacity: 1; } to { transform: translateY(calc(var(--d) * -100%)); opacity: 0; } }
@keyframes lpFlash1 { from { background: var(--f); } to { background: transparent; } }
@keyframes lpWait1 { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.lp-move1 { animation: lpFlash1 1.8s ease-out; }
.lp-move1 .lp-new { animation: lpIn1 0.5s cubic-bezier(.2,.7,.2,1); }
.lp-move1 .lp-old { animation: lpOut1 0.5s cubic-bezier(.2,.7,.2,1) forwards; }
.lp-wait1 { animation: lpWait1 linear forwards; }
[class*="st-key-pg_fwd1"] > div { animation: pgFwd1 0.42s cubic-bezier(.2,.7,.2,1) backwards; }
[class*="st-key-pg_back1"] > div { animation: pgBack1 0.42s cubic-bezier(.2,.7,.2,1) backwards; }
@keyframes pgFwd1 { from { opacity: 0; transform: translateX(56px); } to { opacity: 1; transform: none; } }
@keyframes pgBack1 { from { opacity: 0; transform: translateX(-56px); } to { opacity: 1; transform: none; } }

[data-testid="stMain"] { overflow-x: hidden; }

/* ---------- Build your own portfolio ---------- */
[class*="st-key-cw_"] { background: #ffffff; border: 1px solid #d5dee6; border-radius: 16px; padding: 16px 18px 14px; gap: 10px !important; }
[class*="st-key-cw_"]:focus-within { border-color: #0b7a7a; }
.cw-top { display: flex; justify-content: space-between; align-items: center; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #0b192c; }
.cw-top i { width: 26px; height: 8px; border-radius: 4px; background: var(--c); }
.cw-amt { font-size: 0.86rem; color: #475569; } .cw-amt b { color: #0b192c; font-variant-numeric: tabular-nums; }
[class*="st-key-cw_"] input { font-family: 'Plus Jakarta Sans', sans-serif !important; font-weight: 800 !important; font-size: 1.35rem !important; }
.byo { display: grid; grid-template-columns: minmax(260px, 5fr) 8fr; background: #0b192c; border-radius: 22px; overflow: hidden; margin: 6px 0 20px; color: #dbe6ee; }
.byo-mix { padding: 30px 28px; background: #10263d; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 20px; }
.byo-mix svg { width: 210px; height: 210px; }
.byo-mix circle { transition: stroke-dasharray 0.5s ease, stroke-dashoffset 0.5s ease; }
.byo-key { width: 100%; display: grid; grid-template-columns: 1fr 1fr; gap: 8px 22px; font-size: 0.9rem; }
.byo-key div { display: flex; align-items: center; } .byo-key b { margin-left: auto; color: #ffffff; font-variant-numeric: tabular-nums; }
.byo-score { padding: 30px 34px 26px; }
.byo-h { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.35rem; line-height: 1.35; color: #ffffff; max-width: 34ch; margin-bottom: 20px; }
.byo-row { padding: 15px 0; border-top: 1px solid rgba(255, 255, 255, 0.13); }
.byo-lbl { display: flex; justify-content: space-between; gap: 14px; font-size: 0.92rem; margin-bottom: 9px; } .byo-lbl b { color: #ffffff; }
.byo-lbl span { color: #a9bccb; }
.byo-bar { display: grid; grid-template-columns: 96px 1fr 74px; align-items: center; gap: 12px; font-size: 0.86rem; margin: 5px 0; }
.byo-bar u { text-decoration: none; display: block; height: 10px; border-radius: 0 5px 5px 0; transition: width 0.5s ease; }
.byo-bar em { font-style: normal; text-align: right; font-weight: 700; font-family: 'Plus Jakarta Sans', sans-serif; font-variant-numeric: tabular-nums; }
.byo-you { color: #ffffff; } .byo-you u { background: #5eead4; } .byo-you em { font-size: 1.15rem; }
.byo-max { color: #a9bccb; } .byo-max u { background: #64809a; }
@media (max-width: 900px) { .byo { grid-template-columns: 1fr; } .byo-score { padding: 24px 20px; } }

/* Keyboard focus, small screens, reduced motion */
.stApp button:focus-visible, .stApp a:focus-visible { outline: 3px solid #4A5BC4 !important; outline-offset: 2px; }
.dir { display: inline-block; font-size: 0.8em; }
.al-row { --c: #cbd7e2; border-left: 4px solid var(--c) !important; }
.al-row.hit { --c: #15803d; }
.breadth { background: #ffffff; border: 1px solid #d5dee6; border-radius: 14px; padding: 14px 18px; margin-bottom: 18px; }
.breadth-bar { display: flex; gap: 2px; height: 12px; border-radius: 6px; overflow: hidden; }
.breadth-txt { display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 8px; color: #475569; }
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 18px; }
.range52 { background: #ffffff; border: 1px solid #d5dee6; border-radius: 14px; padding: 14px 18px; margin-bottom: 16px; }
.range52 .mk-range { font-size: 0.88rem; }
.range52 .mk-rbar { height: 8px; } .range52 .mk-rbar i { top: -4px; height: 16px; width: 4px; }
@media (max-width: 760px) {
  .pf-grid, .fc-grid { grid-template-columns: 1fr; }
  .kpis { grid-template-columns: 1fr 1fr; }
  .hero h1, .home-head h1 { font-size: 1.7rem !important; }
  .guide-row { flex-direction: column; gap: 2px; }
}
@media (prefers-reduced-motion: reduce) { .stApp * { animation: none !important; transition: none !important; } }

/* ---------- Starfield: three layers drifting at different speeds, over soft teal and indigo haze ---------- */
.stApp {
  isolation: isolate; color: #0b192c !important;
  background:
    radial-gradient(46vw 52vh at 12% 24%, rgba(14, 148, 148, 0.42), transparent 72%),
    radial-gradient(40vw 46vh at 62% 8%, rgba(74, 91, 196, 0.34), transparent 72%),
    radial-gradient(44vw 50vh at 88% 62%, rgba(14, 148, 148, 0.26), transparent 72%),
    radial-gradient(42vw 48vh at 36% 92%, rgba(74, 91, 196, 0.30), transparent 72%),
    #050d18 !important;
}
.stApp::before, .stApp::after, [data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; z-index: -1; top: 0; left: 0; width: calc(100vw + 900px); height: calc(100vh + 700px);
  background-size: 900px 700px; pointer-events: none; will-change: transform;
}
.stApp::before { background-image: __FAR__; opacity: 0.75; animation: skyDrift 300s linear infinite; }
[data-testid="stAppViewContainer"]::before { background-image: __MID__; animation: skyDrift 190s linear infinite, skyTwinkle 7s ease-in-out infinite; }
.stApp::after { background-image: __NEAR__; animation: skyDrift 120s linear infinite, skyTwinkle 5s ease-in-out -2s infinite; }
@keyframes skyDrift { to { transform: translate3d(-900px, -700px, 0); } }
@keyframes skyTwinkle { 0%, 100% { opacity: 1; } 50% { opacity: 0.55; } }
@media (prefers-reduced-motion: reduce) {
  .stApp::before, .stApp::after, [data-testid="stAppViewContainer"]::before { animation: none !important; }
}
/* glass: the dark tiles and side panel let the stars through */
section[data-testid="stSidebar"] { background: rgba(6, 22, 32, 0.80) !important; }
.st-key-bt_hero { background: rgba(11, 95, 99, 0.62); border: 1px solid rgba(94, 234, 212, 0.30); }
.mk-command, .st-key-bt_mix, [class*="st-key-sub_"][class*="_lead_"], .mood {
  background: rgba(9, 24, 42, 0.74); border: 1px solid rgba(148, 178, 208, 0.28) !important; }
[data-testid="stMain"] .st-key-bt_mix .stButton button { background: rgba(255, 255, 255, 0.06) !important; }
.byo { border: 1px solid rgba(148, 178, 208, 0.28); }
/* anything written straight on the sky is light */
.hero h1, .sec-title, .sec-title2, .input-heading { color: #ffffff !important; }
.hero p, .sec-note, .hero-meta, .crumb-now { color: #c3d3e0 !important; }
.hero-meta b, .sec-note b { color: #ffffff; }
.hero { border-bottom-color: rgba(255, 255, 255, 0.18); }
.sec-ic { color: #5eead4; }
[data-testid="stMain"] .st-key-crumbs .stButton button p, [data-testid="stMain"] .st-key-crumbs .stButton button [data-testid="stIconMaterial"] { color: #5eead4 !important; }
[data-testid="stMain"] .st-key-crumbs .stButton button:hover { background: rgba(94, 234, 212, 0.14) !important; }
[data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] [data-testid="stWidgetLabel"] label,
[data-testid="stMain"] [data-testid="stRadio"] label p, [data-testid="stMain"] [data-testid="stCheckbox"] label p,
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stSlider"] *, [data-testid="stMain"] [data-testid="stMarkdownContainer"] > p { color: #dbe7f0 !important; }
[data-testid="stMain"] [data-testid="stTooltipIcon"] svg { stroke: #9cc7cb !important; }
/* ...and anything inside a white box stays dark */
[data-testid="stMain"] [data-testid="stExpander"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] [data-testid="stExpander"] label p,
[data-testid="stMain"] [data-testid="stExpander"] [data-testid="stSlider"] *, [data-testid="stMain"] [data-testid="stExpander"] summary,
[data-testid="stMain"] [data-testid="stExpander"] summary *, [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] > p,
[data-testid="stMain"] [data-testid="stMetric"] *, [data-testid="stMain"] .stButton button p, [data-testid="stMain"] .stDownloadButton button p { color: #0b192c !important; }
[data-testid="stMain"] [data-testid="stMetricLabel"] p { color: #475569 !important; }
[data-testid="stMain"] button[kind="primary"] p, [data-testid="stMain"] button[data-testid="stBaseButton-primary"] p,
[data-testid="stMain"] [class*="st-key-tile_"] .stButton button p, [data-testid="stMain"] [class*="st-key-sub_"]:hover .stButton button p,
[data-testid="stMain"] .st-key-bt_mix .stButton button p { color: #ffffff !important; }
[data-testid="stSpinner"], [data-testid="stSpinner"] * { color: #dbe7f0 !important; }
[data-testid="stMain"] [data-testid="stMetric"] [data-testid="stMarkdownContainer"] > p { color: #0b192c !important; }
[data-testid="stMain"] [data-testid="stMetric"] [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] > p { color: #475569 !important; }
[data-testid="stMain"] [data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"] > p { color: #334155 !important; }
/* explanation cards */
.xp { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 24px 28px; box-sizing: border-box; color: #1e293b; }
.xp-t { display: flex; align-items: center; gap: 10px; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.12rem; color: #0b192c; margin-bottom: 14px; }
.xp-t span { display: inline-flex; color: #0b7a7a; }
.xp-g { display: grid; grid-template-columns: 1fr 1fr; gap: 16px 40px; align-items: start; }
.xp-g.one { grid-template-columns: 1fr; }
.xp-p { max-width: 78ch; font-size: 0.98rem; line-height: 1.6; margin: 0 0 10px; color: #1e293b; }
.xp-h { font-weight: 700; color: #0b192c; font-size: 0.98rem; margin: 0 0 8px; }
.xp-k { display: grid; grid-template-columns: 34px 1fr; gap: 10px; align-items: start; padding: 8px 0; border-top: 1px solid #e6edf2; font-size: 0.94rem; line-height: 1.5; }
.xp-k i { display: block; width: 30px; height: 14px; margin-top: 4px; border-radius: 3px; box-sizing: border-box; }
.xp-k b, .xp-p b, .xp-n b { color: #0b192c; }
.xp-c { background: #f1f6f7; border-radius: 16px; padding: 16px 20px 8px; }
.xp-r { padding: 9px 0; border-top: 1px solid #d5e1e6; font-size: 0.93rem; line-height: 1.5; }
.xp-c .xp-h + .xp-r { border-top: 0; padding-top: 0; }
.xp-r .l { color: #475569; } .xp-r .w { color: #1e293b; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.xp-r .w b { color: #075e5e; white-space: nowrap; }
.xp-n { margin-top: 16px; padding-top: 12px; border-top: 1px solid #e6edf2; font-size: 0.94rem; line-height: 1.55; color: #334155; max-width: 120ch; }
@media (max-width: 1000px) { .xp-g { grid-template-columns: minmax(0, 1fr); } .xp-r .w b { white-space: normal; } .xp { padding: 20px 18px; } }
[data-testid="stDateInput"] input { color: #0b192c !important; -webkit-text-fill-color: #0b192c !important; }
[data-testid="stAlert"] { background: #ffffff; border-radius: 14px; }
[data-testid="stMain"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] > p { color: #0b192c !important; }
/* Streamlit's own toolbar icons (Share, star, GitHub) */
[data-testid="stToolbarActions"] { filter: brightness(0) invert(1); }
[data-testid="stHeader"] button, [data-testid="stHeader"] button * { color: #ffffff !important; }

/* ---------- Distributed lag pages ---------- */
.lag-pic { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 22px 26px; }
.lag-pic svg { width: 100%; height: auto; max-height: 270px; display: block; }
.lag-m { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 18px; }
.lag-m > div { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 22px 24px; color: #334155; line-height: 1.55; }
.lag-m h4 { margin: 0 0 6px !important; padding: 0 !important; font-size: 1.12rem !important; color: #0b192c !important; }
.lag-eq { background: #eef4f7; border-radius: 12px; padding: 11px 14px; margin: 12px 0; color: #0b192c; font-weight: 600; font-size: 0.94rem; }
.lag-m table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.lag-m td, .lag-m th { border: 0 !important; border-top: 1px solid #e2e8f0 !important; padding: 7px 4px !important; text-align: right; color: #0b192c; font-size: 0.92rem; }
.lag-m td:first-child, .lag-m th:first-child { text-align: left; color: #475569; }
.lag-v { border-radius: 22px; padding: 24px 28px; background: rgba(9, 24, 42, 0.80); border: 1px solid rgba(148, 178, 208, 0.28); color: #dbe7f0; line-height: 1.55; }
.lag-v b.big { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.6rem; line-height: 1.25; color: #ffffff; margin-bottom: 6px; }
.matrix tbody th, .matrix tbody td { white-space: nowrap; }
.lag-yes { background: #dcfce7; color: #166534; } .lag-no { background: #e8edf2; color: #334155; }
.lag-tag { display: inline-block; border-radius: 999px; padding: 3px 11px; font-size: 0.82rem; font-weight: 700; white-space: nowrap; }
/* ---------- Welcome page ---------- */
[class*="st-key-wl_"] { box-sizing: border-box; height: 100%; justify-content: space-between; }
.st-key-wl_hero { background: rgba(11, 95, 99, 0.62); border: 1px solid rgba(94, 234, 212, 0.30); border-radius: 26px; padding: 38px 36px 32px; gap: 22px !important; }
.wl h1 { color: #ffffff !important; font-size: 3.1rem !important; margin: 0 0 20px !important; padding: 0 !important; line-height: 1.1 !important; }
.wl h2 { color: #ffffff !important; font-size: 1.75rem !important; line-height: 1.25 !important; margin: 0 0 14px !important; padding: 0 !important; }
.wl p { color: #dcefef; font-size: 1.04rem; line-height: 1.6; margin: 0 0 10px; }
[data-testid="stMain"] .st-key-wl_hero .stButton button { min-height: 50px; background: transparent !important; border: 1.5px solid rgba(255, 255, 255, 0.55) !important; }
[data-testid="stMain"] .st-key-wl_hero .stButton button p, [data-testid="stMain"] .st-key-wl_hero .stButton button [data-testid="stIconMaterial"] { color: #ffffff !important; }
[data-testid="stMain"] .st-key-wl_hero .st-key-wlb_advice button { background: #ffffff !important; }
[data-testid="stMain"] .st-key-wl_hero .st-key-wlb_advice button p, [data-testid="stMain"] .st-key-wl_hero .st-key-wlb_advice button [data-testid="stIconMaterial"] { color: #0b4a4d !important; }
.st-key-wl_chart { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 26px; overflow: hidden; justify-content: center; }
.st-key-wl_chart [data-testid="stPlotlyChart"] { border: 0; border-radius: 0 !important; }
.story { background: rgba(9, 24, 42, 0.74); border: 1px solid rgba(148, 178, 208, 0.28); border-radius: 26px; padding: 34px 36px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 34px; }
.story h3 { color: #ffffff !important; font-size: 1.2rem !important; margin: 0 0 8px !important; padding: 0 !important; line-height: 1.35 !important; }
.story b.n { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2.2rem; line-height: 1.15; color: #5eead4; margin-bottom: 8px; }
.story b.n.r { color: #fca5a5; }
.story p { color: #c6d5e1; font-size: 0.98rem; line-height: 1.6; margin: 0; }
[class*="st-key-wl_who"], [class*="st-key-wl_ask"] { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 24px 26px 22px; }
.who h3 { color: #0b192c !important; font-size: 1.22rem !important; margin: 12px 0 6px !important; padding: 0 !important; }
.who p { color: #475569; font-size: 0.97rem; line-height: 1.55; margin: 0; }
[class*="st-key-wl_ask"] { padding: 18px 22px; }
.ask b { display: block; color: #0b192c; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.06rem; margin-bottom: 3px; }
.ask span { color: #475569; font-size: 0.94rem; line-height: 1.5; }

/* ---------- Suggestions ---------- */
.vd { border-radius: 26px; padding: 32px 34px; display: grid; grid-template-columns: 7fr 5fr; gap: 40px; align-items: center; background: rgba(9, 24, 42, 0.80); border: 1px solid rgba(148, 178, 208, 0.28); }
.vd small { color: #b9cad8; font-size: 0.95rem; }
.vd h2 { color: #ffffff !important; font-size: 2.5rem !important; line-height: 1.12 !important; margin: 6px 0 10px !important; padding: 0 !important; }
.vd p { color: #d5e2ec; font-size: 1.05rem; line-height: 1.55; margin: 0 0 22px; }
.vd-bar { position: relative; display: grid; grid-template-columns: 3fr 2fr 3fr; gap: 4px; height: 14px; }
.vd-bar div { border-radius: 7px; opacity: 0.32; } .vd-bar div.on { opacity: 1; }
.vd-bar i { position: absolute; top: -7px; width: 6px; height: 28px; margin-left: -3px; border-radius: 3px; background: #ffffff; box-shadow: 0 0 0 3px #0b192c; }
.vd-key { display: grid; grid-template-columns: 3fr 2fr 3fr; margin-top: 12px; font-size: 0.86rem; color: #b9cad8; text-align: center; }
.vd-m { display: grid; gap: 12px; }
.vd-m div { background: rgba(255, 255, 255, 0.08); border-radius: 14px; padding: 14px 18px; color: #c6d5e1; font-size: 0.9rem; line-height: 1.45; }
.vd-m b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.5rem; color: #ffffff; }
.sg { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 10px 26px; }
.sg-r { display: grid; grid-template-columns: 170px 210px 1fr; gap: 24px; align-items: center; padding: 16px 0; border-top: 1px solid #e6edf2; }
.sg-r:first-child { border-top: 0; }
.sg-r b { color: #0b192c; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.02rem; } .sg-r small { display: block; color: #64748b; font-size: 0.82rem; font-family: 'Inter', sans-serif; font-weight: 400; }
.sg-r p { margin: 0; color: #334155; font-size: 0.95rem; line-height: 1.5; }
.sg-ax { position: relative; height: 12px; border-radius: 6px; background: #eef2f6; }
.sg-ax::after { content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; margin-left: -1px; background: #94a3b8; }
.sg-ax i { position: absolute; top: 0; bottom: 0; border-radius: 6px; }
.sg-r.off .sg-ax i { opacity: 0.35; }
.todo { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 24px 28px; height: 100%; box-sizing: border-box; }
.todo h3 { color: #0b192c !important; font-size: 1.2rem !important; margin: 0 0 12px !important; padding: 0 !important; }
.todo ol, .todo ul { margin: 0; padding-left: 1.25rem; } .todo li { color: #1e293b; line-height: 1.6; margin: 0 0 9px; }
.tier { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.02rem; color: #0b7a7a; padding: 16px 0 4px; border-top: 1px solid #cbd7e2; }
.tier:first-child { border-top: 0; } .tier + .sg-r { border-top: 0; }
.cl-ax { height: 12px; border-radius: 6px; background: #eef2f6; overflow: hidden; } .cl-ax i { display: block; height: 100%; border-radius: 6px; }
.cl-w { background: #ffffff; border: 1px solid #cbd7e2; border-radius: 22px; padding: 14px 20px; overflow-x: auto; }
.cl-t { width: 100%; border-collapse: collapse; font-size: 0.95rem; color: #0b192c; font-variant-numeric: tabular-nums; }
.cl-t th { text-align: right; padding: 10px 14px; border: 0; border-bottom: 1px solid #cbd7e2; white-space: nowrap; }
.cl-t td { text-align: right; padding: 10px 14px; border: 0; border-bottom: 1px solid #e6edf2; white-space: nowrap; }
.cl-t th:first-child, .cl-t td:first-child { text-align: left; } .cl-t tr:last-child td { border-bottom: 0; }
.cl-t td.b { background: #dcfce7; font-weight: 700; } .cl-t td.w { background: #fee2e2; }
.cl-t td.t { color: #0b7a7a; font-weight: 700; padding-top: 16px; }
.fine { color: #b9cad8; font-size: 0.88rem; line-height: 1.55; max-width: 110ch; }
.vl { display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 18px; }
.vl-c { background: #ffffff; border: 1px solid #cbd7e2; border-top: 4px solid var(--c); border-radius: 22px; padding: 20px 22px; }
.vl-c h4 { margin: 0 !important; padding: 0 !important; font-size: 1.12rem !important; color: #0b192c !important; }
.vl-c small { color: #64748b; font-size: 0.86rem; }
.vl-n { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 14px 0; }
.vl-n div { color: #64748b; font-size: 0.84rem; } .vl-n b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.7rem; color: #0b192c; }
.vl-t { height: 8px; border-radius: 4px; background: linear-gradient(90deg, #86c9a0, #e2e8f0 50%, #eaa29b); position: relative; margin: 6px 0; }
.vl-t i { position: absolute; top: -4px; width: 4px; height: 16px; margin-left: -2px; border-radius: 2px; background: #0b192c; }
.vl-e { display: flex; justify-content: space-between; font-size: 0.78rem; color: #64748b; }
.vl-c p { margin: 12px 0 0; color: #334155; font-size: 0.93rem; line-height: 1.5; }
@media (max-width: 1000px) { .story, .vd { grid-template-columns: 1fr; gap: 24px; } .sg-r { grid-template-columns: 1fr; gap: 8px; } }
</style>
""".replace("__FAR__", star_tile(7, 170, (0.4, 0.8), 0))
   .replace("__MID__", star_tile(21, 60, (0.7, 1.2), 7))
   .replace("__NEAR__", star_tile(42, 22, (1.1, 1.7), 13)), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def label(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "").strip()


def inr(x: float) -> str:
    """Indian digit grouping: 123456.7 -> ₹1,23,457"""
    neg, s = x < 0, str(abs(int(round(x))))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        s = head + "," + tail
    return ("-" if neg else "") + "₹" + s


def style(df: pd.DataFrame, pct_cols=(), num_cols=(), money_cols=()):
    fmt = {c: "{:.2%}" for c in pct_cols if c in df.columns}
    fmt.update({c: "{:.3f}" for c in num_cols if c in df.columns})
    fmt.update({c: "₹{:,.2f}" for c in money_cols if c in df.columns})
    return df.style.format(fmt, na_rep="–")


def insight(title: str, bullets: list[str], how: str | None = None):
    html = f'<div class="insight"><div class="ttl"><span class="ins-ic">{ico("bulb", 18)}</span>{title}</div><ul>'
    html += "".join(f"<li>{b}</li>" for b in bullets if b) + "</ul>"
    if how:
        html += f'<div class="how"><span class="how-ic">{ico("info", 15)}</span><span><b>How to read it:</b> {how}</span></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def key_line(color: str, dash: str = "solid") -> str:
    return f"height:0;margin-top:11px;border-radius:0;border-top:3px {dash} {color}"


def key_box(color: str) -> str:
    return f"background:{color}"


def explain(title: str, paras: list, calc: list = (), keys: list = (), note: str = "", keys_title: str = "How to read it"):
    """Full-width card: what the picture shows on the left, the arithmetic behind it on the right.

    calc is a list of (what, working); empty rows are skipped. keys is a list of (swatch css, name, meaning)."""
    left = "".join(f'<p class="xp-p">{p}</p>' for p in paras if p)
    key_html = "".join(f'<div class="xp-k"><i style="{sw}"></i><span><b>{n}:</b> {m}</span></div>' for sw, n, m in keys)
    if key_html:
        key_html = f'<div><div class="xp-h">{keys_title}</div>{key_html}</div>'
    rows = "".join(f'<div class="xp-r"><div class="l">{c[0]}</div><div class="w">{c[1]}</div></div>' for c in calc if c)
    calc_html = f'<div class="xp-c"><div class="xp-h">The calculation, with these numbers</div>{rows}</div>' if rows else ""
    if key_html and calc_html:
        body = f"<div>{left}{key_html}</div>{calc_html}"
    else:
        body = f"<div>{left}</div>{key_html}{calc_html}"
    one = "" if key_html or calc_html else " one"
    foot = f'<div class="xp-n">{note}</div>' if note else ""
    st.markdown(f'<div class="xp"><div class="xp-t"><span>{ico("info", 20)}</span>{title}</div>'
                f'<div class="xp-g{one}">{body}</div>{foot}</div>', unsafe_allow_html=True)


def sharpe_work(growth: pd.Series, shown: float, lbl: str):
    """Sharpe worked out from a growth curve. Returned only when it agrees with the figure on the page."""
    r = growth.pct_change().dropna()
    mu, sd = float(r.mean() * 252), float(r.std() * np.sqrt(252))
    if not sd or not np.isfinite(shown) or abs((mu - rf) / sd - shown) > 0.02:
        return None
    return (lbl, f"(average return {mu:.1%} − risk-free {rf:.1%}) ÷ volatility {sd:.1%} = <b>{shown:.2f}</b>")


def fall_work(growth: pd.Series, amount: float, lbl: str):
    """Peak, trough and size of the deepest fall in a growth curve."""
    low = (growth / growth.cummax() - 1).idxmin()
    top = growth.loc[:low].idxmax()
    a, b = float(growth.loc[top] * amount), float(growth.loc[low] * amount)
    return (lbl, f"Peak {inr(a)} on {top:%d %b %Y}, low {inr(b)} on {low:%d %b %Y}. "
                 f"{inr(b)} ÷ {inr(a)} − 1 = <b>{b / a - 1:.1%}</b>")


def chart(fig, height=440):
    t = fig.layout.title.text
    if t and not str(t).startswith("<b>"):
        fig.update_layout(title=dict(text=f"<b>{t}</b>", font=dict(size=18, family="Plus Jakarta Sans, sans-serif"), x=0, xref="container", xanchor="left", pad=dict(l=24)))
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=26, r=26, t=70, b=26),
        font=dict(family="Inter, sans-serif", color="#0b192c", size=13),
        legend_title=None,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        colorway=COLORS,
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1", zerolinecolor="#cbd5e1", title_font_color="#0b192c", tickfont_color="#0b192c")
    fig.update_yaxes(gridcolor="#e9eef2", linecolor="#cbd5e1", zerolinecolor="#cbd5e1", title_font_color="#0b192c", tickfont_color="#0b192c")
    fig.update_layout(legend=dict(font=dict(color="#0b192c")), title_font_color="#0b192c")
    _decorate(fig, height)
    st.plotly_chart(fig, width="stretch",
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})


def _is_timeseries(fig):
    for tr in fig.data:
        x = getattr(tr, "x", None)
        if x is None or len(x) < 30:
            continue
        arr = np.asarray(x)
        if np.issubdtype(arr.dtype, np.datetime64):
            return pd.to_datetime(arr)
        if arr.dtype == object and isinstance(arr[0], (pd.Timestamp, _dt)):
            return pd.to_datetime(arr)
    return None


def _decorate(fig, height):
    """Shared chart graphics: tooltips, rounded bars, and for time series a zoom bar, crosshair and end dots."""
    try:
        fig.update_layout(hoverlabel=dict(bgcolor="#ffffff", bordercolor="#cbd7e2",
                                          font=dict(family="Inter, sans-serif", color="#0b192c", size=12)))
        try:
            fig.update_layout(barcornerradius=4)
        except Exception:
            pass
        xs = _is_timeseries(fig)
        if xs is None:
            return
        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1,
                         spikedash="dot", spikecolor="#94a3b8")
        if height >= 360 and (xs.max() - xs.min()).days > 90:
            fig.update_layout(xaxis=dict(rangeselector=dict(
                buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                         dict(count=6, label="6M", step="month", stepmode="backward"),
                         dict(count=1, label="YTD", step="year", stepmode="todate"),
                         dict(count=1, label="1Y", step="year", stepmode="backward"),
                         dict(step="all", label="All")],
                x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="#eef6f6", activecolor="#9fd3d3",
                bordercolor="#cbd7e2", borderwidth=1, font=dict(size=11, color="#0b192c"))))
        lines = [t for t in fig.data if getattr(t, "type", "") == "scatter" and (t.mode in (None, "lines"))
                 and not getattr(t, "fill", None) and getattr(t.line, "width", None) != 0
                 and getattr(t, "xaxis", "x") in (None, "x")]
        if 0 < len(lines) <= MAX_BANKS + 2:
            _label_line_ends(fig, lines, height)
    except Exception:
        pass


def _label_line_ends(fig, lines, height):
    """Dot and name at the end of each line, nudged apart so names never overlap.

    Replaces the legend only when every series in it has been named this way."""
    ends, lo, hi = [], np.inf, -np.inf
    for t in lines:
        y = np.asarray(t.y, dtype=float)
        ok = np.flatnonzero(np.isfinite(y))
        if len(ok) == 0:
            continue
        lo, hi = min(lo, y[ok].min()), max(hi, y[ok].max())
        if t.line.color:
            ends.append((t, pd.Timestamp(t.x[ok[-1]]), float(y[ok[-1]])))
    for t, x, y in ends:
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=9, color=t.line.color, line=dict(color="#ffffff", width=2))))
    ends_x = [pd.to_datetime(np.asarray(t.x)[[0, -1]]) for t in fig.data if getattr(t, "x", None) is not None and len(t.x)]
    first, last = min(e.min() for e in ends_x), max(e.max() for e in ends_x)
    named = sorted((e for e in ends if e[0].name and (last - e[1]).days <= 7), key=lambda e: e[2])
    if not named:
        return
    panels = 1.45 if getattr(fig.layout, "yaxis2", None) and fig.layout.yaxis2.domain else 1.0
    per_unit = (height - 110) / panels / ((hi - lo) * 1.1 or 1)
    want = [y * per_unit for _, _, y in named]
    at = list(want)
    for k in range(1, len(at)):
        at[k] = max(at[k], at[k - 1] + 17)
    shift = sum(a - w for a, w in zip(at, want)) / len(at)
    for (t, x, y), a, w in zip(named, at, want):
        fig.add_annotation(x=x, y=y, xref="x", yref="y", text=f"<b>{t.name}</b>", showarrow=False, xanchor="left",
                           xshift=9, yshift=a - w - shift, font=dict(size=12, color=INK))
    fig.update_layout(margin_r=40 + int(7.6 * max(len(t.name) for t, _, _ in named)))
    fig.update_xaxes(range=[first, last])
    done = {id(t) for t, _, _ in named}
    if all(id(t) in done or t.showlegend is False for t in fig.data):
        fig.update_layout(showlegend=False)


def pnl_table(df: pd.DataFrame, fmt: str = "{:.1%}"):
    """Table shaded red below zero and green above, stronger for larger moves."""
    top = float(np.nanmax(np.abs(df.to_numpy(dtype=float)))) or 1.0

    def shade(d):
        def css(x):
            if pd.isna(x):
                return ""
            rgb = "21,128,61" if x >= 0 else "185,28,28"
            return f"background-color: rgba({rgb},{0.06 + 0.34 * abs(x) / top:.2f}); color: {INK}"
        return pd.DataFrame([[css(x) for x in row] for row in d.to_numpy(dtype=float)], index=d.index, columns=d.columns)

    return df.style.format(fmt, na_rep="–").apply(shade, axis=None)


def kpi(lbl: str, val: str, sub: str = "", cls: str = "navy") -> str:
    return (f'<div class="fc-card"><div class="fc-lbl">{lbl}</div><div class="fc-val {cls}">{val}</div>'
            f'<div class="fc-sub">{sub}</div></div>')


def page_turn(direction: str):
    """Ask the next run to play the page-change animation."""
    st.session_state.turn_n = st.session_state.get("turn_n", 0) + 1
    st.session_state.turn_dir = direction


def _depth(section: str, view: str | None) -> tuple:
    """Position of a page in the menu, so moving on slides one way and going back slides the other."""
    if section not in SECTIONS:
        return (-2, -1) if section == "welcome" else (-1, -1)
    keys = [k for k, _, _ in VIEWS[section]]
    return (list(SECTIONS).index(section), keys.index(view) if view in keys else -1)


def nav(section: str, view: str | None = None):
    here, there = _depth(st.session_state.section, st.session_state.view), _depth(section, view)
    if there != here:
        page_turn("fwd" if there > here else "back")
    st.session_state.section, st.session_state.view = section, view
    st.session_state.open_folders = [section] if section in SECTIONS else []  # one folder open at a time


def toggle_folder(section: str):
    """Sidebar folder click: open it (closing any other) and go to its page, or close it if it's open."""
    if section in st.session_state.open_folders:
        st.session_state.open_folders = []
    else:
        nav(section)


def card_columns(n: int, gap: str = "medium") -> list:
    """n card slots, at most four to a row (five to eight banks wrap onto a second row)."""
    per = n if n <= 4 else 3 if n in (5, 6) else 4
    slots = []
    while len(slots) < n:
        slots += st.columns(per, gap=gap)
    return slots[:n]


def init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


for _k in [k for k in st.session_state.keys() if str(k).startswith("p_")]:
    st.session_state[_k] = st.session_state[_k]

init("section", "welcome")
init("open_folders", [])
init("view", None)
init("p_period", "1 Year")
init("p_rf", 6.5)
init("p_banks", list(DEFAULT_BANKS))
init("p_source", "Live – Yahoo Finance")


# ---------------------------------------------------------------------------
# CACHED DATA & ANALYTICS
# ---------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_yahoo(tickers: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(tickers), period="5y", interval="1d", auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    close = close.reindex(columns=list(tickers))
    missing = [t for t in tickers if close[t].isna().all()]
    if missing:
        raise ValueError(f"No data for: {', '.join(missing)}")
    return an.clean_prices(close)


def load_csv(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime")), df.columns[0])
    return an.clean_prices(df.set_index(date_col))


@st.cache_data(show_spinner=False)
def c_stats(prices, rf):
    return an.summary_stats(prices, rf)


@st.cache_data(show_spinner="Optimising portfolios…")
def c_portfolio(prices, rf, max_w, n_sims):
    return an.portfolio_analysis(prices, rf, max_w, n_sims)


@st.cache_data(show_spinner=False)
def c_scoreboard(prices, cost_bps, rf):
    return an.strategy_scoreboard(prices, cost_bps, rf)


@st.cache_data(show_spinner="Selecting lag order and fitting ARDL…")
def c_ardl(df, dep, exogs, maxlag, maxorder, ic):
    return an.run_ardl(df, dep, list(exogs), maxlag, maxorder, ic)


def _statsmodels_names():
    """statsmodels 0.15 renamed the bounds-test fields (stat is now statistic, and so on).
    This lets analytics.py read them under either name, whichever version is installed."""
    try:
        from statsmodels.tsa.ardl import BoundsTestResult as res
    except Exception:
        return
    for old, new in (("stat", "statistic"), ("crit_vals", "critical_values"), ("p_values", "pvalue")):
        for missing, present in ((old, new), (new, old)):
            if not hasattr(res, missing) and hasattr(res, present):
                setattr(res, missing, property(lambda self, name=present: getattr(self, name)))


@st.cache_data(show_spinner="Running bounds test…")
def c_bounds(df, dep, exogs, order):
    _statsmodels_names()
    return an.ardl_bounds_test(df, dep, list(exogs), order, case=3)


@st.cache_data(show_spinner=False)
def c_adf(series_map_df):
    return an.adf_table({c: series_map_df[c] for c in series_map_df.columns})


@st.cache_data(show_spinner="Testing parameter combinations…")
def c_grid(price, cost_bps, rf, years):
    longs = range(20, 201, 20) if years == 5 else range(20, 121, 10)
    return an.sma_grid(price, range(5, 51, 5), longs, cost_bps, rf)


TREND_UP = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
    'stroke-linejoin="round"><polyline points="3 17 9 11 13 15 21 7"/><polyline points="15 7 21 7 21 13"/></svg>'
)
TREND_DOWN = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
    'stroke-linejoin="round"><polyline points="3 7 9 13 13 9 21 17"/><polyline points="15 17 21 17 21 11"/></svg>'
)


def pf_card(name: str, ret: float, vol: float, sharpe: float, sub: str = "") -> str:
    sub_html = f'<div class="pfc-sub">{sub}</div>' if sub else ""
    cls, icon = ("pos", TREND_UP) if ret >= 0 else ("neg", TREND_DOWN)
    sh = f"{sharpe:.2f}" if np.isfinite(sharpe) else "–"
    return (
        f'<div class="pfc"><div class="pfc-name">{name}</div>{sub_html}'
        f'<div class="pfc-box"><div class="pfc-lbl">Expected return</div><div class="pfc-val {cls}">{ret:.2%} {icon}</div></div>'
        f'<div class="pfc-box"><div class="pfc-lbl">Volatility</div><div class="pfc-val navy">{vol:.2%}</div></div>'
        f'<div class="pfc-box hl"><div class="pfc-lbl">Sharpe ratio</div><div class="pfc-val indigo">{sh}</div></div></div>'
    )


@st.cache_data(show_spinner="Simulating 5,000 future paths…")
def c_forecast(prices, weights, horizon, method, drift, rf):
    return an.portfolio_forecast(prices, list(weights), horizon, 5000, method, drift, rf)


# ---------------------------------------------------------------------------
# GRAPHICS — inline SVG icons and illustrations
# ---------------------------------------------------------------------------
_ICON_PATHS = {
    "line": '<polyline points="3 17 9 11 13 15 21 7"/><polyline points="15 7 21 7 21 13"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-1 1"/><path d="M14 11a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l1-1"/>',
    "bars": '<path d="M5 20V11M11 20V5M17 20v-7M2 20h20"/>',
    "down": '<polyline points="3 7 9 13 13 9 21 17"/><polyline points="15 17 21 17 21 11"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M4 21h16"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "pie": '<path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/>',
    "award": '<circle cx="12" cy="9" r="6"/><path d="M8.5 14 7 22l5-3 5 3-1.5-8"/>',
    "sparkle": '<path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8z"/><path d="M19 15l.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8z"/>',
    "sliders": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "flask": '<path d="M9 3h6M10 3v6L4 19a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2L14 9V3M7 14h10"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "activity": '<polyline points="3 12 7 12 10 4 14 20 17 12 21 12"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
    "anchor": '<circle cx="12" cy="5" r="2"/><path d="M12 7v14M5 13a7 7 0 0 0 14 0M3 13h4M17 13h4"/>',
    "file": '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h6"/>',
    "pin": '<path d="M12 21s-7-6-7-11a7 7 0 0 1 14 0c0 5-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/>',
    "wallet": '<rect x="3" y="6" width="18" height="13" rx="2"/><path d="M3 10h18"/><circle cx="16" cy="14.5" r="1"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01"/>',
    "trophy": '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/>',
    "flame": '<path d="M12 3c1 4 5 6 5 11a5 5 0 0 1-10 0c0-3 2-4 2-7 1 1 2 2 3 4V3z"/>',
    "radio": '<circle cx="12" cy="12" r="2"/><path d="M16.2 7.8a6 6 0 0 1 0 8.4M7.8 16.2a6 6 0 0 1 0-8.4M19 5a10 10 0 0 1 0 14M5 19A10 10 0 0 1 5 5"/>',
    "compare": '<path d="M7 4v16M17 4v16M3 8l4-4 4 4M13 16l4 4 4-4"/>',
    "sigma": '<path d="M18 4H6l6 8-6 8h12"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
    "candle": '<path d="M8 3v3M8 15v6M16 3v6M16 17v4"/><rect x="6" y="6" width="4" height="9" rx="1"/><rect x="14" y="9" width="4" height="8" rx="1"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "filter": '<polygon points="3 4 21 4 14 12 14 20 10 18 10 12 3 4"/>',
    "building": '<path d="M3 21h18M5 21V9l7-5 7 5v12M9 21v-6h6v6"/>',
    "news": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 8h10M7 12h10M7 16h6"/>',
    "bell": '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10 21a2 2 0 0 0 4 0"/>',
    "scale": '<path d="M12 3v18M5 7h14M8 21h8"/><path d="M5 7l-3 7a3 3 0 0 0 6 0zM19 7l-3 7a3 3 0 0 0 6 0z"/>',
    "bulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.6.6 1 1.5 1 2.5h6c0-1 .4-1.9 1-2.5A6 6 0 0 0 12 3z"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "bank": '<path d="M3 10l9-6 9 6"/><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8M3 20h18"/>',
}


def ico(name: str, size: int = 20, color: str = "currentColor", sw: float = 2) -> str:
    return (f'<svg class="ic" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS.get(name, "")}</svg>')


SECTION_ICONS = {"ml": "sparkle", "market": "candle", "research": "search", "data": "table", "portfolio": "pie", "ardl": "activity",
                 "algo": "cpu", "compare": "compare"}
VIEW_ICONS = {
    "ml": {"advice": "target", "clues": "search", "predict": "cpu", "tree": "layers", "drivers": "bars", "score": "shield"},
    "data": {"prices": "line", "stats": "table", "corr": "link", "dist": "bars", "dd": "down", "download": "download"},
    "portfolio": {"frontier": "target", "weights": "pie", "scorecard": "award", "growth": "line",
                  "forecast": "sparkle", "inputs": "sliders"},
    "ardl": {"adf": "flask", "model": "layers", "fit": "activity", "diag": "shield", "bounds": "anchor", "lag": "calendar", "lagsum": "table", "output": "file"},
    "algo": {"signals": "pin", "equity": "wallet", "drawdown": "down", "metrics": "table", "trades": "list",
             "scoreboard": "trophy", "heatmap": "flame"},
    "market": {"value": "scale", "live": "radio", "vs_nifty": "compare", "beta": "sigma", "returns": "calendar", "explorer": "search",
               "chart": "candle"},
    "research": {"movers": "zap", "screener": "filter", "fundamentals": "building", "news": "news", "alerts": "bell"},
    "compare": {"risk": "scale", "weights": "pie", "ardl": "layers", "trading": "candle"},
}


def sec_title(text: str, ic: str, extra: str = "", style_: str = "") -> str:
    st_ = f' style="{style_}"' if style_ else ""
    return f'<div class="sec-title"{st_}><span class="sec-ic">{ico(ic, 18)}</span>{text}{extra}</div>'


TILE_ART = {
    "ml": (
        '<svg class="tile-art" viewBox="0 0 240 90" preserveAspectRatio="xMidYMid meet">'
        '<path d="M120 16 L70 46 M120 16 L170 46 M70 46 L45 76 M170 46 L145 76 M170 46 L195 76" fill="none" stroke="#cbd7e2" stroke-width="3"/>'
        '<path d="M120 16 L70 46 L95 76" fill="none" stroke="#0E9494" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
        + "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>' for x, y, r, c in
                  [(120, 16, 9, TEAL), (70, 46, 8, TEAL), (170, 46, 8, "#99a5d8"), (45, 76, 7, "#e9a8a2"), (95, 76, 8, "#16a34a"),
                   (145, 76, 7, "#a5d6bb"), (195, 76, 7, "#e9a8a2")]) + "</svg>"),
    "portfolio": (
        '<svg class="tile-art" viewBox="0 0 240 90" preserveAspectRatio="xMidYMid meet">'
        '<defs><linearGradient id="gpf" x1="0" x2="1"><stop offset="0" stop-color="#0E9494"/><stop offset="1" stop-color="#4A5BC4"/></linearGradient></defs>'
        + "".join(f'<circle cx="{x}" cy="{y}" r="2.6" fill="#99d6d6" opacity=".8"/>' for x, y in
                  [(70, 70), (82, 62), (95, 66), (104, 55), (116, 60), (126, 48), (138, 52), (146, 44), (158, 49),
                   (166, 40), (176, 45), (90, 74), (112, 70), (134, 63), (152, 58), (170, 54), (186, 50)])
        + '<path d="M55 78 C75 50, 110 30, 205 18" fill="none" stroke="url(#gpf)" stroke-width="3.2" stroke-linecap="round"/>'
        '<polygon points="150,26 153,33 160,33 154.5,37.5 156.5,44.5 150,40.3 143.5,44.5 145.5,37.5 140,33 147,33" fill="#C77700"/>'
        '<line x1="40" y1="82" x2="225" y2="82" stroke="#cbd7e2"/><line x1="40" y1="82" x2="40" y2="8" stroke="#cbd7e2"/></svg>'),
    "ardl": (
        '<svg class="tile-art" viewBox="0 0 240 90" preserveAspectRatio="xMidYMid meet">'
        '<path d="M10 55 C30 25, 50 25, 70 50 S110 80, 130 50 S170 20, 190 45 S220 65, 232 50" fill="none" stroke="#cbd7e2" stroke-width="5" stroke-linecap="round"/>'
        '<path d="M10 58 C30 30, 50 30, 70 52 S110 76, 130 52 S170 26, 190 47 S220 62, 232 52" fill="none" stroke="#0E9494" stroke-width="2.6" stroke-linecap="round"/>'
        + "".join(f'<rect x="{x}" y="{82 - h}" width="10" height="{h}" rx="3" fill="{c}"/>' for x, h, c in
                  [(30, 14, INDIGO), (46, 22, INDIGO), (62, 10, "#99d6d6"), (78, 18, INDIGO), (94, 8, "#99d6d6")])
        + '<text x="112" y="82" font-size="10" fill="#64748b" font-family="Inter">lags t-1 … t-5</text></svg>'),
    "algo": (
        '<svg class="tile-art" viewBox="0 0 240 90" preserveAspectRatio="xMidYMid meet">'
        + "".join(
            f'<line x1="{x + 5}" y1="{hi}" x2="{x + 5}" y2="{lo}" stroke="{c}" stroke-width="1.6"/>'
            f'<rect x="{x}" y="{min(o, cl)}" width="10" height="{abs(o - cl) or 2}" rx="2" fill="{c}"/>'
            for x, o, cl, hi, lo, c in
            [(20, 60, 50, 44, 66, "#16a34a"), (38, 50, 56, 46, 62, "#dc2626"), (56, 56, 42, 38, 60, "#16a34a"),
             (74, 42, 48, 36, 54, "#dc2626"), (92, 48, 34, 28, 52, "#16a34a"), (110, 34, 26, 20, 40, "#16a34a"),
             (128, 26, 36, 22, 42, "#dc2626"), (146, 36, 44, 30, 50, "#dc2626"), (164, 44, 30, 26, 48, "#16a34a"),
             (182, 30, 20, 14, 34, "#16a34a"), (200, 20, 24, 12, 30, "#dc2626")])
        + '<polygon points="61,74 56,82 66,82" fill="#16a34a"/><polygon points="151,18 146,10 156,10" fill="#dc2626"/>'
          '<path d="M10 70 C60 64, 110 40, 230 22" fill="none" stroke="#0E9494" stroke-width="2" stroke-dasharray="4 4"/></svg>'),
}


# ---------------------------------------------------------------------------
# SIDEBAR — brand, window, folder explorer, settings
# ---------------------------------------------------------------------------
NAV_GROUPS = [("Decide", ["ml"]), ("Markets", ["market", "research"]), ("Analysis", ["data", "portfolio", "ardl", "algo", "compare"])]
NAV_ICONS = {
    "welcome": ":material/waving_hand:",
    "home": ":material/space_dashboard:",
    "ml": ":material/lightbulb:",
    "market": ":material/candlestick_chart:",
    "research": ":material/travel_explore:",
    "data": ":material/table_chart:",
    "portfolio": ":material/donut_large:",
    "ardl": ":material/insights:",
    "algo": ":material/smart_toy:",
    "compare": ":material/compare_arrows:",
}
def brand() -> str:
    """The name with its two i's drawn as a green and a red candle. Screen readers just hear the name."""
    return f'<span class="fx" role="img" aria-label="Finlytix">F<i></i>NLYT<i class="dn"></i>X</span>'


LOGO_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#ffffff" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M3 10l9-6 9 6"/><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8"/>'
    '<path d="M3 20h18"/></svg>'
)

with st.sidebar:
    st.markdown(
        f'<div class="sb-brand"><div class="sb-logo">{LOGO_SVG}</div><div><div class="sb-name">{brand()}</div>'
        f'<div class="sb-sub">{APP_TAGLINE}, NMIMS Bengaluru</div></div></div>',
        unsafe_allow_html=True,
    )
    sb_market = st.container()
    st.markdown('<div class="sb-label">Analysis window</div>', unsafe_allow_html=True)
    st.radio("Analysis window", list(PERIODS), key="p_period", horizontal=True, label_visibility="collapsed",
             on_change=page_turn, args=("fwd",))
    st.markdown('<div class="sb-label">Overview</div>', unsafe_allow_html=True)
    st.button(
        "Start here",
        key="nav_welcome",
        icon=NAV_ICONS["welcome"],
        on_click=nav,
        args=("welcome",),
        width="stretch",
        type="primary" if st.session_state.section == "welcome" else "secondary",
    )
    st.button(
        "Home",
        key="nav_home",
        icon=NAV_ICONS["home"],
        on_click=nav,
        args=("home",),
        width="stretch",
        type="primary" if st.session_state.section == "home" else "secondary",
    )
    for grp, secs in NAV_GROUPS:
        st.markdown(f'<div class="sb-label">{grp}</div>', unsafe_allow_html=True)
        for sec in secs:
            title = SECTIONS[sec][1]
            is_open = sec in st.session_state.open_folders
            here = st.session_state.section == sec and st.session_state.view is None
            st.button(
                f"{title}  {'▾' if is_open else '▸'}",
                key=f"nav_{sec}",
                icon=NAV_ICONS[sec],
                on_click=toggle_folder,
                args=(sec,),
                width="stretch",
                type="primary" if here else "secondary",
                help=("Click to close" if is_open else "Click to open"),
            )
            if is_open:
                for vk, vlabel, _ in VIEWS[sec]:
                    _, col = st.columns([0.12, 0.88])
                    col.button(
                        vlabel,
                        key=f"nav_{sec}_{vk}",
                        on_click=nav,
                        args=(sec, vk),
                        width="stretch",
                        type="primary" if st.session_state.section == sec and st.session_state.view == vk else "secondary",
                    )

    st.markdown('<div class="sb-label">Settings</div>', unsafe_allow_html=True)
    with st.expander("Data & assumptions", icon=":material/tune:"):
        _live = st.session_state.p_source.startswith("Live")
        st.multiselect(
            "Banks to analyse",
            list(BANK_UNIVERSE),
            key="p_banks",
            max_selections=MAX_BANKS,
            placeholder="Choose banks",
            disabled=not _live,
            help=f"Type to search, or scroll the list. Pick {MIN_BANKS} to {MAX_BANKS} banks.",
        )
        if not _live:
            st.caption("The banks come from the CSV. Switch to live data to choose others.")
        st.radio("Data source", ["Live – Yahoo Finance", "Bundled CSV in repo", "Upload CSV"], key="p_source")
        upload = st.file_uploader("CSV: Date + one column per bank", type="csv") if st.session_state.p_source == "Upload CSV" else None
        st.number_input("Risk-free rate (% p.a.)", 0.0, 15.0, step=0.25, key="p_rf", help="Current 91-day T-bill or 10-yr G-sec yield.")
    sb_footer = st.container()


# ===========================================================================
# WELCOME — drawn before any download, so it opens straight away
# ===========================================================================
@st.cache_data(show_spinner=False)
def fundamentals() -> pd.DataFrame:
    """Yearly accounts of the four banks, FY2016 to FY2026, from the uploaded Bloomberg and annual report files."""
    return ml.load_fundamentals()


def page_welcome():
    f = fundamentals()
    n_banks = f["bank"].nunique()
    whole = f.groupby("fy").filter(lambda g: g["net_profit"].notna().sum() == n_banks)
    profit = whole.groupby("fy")["net_profit"].sum()
    low, end = int(profit.idxmin()), int(profit.index[-1])
    uco = f[f["bank"] == "UCOBANK"].set_index("fy")
    iob = f[f["bank"] == "IOB"].set_index("fy")

    with st.container(key="wl_hero"):
        st.markdown(
            f'<div class="wl"><h1>{brand()}</h1><h2>Should you buy, keep or sell a PSU bank share?</h2>'
            "<p>Finlytix looks at the share price, the bank's accounts and three machine learning models. "
            "Then it gives you one suggestion in plain words and shows how it got there.</p>"
            "<p>Free to use, and you don't need a finance background.</p></div>",
            unsafe_allow_html=True,
        )
        with st.container():
            st.button("Tell me what to do with my money", key="wlb_advice", icon=":material/arrow_forward:", on_click=nav, args=("ml", "advice"), width="stretch")
            st.button("Go to the dashboard", key="wlb_home", icon=":material/space_dashboard:", on_click=nav, args=("home",), width="stretch")
    with st.container(key="wl_chart"):
        fig = go.Figure(go.Bar(x=[f"FY{str(y)[2:]}" for y in profit.index], y=profit.values,
                               marker_color=[GAIN if x >= 0 else LOSS for x in profit], text=[f"{x / 1000:+,.1f}" for x in profit],
                               textposition="outside", cliponaxis=False, hovertemplate="%{x}: ₹%{y:,.0f} crore<extra></extra>"))
        fig.update_layout(title="Yearly profit or loss (₹ thousand crore)")
        fig.update_yaxes(visible=False)
        chart(fig, 430)
        st.markdown('<div style="padding:0 26px 20px;color:#64748b;font-size:.86rem">Canara Bank, Central Bank of India, Indian Overseas Bank and UCO Bank added together.</div>', unsafe_allow_html=True)

    st.markdown(sec_title("The story behind it", "news"), unsafe_allow_html=True)
    st.markdown(
        '<div class="story">'
        f'<div><b class="n r">{inr(profit[low])} cr</b><h3>In FY{low}, these banks were in deep trouble</h3>'
        f"<p>Four government banks lost this much in a single year. At Indian Overseas Bank, about {iob.loc[low, 'gnpa']:.0f} of every 100 rupees lent had turned into a bad loan. "
        "Many people wrote PSU bank shares off.</p></div>"
        f'<div><b class="n">{inr(profit[end])} cr</b><h3>By FY{end}, they had turned around</h3>'
        f"<p>Together they earned this much profit. Bad loans at Indian Overseas Bank fell to {iob.loc[end, 'gnpa']:.1f} in every 100.</p></div>"
        f'<div><b class="n r">{uco.loc[end, "ret"]:.0f}%</b><h3>But a better bank didn\'t always mean a better share</h3>'
        f"<p>UCO Bank's profit grew {uco.loc[end, 'net_profit'] / uco.loc[end - 1, 'net_profit'] - 1:.0%} in FY{end}, yet its share lost this much. It had already more than doubled in FY2023, and again in FY2024. "
        "Knowing when a price has run ahead is hard, and that is why we built Finlytix.</p></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown(sec_title("Who it is for", "search"), unsafe_allow_html=True)
    for k, (ic, t, d, btn, go_) in enumerate([
        ("pin", "You're buying your first share", "You have some savings and keep hearing about PSU banks. See whether the price is fair and how much you could lose.", "Check a bank", ("ml", "advice")),
        ("wallet", "You already own bank shares", "You're wondering whether to keep them, add more or sell. Compare your banks and see the best split between them.", "Review my mix", ("portfolio", "weights")),
        ("flask", "You're studying finance", "You want to see ARDL, Markowitz, backtests and machine learning working on real Indian banks, with the maths shown.", "See the models", ("ml", "score")),
    ]):
        with st.container(key=f"wl_who{k}"):
            st.markdown(f'<div class="who"><span class="sub-ic">{ico(ic, 22)}</span><h3>{t}</h3><p>{d}</p></div>', unsafe_allow_html=True)
            st.button(btn, key=f"wlb_who{k}", icon=":material/arrow_forward:", on_click=nav, args=go_, width="stretch")

    st.markdown(sec_title("What you can ask it", "target"), unsafe_allow_html=True)
    for k, (t, d, btn, go_) in enumerate([
        ("Is this share expensive right now?", "Live P/E and P/B, compared with the bank's own past.", "See live P/E and P/B", ("market", "value")),
        ("How much could I lose?", "The worst falls so far, and how long they took to recover.", "See the worst falls", ("data", "dd")),
        ("Which numbers should I look at?", "What matters most for returns, safety or calm, and how each bank scores.", "See the numbers that matter", ("ml", "clues")),
        ("What do the models expect next?", "Logistic regression, a decision tree and a random forest, side by side.", "See ML predictions", ("ml", "predict")),
        ("How should I split my money?", "The mix of banks that gave the most return for its risk.", "See the best split", ("portfolio", "frontier")),
        ("If one bank falls, do the others follow?", "How closely the banks move together, and who leads.", "See the links", ("data", "corr")),
    ]):
        with st.container(key=f"wl_ask{k}"):
            st.markdown(f'<div class="ask"><b>{t}</b><span>{d}</span></div>', unsafe_allow_html=True)
            st.button(btn, key=f"wlb_ask{k}", icon=":material/arrow_forward:", on_click=nav, args=go_, width="stretch")

    st.markdown(
        '<div class="fine"><b style="color:#fff">Good to know.</b> Prices come from Yahoo Finance. Bank accounts come from Bloomberg and annual reports, FY2016 to '
        f"FY{end}. Finlytix is a student project from NMIMS Bengaluru for learning. It is not SEBI-registered investment advice, and no model can know the future.</div>",
        unsafe_allow_html=True,
    )


if st.session_state.section == "welcome":
    if st.session_state.get("turn_n", 0) % 2:
        st.empty()
    with st.container(key=f"pg_{st.session_state.get('turn_dir', 'fwd')}{st.session_state.get('turn_n', 0) % 2}"):
        page_welcome()
    st.stop()


# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
source = st.session_state.p_source
tickers = tuple(BANK_UNIVERSE[n] for n in st.session_state.p_banks if n in BANK_UNIVERSE)
if source == "Live – Yahoo Finance" and len(tickers) < MIN_BANKS:
    st.info(f"Choose at least {MIN_BANKS} banks in the sidebar under Settings, Data & assumptions.")
    st.stop()
prices_all, data_note = None, ""
try:
    if source == "Live – Yahoo Finance":
        with st.spinner("Downloading 5 years of daily prices…"):
            prices_all = load_yahoo(tickers)
        data_note = "Live · Yahoo Finance"
    elif source == "Bundled CSV in repo":
        prices_all, data_note = load_csv(BUNDLED), "Bundled CSV"
    else:
        if upload is None:
            st.info("⬅️ Upload a CSV in Settings to continue.")
            st.stop()
        prices_all, data_note = load_csv(upload), "Uploaded CSV"
except Exception as e:
    if source == "Live – Yahoo Finance" and BUNDLED.exists():
        st.toast("Live download failed, so the app is showing the banks saved in the bundled CSV.", icon="⚠️")
        prices_all, data_note = load_csv(BUNDLED), "Bundled CSV (fallback)"
    else:
        st.error(f"Could not load data: {e}")
        st.stop()

prices_all = prices_all.rename(columns=label)
BANKS = list(prices_all.columns)
period_label = st.session_state.p_period
years = PERIODS[period_label]
rf = st.session_state.p_rf / 100
prices = an.slice_years(prices_all, years)
data_by_period = {k: an.slice_years(prices_all, v) for k, v in PERIODS.items()}
# A bank keeps its colour when others are added or removed
_kept = {b: c for b, c in st.session_state.get("bank_colors", {}).items() if b in BANKS}
_free = [c for c in COLORS if c not in _kept.values()]
for _i, _b in enumerate(b for b in BANKS if b not in _kept):
    _kept[_b] = _free[_i] if _i < len(_free) else COLORS[_i % len(COLORS)]
st.session_state.bank_colors = color_map = _kept
win = period_label.lower()

for k, v in {
    "p_maxw": 1.0,
    "p_nsims": 5000,
    "p_ardl_dep": BANKS[0],
    "p_ardl_form": ARDL_FORMS[0],
    "p_ardl_p": 4,
    "p_ardl_q": 4,
    "p_ardl_ic": "aic",
    "p_algo_bank": BANKS[0],
    "p_algo_strat": "SMA Crossover",
    "p_cost": 15.0,
    "p_capital": 100000,
    "p_sma_s": 20,
    "p_sma_l": 50,
    "p_macd_f": 12,
    "p_macd_s": 26,
    "p_macd_sig": 9,
    "p_rsi_n": 14,
    "p_rsi_lo": 30,
    "p_rsi_hi": 70,
    "p_bb_w": 20,
    "p_bb_k": 2.0,
    "p_price_mode": "Rebased to 100",
    "p_sb_metric": "Total return",
}.items():
    init(k, v)
if st.session_state.get("weights_for") != BANKS:
    # The set of banks changed: restart "Build your own" from an equal split that adds up to exactly 100
    _eq = round(100 / len(BANKS), 2)
    for _b in BANKS:
        st.session_state[f"p_cw_{_b}"] = _eq
    st.session_state[f"p_cw_{BANKS[-1]}"] = round(100 - _eq * (len(BANKS) - 1), 2)
    st.session_state.weights_for = list(BANKS)
for _b in BANKS:
    init(f"p_cw_{_b}", round(100 / len(BANKS), 2))
MIN_CAP = min(1.0, float(np.ceil(100 / len(BANKS)) / 100))  # lowest cap that still lets weights reach 100%
st.session_state.p_maxw = max(float(st.session_state.p_maxw), MIN_CAP)
for k, v in {
    "p_fc_port": "Max Sharpe",
    "p_fc_h": "1 year",
    "p_fc_amt": 100000,
    "p_fc_method": "Bootstrap (historical days)",
    "p_fc_drift": "Historical average",
}.items():
    init(k, v)
if st.session_state.p_ardl_dep not in BANKS:
    st.session_state.p_ardl_dep = BANKS[0]
if st.session_state.p_algo_bank not in BANKS:
    st.session_state.p_algo_bank = BANKS[0]
_others = [b for b in BANKS if b != st.session_state.p_ardl_dep]
_saved_x = [x for x in st.session_state.get("p_ardl_x", []) if x in _others]
st.session_state.p_ardl_x = (_saved_x or _others)[:MAX_ARDL_X]


# ---------------------------------------------------------------------------
# MARKET DATA — NIFTY indices, live quotes, bank universe
# ---------------------------------------------------------------------------
INDICES = {"NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK", "NIFTY PSU BANK": "^CNXPSUBANK"}
PSU_BANKS = {"SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK", "IOB", "UCOBANK", "CENTRALBK", "PSB"}
BANK_KIND = "PSU banks" if set(BANKS) <= PSU_BANKS else "banks"
SYM_TO_NAME = {v.replace(".NS", ""): k for k, v in BANK_UNIVERSE.items()}
BANK_UNIVERSE_SYM = {v: v.replace(".NS", "") for v in BANK_UNIVERSE.values()}
BENCH_CSV = Path(__file__).parent / "data" / "benchmarks_5y.csv"
_ticker_of = {label(t): t for t in tickers}


def ticker_of(b: str) -> str:
    return _ticker_of.get(b, BANK_UNIVERSE.get(SYM_TO_NAME.get(b, ""), f"{b}.NS"))


def _field(raw: pd.DataFrame, field: str, syms) -> pd.DataFrame:
    syms = list(syms)
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        df = raw[field] if field in lvl0 else raw.xs(field, axis=1, level=1)
    else:
        df = raw[[field]].rename(columns={field: syms[0]})
    df = df.reindex(columns=syms)
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_closes(syms: tuple, period: str = "5y") -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(syms), period=period, interval="1d", auto_adjust=True, progress=False, threads=False, timeout=15)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    close = _field(raw, "Close", syms).dropna(axis=1, how="all")
    if close.empty:
        raise ValueError("Yahoo Finance returned no prices.")
    return close.sort_index().ffill()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_quotes(syms: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(syms), period="5d", interval="1d", auto_adjust=False, progress=False, threads=False, timeout=10)
    if raw is None or raw.empty:
        raise ValueError("no quotes")
    c, h, l, vv = (_field(raw, f, syms) for f in ("Close", "High", "Low", "Volume"))
    rows = {}
    for t in syms:
        s = c[t].dropna()
        if len(s) < 2:
            continue
        rows[t] = {
            "last": float(s.iloc[-1]),
            "prev": float(s.iloc[-2]),
            "high": float(h[t].dropna().iloc[-1]),
            "low": float(l[t].dropna().iloc[-1]),
            "volume": float(vv[t].dropna().iloc[-1]) if vv[t].notna().any() else np.nan,
            "date": s.index[-1],
        }
    if not rows:
        raise ValueError("no quotes")
    q = pd.DataFrame.from_dict(rows, orient="index")
    q["chg"] = q["last"] - q["prev"]
    q["pct"] = q["last"] / q["prev"] - 1
    return q


@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday(syms: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(syms), period="1d", interval="5m", auto_adjust=False, progress=False, threads=False, timeout=10)
    if raw is None or raw.empty:
        raise ValueError("no intraday data")
    return _field(raw, "Close", syms)


@st.cache_data(ttl=900, show_spinner="Loading price history…")
def fetch_ohlc(sym: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False, threads=False, timeout=15)
    if raw is None or raw.empty:
        raise ValueError("no data")
    df = pd.DataFrame({f: _field(raw, f, (sym,))[sym] for f in ("Open", "High", "Low", "Close", "Volume")})
    return df.dropna(subset=["Close"])


@st.cache_data(ttl=3600, show_spinner=False)
def _bench_live() -> pd.DataFrame:
    return fetch_closes(tuple(INDICES.values())).rename(columns={v: k for k, v in INDICES.items()})


def load_benchmarks():
    try:
        return _bench_live(), "Live · Yahoo Finance"
    except Exception:
        if BENCH_CSV.exists():
            try:
                return load_csv(BENCH_CSV), "Bundled CSV"
            except Exception:
                pass
    return None, "unavailable"


def get_quotes(label_to_sym: dict):
    inv = {v: k for k, v in label_to_sym.items()}
    try:
        q = fetch_quotes(tuple(label_to_sym.values()))
        q.index = [inv[t] for t in q.index]
        return q, "live"
    except Exception:
        rows = {}
        for lab in label_to_sym:
            s = None
            if lab in prices_all.columns:
                s = prices_all[lab]
            elif bench_all is not None and lab in bench_all.columns:
                s = bench_all[lab]
            elif lab in BANK_UNIVERSE and BANK_UNIVERSE[lab].replace(".NS", "") in prices_all.columns:
                s = prices_all[BANK_UNIVERSE[lab].replace(".NS", "")]
            if s is None or s.dropna().shape[0] < 2:
                continue
            s = s.dropna()
            rows[lab] = {"last": s.iloc[-1], "prev": s.iloc[-2], "high": np.nan, "low": np.nan, "date": s.index[-1]}
        q = pd.DataFrame.from_dict(rows, orient="index")
        if len(q):
            q["chg"], q["pct"] = q["last"] - q["prev"], q["last"] / q["prev"] - 1
        return q, "offline"


def market_status():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    is_open = now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) <= (15, 30)
    return is_open, now


bench_raw, bench_note = load_benchmarks()
if bench_raw is not None:
    bench_all = bench_raw.reindex(bench_raw.index.union(prices_all.index)).sort_index().ffill().reindex(prices_all.index)
    bench_all = bench_all.dropna(axis=1, how="all")
    bench = bench_all.loc[prices.index]
else:
    bench_all = bench = None
BENCH_OPTS = list(bench_all.columns) if bench_all is not None else []

for k, v in {
    "p_bench": "NIFTY 50",
    "p_beta_bank": BANKS[0],
    "p_roll": "1 year",
    "p_show_nifty": True,
    "p_exp_banks": [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"],
    "p_exp_bench": "NIFTY 50",
    "p_exp_per": "3 years",
    "p_cs_per": "1 year",
    "p_cs_int": "Daily",
    "p_cs_sym": SYM_TO_NAME.get(BANKS[0], "NIFTY 50"),
}.items():
    init(k, v)
if BENCH_OPTS and st.session_state.p_bench not in BENCH_OPTS:
    st.session_state.p_bench = BENCH_OPTS[0]
if st.session_state.p_beta_bank not in BANKS:
    st.session_state.p_beta_bank = BANKS[0]
_years = sorted({int(d.year) for d in prices_all.index})


def _valid_years(v) -> bool:
    """True only for a clean (start, end) pair of years inside the data."""
    try:
        y0, y1 = (int(x) for x in v)
        return _years[0] <= y0 <= y1 <= _years[-1]
    except Exception:
        return False


if not _valid_years(st.session_state.get("p_years")):
    st.session_state.p_years = (_years[0], _years[-1])
else:
    st.session_state.p_years = tuple(int(x) for x in st.session_state.p_years)

_d0, _d1 = prices_all.index[0].date(), prices_all.index[-1].date()
_pd = st.session_state.get("p_dates")
try:
    _ok_dates = len(_pd) == 2 and _d0 <= _pd[0] < _pd[1] <= _d1
except Exception:
    _ok_dates = False
if not _ok_dates and not (isinstance(_pd, (tuple, list)) and len(_pd) == 1):
    st.session_state.p_dates = (_d0, _d1)

with sb_market:
    _sq, _ssrc = get_quotes({"NIFTY 50": INDICES["NIFTY 50"], "NIFTY BANK": INDICES["NIFTY BANK"]})
    if not _sq.empty:
        _open = market_status()[0]
        st.markdown(
            '<div class="sb-mkt"><div class="sb-mkt-top"><span>Markets</span>'
            f'<span class="sb-live {"on" if _open else ""}"><i></i>{"Open" if _open else "Closed"}</span></div>'
            + "".join(
                f'<div class="sb-mkt-row"><span>{lab}</span><div><b>{row["last"]:,.0f}</b>'
                f'<em class="{"u" if row["pct"] >= 0 else "d"}">{"▲" if row["pct"] >= 0 else "▼"} '
                f'{abs(row["pct"]):.2%}</em></div></div>'
                for lab, row in _sq.iterrows()
            )
            + "</div>",
            unsafe_allow_html=True,
        )
with sb_footer:
    st.markdown(
        f'<div class="sb-foot"><div>Data: {data_note}</div><div>Prices to {prices_all.index[-1]:%d %b %Y}</div>'
        f'<div>Built with Streamlit · Yahoo Finance</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# LIVE PRICE TICKER (home page only)
# ---------------------------------------------------------------------------
LIVE_EVERY = 20  # seconds between price checks while NSE is open


@st.cache_data(ttl=LIVE_EVERY - 5, show_spinner=False)
def fetch_live(syms: tuple) -> pd.DataFrame:
    """Latest traded prices. The short cache is shared, so many visitors still cause one download."""
    return getattr(fetch_quotes, "__wrapped__", fetch_quotes)(syms)


def live_market_bar():
    ss = st.session_state
    syms = {**INDICES, **{b: ticker_of(b) for b in BANKS}}
    is_open, now = market_status()
    note = ""
    try:
        q = fetch_live(tuple(syms.values()))
        inv = {v: k for k, v in syms.items()}
        q = q.rename(index=inv)
        ss.live_last = (q, f"{now:%H:%M:%S}")
        note = f"Checked {now:%H:%M:%S} IST"
    except Exception:
        # Keep the last good prices on screen instead of jumping back to old closing prices
        if "live_last" in ss:
            q, at = ss.live_last
            note = f"Can't reach the price feed. Showing prices from {at} IST"
        else:
            q, _ = get_quotes(syms)
            note = "Can't reach the price feed. Showing the last saved prices"
    if q.empty:
        st.info("Live prices aren't available right now. The rest of the app still works.")
        return
    traded_today = pd.Timestamp(q["date"].max()).date() == now.date()
    if is_open and not traded_today:
        is_open = False  # exchange holiday, or no trade yet
    ss.live_n = ss.get("live_n", 0) + 1
    k, seen, cards = ss.live_n % 2, ss.get("live_seen", {}), ""
    for lab, row in q.iterrows():
        show = lambda x: f"{'' if lab in INDICES else '₹'}{x:,.2f}"
        new, old = float(row["last"]), seen.get(lab)
        moved = old is not None and abs(new - old) >= 0.005
        cls = f" lp-move{k} {'lp-up' if new > old else 'lp-down'}" if moved else ""
        was = f'<span class="lp-old" aria-hidden="true">{show(old)}</span>' if moved else ""
        pct = float(row["pct"])
        cards += (
            f'<div class="mk-pill-card{cls}" style="--c:{color_map.get(lab, "#5b6b7a")}">'
            f'<div class="mk-pill-sym">{lab}</div>'
            f'<div class="mk-pill-px lp-px">{was}<span class="lp-new">{show(new)}</span></div>'
            f'<span class="{"mk-up" if pct >= 0 else "mk-dn"}">{"▲" if pct >= 0 else "▼"} {row["chg"]:+,.2f} ({abs(pct):.2%})</span></div>'
        )
    ss.live_seen = {lab: float(x) for lab, x in q["last"].items()}
    wait = f'<div class="lp-track"><i class="lp-wait{k}" style="animation-duration:{LIVE_EVERY}s"></i></div>' if is_open else ""
    st.markdown(
        '<div class="mk-command"><div class="mk-cmd-head"><span class="mk-cmd-title">Live NSE prices</span>'
        f'<div class="mk-status {"open" if is_open else "closed"}"><span class="mk-dot"></span>'
        f'{"Market open" if is_open else "Market closed"}. {note}</div></div>'
        f'<div class="mk-grid-bar">{cards}</div>{wait}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE CHROME
# ---------------------------------------------------------------------------
def hero(title: str, subtitle: str, meta: bool = True):
    dots = "".join(f'<span><i class="dot" style="background:{color_map[b]}"></i><b>{b}</b></span>' for b in BANKS)
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>'
        + (
            f'<div class="hero-meta">{dots}'
            f"<span>{prices.index.min():%d %b %Y} to {prices.index.max():%d %b %Y}, {len(prices)} trading days</span>"
            f"<span>{data_note}</span></div>"
            if meta
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def breadcrumbs(sec: str, vk: str | None = None):
    """Clickable trail back to Home. They are buttons, not links, so your settings survive the click."""
    title = SECTIONS[sec][1]
    with st.container(key="crumbs"):
        st.button("Home", key="crumb_home", icon=":material/home:", on_click=nav, args=("home",))
        if vk is not None:
            st.button(title, key="crumb_section", on_click=nav, args=(sec,))
        here = title if vk is None else next(l for k, l, _ in VIEWS[sec] if k == vk)
        st.markdown(f'<div class="crumb-now" aria-current="page">{here}</div>', unsafe_allow_html=True)


def view_header(sec: str, vk: str):
    vlabel, vdesc = next((l, d) for k, l, d in VIEWS[sec] if k == vk)
    breadcrumbs(sec, vk)
    hero(vlabel, vdesc, meta=sec != "research")


def prev_next(sec: str, vk: str):
    keys = [k for k, _, _ in VIEWS[sec]]
    i = keys.index(vk)
    st.write("")
    c1, c2, c3 = st.columns([1, 1, 1])
    if i > 0:
        lbl = VIEWS[sec][i - 1][1]
        c1.button(lbl, key="prev", icon=":material/arrow_back:", on_click=nav, args=(sec, keys[i - 1]), width="stretch")
    c2.button(f"Back to {SECTIONS[sec][1]}", key="back", icon=":material/grid_view:", on_click=nav, args=(sec,), width="stretch")
    if i < len(keys) - 1:
        lbl = VIEWS[sec][i + 1][1]
        c3.button(lbl, key="next", icon=":material/arrow_forward:", on_click=nav, args=(sec, keys[i + 1]), width="stretch", type="primary")


# ===========================================================================
# HOME
# ===========================================================================
BANK_NAMES = dict(SYM_TO_NAME)


def sparkline(s: pd.Series, up: bool, w: int = 240, h: int = 52, color: str | None = None) -> str:
    idx = np.linspace(0, len(s) - 1, min(90, len(s))).astype(int)
    v = s.iloc[idx].to_numpy(dtype=float)
    lo, hi = v.min(), v.max()
    y = h - 4 - (v - lo) / (hi - lo if hi > lo else 1) * (h - 8)
    x = np.linspace(0, w, len(v))
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    line = color or (GAIN if up else LOSS)
    return (
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'<polygon points="0,{h} {pts} {w},{h}" fill="{line}" fill-opacity="0.12"/>'
        f'<polyline points="{pts}" fill="none" stroke="{line}" stroke-width="2" '
        f'stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def page_home():
    stats = c_stats(prices, rf)
    bq, bq_src = get_quotes({b: ticker_of(b) for b in BANKS})
    # The price history is refreshed every 6 hours, so this page takes its latest prices from the live quotes
    fresh = bq_src == "live" and source == "Live – Yahoo Finance"
    now_px = {b: float(bq.loc[b, "last"]) if fresh and b in bq.index else float(prices[b].iloc[-1]) for b in BANKS}
    live_px = prices.copy()
    if fresh:
        live_px.loc[pd.Timestamp(bq["date"].max()).normalize(), BANKS] = [now_px[b] for b in BANKS]
    line = live_px / live_px.iloc[0] * 100
    if "NIFTY 50" in BENCH_OPTS:
        n50 = bench["NIFTY 50"].reindex(line.index).ffill().bfill()
        line["NIFTY 50"] = n50 / n50.iloc[0] * 100
    ends = line.ffill().iloc[-1]
    span = "1 year" if years == 1 else f"{years} years"
    lead, tail = ends[BANKS].idxmax(), ends[BANKS].idxmin()

    with st.container(key="bt_hero"):
        st.markdown(
            f'<div class="bh"><div class="bh-top">{prices.index.min():%d %b %Y} to {line.index.max():%d %b %Y}</div>'
            f"<h1>{brand()}</h1><p><b>{APP_TAGLINE}.</b> See how {len(BANKS)} Indian banks performed, how they affect each other, "
            f"and the best way to split your money between them.</p>"
            f'<div class="bh-fig"><b>₹{ends[lead]:,.0f}</b>is what ₹100 in {SYM_TO_NAME.get(lead, lead)} became over {span}. '
            f"No other bank here did better.</div></div>",
            unsafe_allow_html=True,
        )
        st.button("Explore the data", key="home_start", icon=":material/arrow_forward:", on_click=nav, args=("data", "prices"), width="stretch")

    with st.container(key="bt_live"):
        st.fragment(live_market_bar, run_every=LIVE_EVERY if market_status()[0] else 300)()

    cards = ""
    for b in BANKS:
        gain = ends[b] / 100 - 1
        up = gain >= 0
        day = float(bq.loc[b, "pct"]) if b in bq.index else np.nan
        cards += (
            f'<div class="tick" style="--c:{color_map[b]}"><div class="tick-top"><div class="tick-sym">{b}</div>'
            f'<span class="tick-pill {"up" if up else "down"}" title="Return over {span}">{"▲" if up else "▼"} {gain:+.1%}</span></div>'
            f'<div class="tick-name">{BANK_NAMES.get(b, "")}</div><div class="tick-px">₹{now_px[b]:,.2f}</div>'
            + (f'<div class="mk-chg {"pos" if day >= 0 else "neg"}">Today {"▲" if day >= 0 else "▼"} {day:+.2%}</div>' if np.isfinite(day) else "")
            + sparkline(live_px[b], up, color=color_map[b])
            + f'<div class="tick-meta"><span>Volatility <b>{stats.loc[b, "Ann. volatility"]:.0%}</b></span>'
            f'<span>Max DD <b>{stats.loc[b, "Max drawdown"]:.0%}</b></span></div></div>'
        )
    with st.container(key="bt_banks"):
        st.markdown(f'<div class="bk-grid">{cards}</div>', unsafe_allow_html=True)

    with st.container(key="bt_chart"):
        fig = go.Figure()
        for b in line.columns:
            fig.add_trace(go.Scatter(x=line.index, y=line[b], name=b, mode="lines",
                                     line=dict(color=color_map.get(b, INK), width=2.4, dash=None if b in color_map else "dash")))
        fig.update_layout(title=f"What ₹100 became over {span}", hovermode="x unified", yaxis_tickprefix="₹")
        chart(fig, 560)

    po = c_portfolio(prices, rf, 1.0, 2000)
    ms, mix = po["perf"].loc["Max Sharpe"], po["weights"]["Max Sharpe"].clip(lower=0).sort_values(ascending=False)
    held = mix[mix >= 0.005]
    note_ = (f"This split gave the most return for its risk over {span}: Sharpe {ms['Sharpe']:.2f}." if ms["Sharpe"] > 0
             else f"No split beat the {rf:.1%} risk-free rate over {span}. This one came closest.")
    with st.container(key="bt_mix"):
        st.markdown(
            f'<div class="mix"><h3>Best split for the risk</h3>{note_}<div class="mix-bar">'
            + "".join(f'<div style="flex:{x:.4f};background:{color_map[b]}" title="{b} {x:.0%}"></div>' for b, x in held.items())
            + '</div><div class="mix-key">'
            + "".join(f'<div><i class="dot" style="background:{color_map[b]}"></i>{b}<b>{x:.0%}</b></div>' for b, x in held.items())
            + "</div></div>",
            unsafe_allow_html=True,
        )
        st.button("Build your own split", key="home_mix", icon=":material/arrow_forward:", on_click=nav, args=("portfolio", "weights"), width="stretch")

    wild = stats["Ann. volatility"].idxmax()
    notes = [(tail, f"did worst: ₹100 became ₹{ends[tail]:,.0f}."),
             (wild, f"had the biggest swings, with {stats.loc[wild, 'Ann. volatility']:.0%} yearly volatility.")]
    if "NIFTY 50" in ends:
        won = int((ends[BANKS] > ends["NIFTY 50"]).sum())
        notes.append((f"{won} of {len(BANKS)}", f"banks beat NIFTY 50, where ₹100 became ₹{ends['NIFTY 50']:,.0f}."))
    with st.container(key="bt_notes"):
        st.markdown('<div class="note"><h3>Worth noticing</h3>'
                    + "".join(f'<div class="note-row"><b>{a}</b>{t}</div>' for a, t in notes) + "</div>", unsafe_allow_html=True)

    corr = an.daily_returns(prices).corr().values[np.triu_indices(len(BANKS), 1)].mean()
    tiles = [
        ("ml", "Buy, hold or sell? Three machine learning models and three plain checks give one suggestion, with reasons.", "3 ML algorithms"),
        ("portfolio", "The best mix of banks, the efficient frontier and a forecast of what it could be worth.", f"{len(VIEWS['portfolio'])} views"),
        ("ardl", "Does one bank's move affect the others?", f"Average correlation {corr:.2f}"),
        ("algo", "Four trading rules tested against simply holding the shares.", f"{len(an.STRATEGY_DEFAULTS)} strategies on {len(BANKS)} banks"),
        ("market", "Live prices, NIFTY comparison and candlestick charts.", None),
        ("research", "Movers, screener, company figures, news and alerts.", None),
        ("data", "Prices, risk, correlation and downloads.", None),
        ("compare", "Check whether the answers change with the period.", None),
    ]
    for sec_, desc, stat in tiles:
        with st.container(key=f"tile_{sec_}"):
            st.markdown(
                TILE_ART.get(sec_, "")
                + f'<div class="t-top"><span class="sub-ic">{ico(SECTION_ICONS[sec_], 22)}</span><div class="tile-title">{SECTIONS[sec_][1]}</div></div>'
                + f'<div class="tile-desc">{desc}</div>' + (f'<span class="tile-stat">{stat}</span>' if stat else ""),
                unsafe_allow_html=True,
            )
            st.button("Open", key=f"home_{sec_}", icon=":material/arrow_forward:", on_click=nav, args=(sec_,), width="stretch")


# ===========================================================================
# FOLDER LANDING PAGE
# ===========================================================================
# How wide each tile is (out of 12) for a folder with this many views. Each row adds up to 12.
BENTO = {4: (7, 5, 5, 7), 5: (7, 5, 4, 4, 4), 6: (5, 4, 3, 3, 4, 5), 7: (6, 3, 3, 3, 3, 3, 3), 8: (5, 4, 3, 3, 4, 5, 6, 6)}


def page_folder(sec: str):
    _, title, desc = SECTIONS[sec]
    items = VIEWS[sec]
    breadcrumbs(sec)
    st.markdown(
        sec_title(title, SECTION_ICONS.get(sec, "grid"), f'<span class="sec-count">{len(items)} views</span>') + f'<div class="sec-note">{desc}</div>',
        unsafe_allow_html=True,
    )
    widths = BENTO.get(len(items), (4,) * len(items))
    for n_, ((k, l, d), w) in enumerate(zip(items, widths)):
        with st.container(key=f"sub_s{w}_{'lead_' if n_ == 0 else ''}{sec}_{k}"):
            ic = VIEW_ICONS.get(sec, {}).get(k, "grid")
            st.markdown(
                f'<div class="sub-wm">{ico(ic, 190 if w >= 5 else 130, sw=1.2)}</div>'
                f'<div class="sub-top"><span class="sub-ic">{ico(ic, 22)}</span></div>'
                f'<div class="sub-title">{l}</div><div class="sub-desc">{d}</div>',
                unsafe_allow_html=True,
            )
            st.button("Open", key=f"card_{sec}_{k}", icon=":material/arrow_forward:", on_click=nav, args=(sec, k), width="stretch")


# ===========================================================================
# DATA & EDA
# ===========================================================================
def page_data(v: str):
    stats = c_stats(prices, rf)
    rets = an.daily_returns(prices)

    if v == "prices":
        mode = st.radio("Show as", ["Rebased to 100", "Actual price (₹)"], key="p_price_mode", horizontal=True)
        df = prices / prices.iloc[0] * 100 if mode.startswith("Rebased") else prices
        fig = px.line(render_mode="svg", data_frame=df,
            color_discrete_map=color_map,
            title=f"Share prices — {period_label}",
            labels={"value": "Index (start = 100)" if mode.startswith("Rebased") else "₹", "variable": ""},
        )
        if mode.startswith("Rebased") and "NIFTY 50" in BENCH_OPTS:
            if st.toggle("Show NIFTY 50", key="p_show_nifty"):
                n50 = bench["NIFTY 50"].dropna()
                fig.add_trace(
                    go.Scatter(
                        x=n50.index,
                        y=n50 / n50.iloc[0] * 100,
                        name="NIFTY 50",
                        line=dict(color="#0b192c", width=3, dash="dash"),
                    )
                )
        fig.update_layout(hovermode="x unified")
        chart(fig, 470)
        tr = stats["Total return"].sort_values(ascending=False)
        insight(
            "What the chart says",
            [
                f"<b>{tr.index[0]}</b> was the best performer over the {win} window (<b>{tr.iloc[0]:+.1%}</b>); "
                f"<b>{tr.index[-1]}</b> was the weakest ({tr.iloc[-1]:+.1%}).",
                f"₹1 lakh split equally across the {len(BANKS)} banks at the start would be worth about "
                f"<b>{inr(1e5 * (1 + tr.mean()))}</b> now.",
                f"The gap between best and worst is <b>{(tr.iloc[0] - tr.iloc[-1]) * 100:.0f} percentage points</b> — "
                f"even among {BANK_KIND}, stock selection matters.",
            ],
            "The rebased view starts every bank at 100, so you compare growth rather than price levels. "
            "A line at 150 means the stock is up 50% since the start of the window.",
        )

    elif v == "stats":
        st.dataframe(
            style(
                stats,
                pct_cols=["Total return", "CAGR", "Ann. return (mean)", "Ann. volatility", "Max drawdown"],
                num_cols=["Sharpe ratio", "Skewness", "Excess kurtosis"],
                money_cols=["Start price (₹)", "End price (₹)"],
            ),
            width="stretch",
        )
        insight(
            "Key takeaways",
            [
                f"Best risk-adjusted return: <b>{stats['Sharpe ratio'].idxmax()}</b> (Sharpe {stats['Sharpe ratio'].max():.2f}).",
                f"Most volatile: <b>{stats['Ann. volatility'].idxmax()}</b> ({stats['Ann. volatility'].max():.1%} a year); "
                f"least volatile: <b>{stats['Ann. volatility'].idxmin()}</b> ({stats['Ann. volatility'].min():.1%}).",
                f"Deepest fall from peak: <b>{stats['Max drawdown'].idxmin()}</b> ({stats['Max drawdown'].min():.1%}).",
            ],
            f"CAGR is the yearly compounded growth. Sharpe = (return − {rf:.1%} risk-free) ÷ volatility; above 1 is good. "
            "Positive excess kurtosis means more extreme days than a normal distribution would predict.",
        )

    elif v == "corr":
        corr = rets.corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="Teal",
            zmin=0,
            zmax=1,
            title="Correlation of daily returns",
            aspect="auto",
        )
        chart(fig, 460)
        pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().dropna()
        avg = pairs.mean()
        insight(
            "What the correlations tell us",
            [
                f"Average correlation between the banks is <b>{avg:.2f}</b> — "
                + (
                    f"high: these {BANK_KIND} tend to move together."
                    if avg > 0.6
                    else "moderate: there is some diversification benefit."
                    if avg > 0.3
                    else "low: good diversification."
                ),
                f"Most similar pair: <b>{pairs.idxmax()[0]} & {pairs.idxmax()[1]}</b> ({pairs.max():.2f}); "
                f"least similar: <b>{pairs.idxmin()[0]} & {pairs.idxmin()[1]}</b> ({pairs.min():.2f}).",
                "PSU banks share common drivers — RBI rate decisions, government recapitalisation and disinvestment news, "
                "and flows into the Nifty PSU Bank index — which keeps correlations high."
                if BANK_KIND == "PSU banks"
                else "Banks share common drivers such as RBI rate decisions and credit growth. PSU banks also react to "
                "government recapitalisation and disinvestment news, which private banks don't.",
            ],
            "1 means the two stocks always move together, 0 means unrelated. Lower correlation = more diversification.",
        )

    elif v == "dist":
        fig = px.box(
            rets.melt(var_name="Bank", value_name="Daily return"),
            x="Bank",
            y="Daily return",
            color="Bank",
            color_discrete_map=color_map,
            title="Distribution of daily returns",
        )
        fig.update_layout(showlegend=False, yaxis_tickformat=".1%")
        chart(fig, 460)
        worst_bank = rets.min().idxmin()
        best_bank = rets.max().idxmax()
        insight(
            "What the distribution shows",
            [
                f"Worst single day: <b>{worst_bank}</b> fell <b>{rets[worst_bank].min():.1%}</b> on "
                f"{rets[worst_bank].idxmin():%d %b %Y}.",
                f"Best single day: <b>{best_bank}</b> rose <b>{rets[best_bank].max():.1%}</b> on "
                f"{rets[best_bank].idxmax():%d %b %Y}.",
                f"Widest spread of daily moves: <b>{rets.std().idxmax()}</b>. "
                f"Excess kurtosis ranges from {stats['Excess kurtosis'].min():.1f} to {stats['Excess kurtosis'].max():.1f} — "
                "fat tails, so big moves happen more often than a bell curve suggests.",
            ],
            "The box holds the middle 50% of days; the line inside is the median. Dots are unusually big up or down days.",
        )

    elif v == "dd":
        dd = prices.apply(an.drawdown_series)
        fig = px.line(render_mode="svg", data_frame=dd, color_discrete_map=color_map, title="Drawdown from previous peak", labels={"value": "Drawdown", "variable": ""})
        fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 440)
        worst = dd.min().sort_values()
        insight(
            "Biggest falls",
            [
                f"<b>{worst.index[0]}</b> had the deepest drawdown: <b>{worst.iloc[0]:.1%}</b> (bottom on "
                f"{dd[worst.index[0]].idxmin():%d %b %Y}).",
                "Currently below their peak: " + ", ".join(f"<b>{b}</b> {dd[b].iloc[-1]:.1%}" for b in BANKS) + ".",
            ],
            "A drawdown of −30% means the stock was 30% below its highest price so far. It shows the pain an investor "
            "would have felt buying at the top.",
        )

    elif v == "download":
        c1, c2 = st.columns(2)
        for col, (k, df) in zip((c1, c2), data_by_period.items()):
            col.download_button(
                f"Download {k} prices (CSV)",
                df.to_csv().encode(),
                f"psu_bank_prices_{k.replace(' ', '').lower()}.csv",
                "text/csv",
                width="stretch",
                icon=":material/download:",
            )
        st.dataframe(prices.tail(15).sort_index(ascending=False).style.format("₹{:,.2f}"), width="stretch")
        insight(
            "About the data",
            [
                f"{len(prices_all)} trading days of adjusted closing prices for {', '.join(BANKS)}.",
                "Source: Yahoo Finance (NSE). The 1-Year window is the last 12 months of the 5-Year data.",
            ],
        )


# ===========================================================================
# PORTFOLIO OPTIMISATION
# ===========================================================================
def portfolio_panel(custom: np.ndarray, po: dict, ms: pd.Series) -> str:
    """Ring of the chosen mix, next to its score against the optimiser's best portfolio."""
    total = float(custom.sum())
    ok, scale = abs(total - 100.0) < 0.05, max(total, 100.0)
    r_, at, arcs = 80, 0.0, ""
    circ = 2 * np.pi * r_
    for b, x in zip(BANKS, custom):
        part = x / scale * circ
        arcs += (f'<circle cx="100" cy="100" r="{r_}" fill="none" stroke="{color_map[b]}" stroke-width="22" '
                 f'stroke-dasharray="{max(part - 2.5, 0):.2f} {circ:.2f}" stroke-dashoffset="{-at:.2f}"/>')
        at += part
    ring = (
        f'<svg viewBox="0 0 200 200" role="img" aria-label="{total:.0f}% allocated"><g transform="rotate(-90 100 100)">'
        f'<circle cx="100" cy="100" r="{r_}" fill="none" stroke="#21405c" stroke-width="22"/>{arcs}</g>'
        f'<text x="100" y="105" text-anchor="middle" fill="#ffffff" font-size="34" font-weight="800" '
        f'font-family="Plus Jakarta Sans, sans-serif">{total:.4g}%</text>'
        '<text x="100" y="126" text-anchor="middle" fill="#a9bccb" font-size="13" font-family="Inter, sans-serif">allocated</text></svg>'
    )
    key = "".join(f'<div><i class="dot" style="background:{color_map[b]}"></i>{b}<b>{x:.4g}%</b></div>' for b, x in zip(BANKS, custom))
    mix = f'<div class="byo-mix">{ring}<div class="byo-key">{key}</div></div>'
    if not ok:
        gap = 100 - total
        todo = f"Add {gap:.4g}% more to see your score." if gap > 0 else f"Take off {-gap:.4g}% to see your score."
        return (f'<div class="byo">{mix}<div class="byo-score"><div class="byo-h">{todo}</div>'
                '<div class="byo-row"><div class="byo-lbl"><span>Your expected return, volatility and Sharpe ratio appear here '
                "once the percentages add up to 100%.</span></div></div></div></div>")
    w = custom / total
    mu = po["mu"].reindex(BANKS).to_numpy(dtype=float)
    cov = po["cov"].loc[BANKS, BANKS].to_numpy(dtype=float)
    ret, vol = float(w @ mu), float(np.sqrt(max(0.0, w @ cov @ w)))
    shp = (ret - rf) / vol if vol > 0 else np.nan
    diff = ms["Sharpe"] - shp
    if not np.isfinite(diff):
        head = "Here is how your portfolio scores."
    elif diff > 0.005:
        head = f"Your mix is {diff:.2f} short of the best Sharpe ratio."
    else:
        head = "Your mix matches the best Sharpe ratio."

    def row(name, hint, you, best, fmt):
        top = max(abs(you), abs(best), 1e-9)
        bar = lambda cls, who, x: (f'<div class="byo-bar {cls}"><span>{who}</span><div><u style="width:{max(x, 0) / top * 100:.1f}%"></u></div>'
                                   f"<em>{format(x, fmt) if np.isfinite(x) else '–'}</em></div>")
        return (f'<div class="byo-row"><div class="byo-lbl"><b>{name}</b><span>{hint}</span></div>'
                + bar("byo-you", "Yours", you if np.isfinite(you) else 0.0) + bar("byo-max", "Max Sharpe", best) + "</div>")

    return (
        f'<div class="byo">{mix}<div class="byo-score"><div class="byo-h">{head}</div>'
        + row("Expected return", "per year, higher is better", ret, float(ms["Exp. return"]), ".2%")
        + row("Volatility", "per year, lower is calmer", vol, float(ms["Volatility"]), ".2%")
        + row("Sharpe ratio", "return per unit of risk", shp, float(ms["Sharpe"]), ".2f")
        + "</div></div>"
    )


def best_sharpe_check(mu: np.ndarray, cov: np.ndarray, cap: float) -> float:
    """Highest Sharpe ratio, solved a second way: as a convex problem with a single answer (no starting-point luck)."""
    from scipy.optimize import minimize
    n, ex = len(mu), mu - rf
    if ex.max() <= 0:
        return np.nan
    y0 = np.full(n, 1 / n)
    y0 = y0 / (ex @ y0) if ex @ y0 > 1e-6 else np.eye(n)[ex.argmax()] / ex.max()
    cons = [{"type": "eq", "fun": lambda y: ex @ y - 1, "jac": lambda y: ex},
            {"type": "ineq", "fun": lambda y: cap * y.sum() - y, "jac": lambda y: cap * np.ones((n, n)) - np.eye(n)}]
    res = minimize(lambda y: y @ cov @ y, y0, jac=lambda y: 2 * cov @ y, method="SLSQP", bounds=[(0, None)] * n,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    return 1 / np.sqrt(res.fun) if res.success and res.fun > 0 else np.nan


def frontier_checks(po: dict, cap: float, fr: pd.DataFrame) -> list:
    """(passed, title, detail) rows that re-test the optimiser's answer."""
    W, perf, sims, out = po["weights"], po["perf"], po["sims"], []
    mu, cov = po["mu"].reindex(W.index).to_numpy(float), po["cov"].loc[W.index, W.index].to_numpy(float)
    opt = W[["Max Sharpe", "Min Variance"]]
    out.append((bool((abs(opt.sum() - 1) < 0.001).all() and (opt.min() > -0.001).all() and (opt.max() < cap + 0.001).all()),
                "The weights are valid.", f"Each portfolio adds up to 100%, with no bank below 0% or above your {cap:.0%} cap."))
    gap = 0.0
    for c in opt:
        w = opt[c].to_numpy(float)
        ret, vol = w @ mu, np.sqrt(w @ cov @ w)
        gap = max(gap, abs(ret - perf.loc[c, "Exp. return"]), abs(vol - perf.loc[c, "Volatility"]),
                  abs((ret - rf) / vol - perf.loc[c, "Sharpe"]))
    out.append((gap < 0.005, "The arithmetic is right.", "Return, volatility and Sharpe match when recalculated from the weights, μ and Σ."))
    allowed = sims
    if cap >= 0.999 and len(allowed):
        ok = allowed["Sharpe"].max() <= perf.loc["Max Sharpe", "Sharpe"] + 0.002 and \
            allowed["Volatility"].min() >= perf.loc["Min Variance", "Volatility"] - 0.0005
        out.append((bool(ok), "No random portfolio beats it.",
                    f"Of {len(allowed):,} random splits, the best Sharpe is {allowed['Sharpe'].max():.3f} against "
                    f"{perf.loc['Max Sharpe', 'Sharpe']:.3f} for Max Sharpe."))
    try:
        ref = best_sharpe_check(mu, cov, cap)
    except Exception:
        ref = np.nan
    if np.isfinite(ref):
        out.append((abs(ref - perf.loc["Max Sharpe", "Sharpe"]) < 0.005, "A second method gives the same answer.",
                    f"Solving it again a different way gives a best Sharpe of {ref:.3f}; the app found {perf.loc['Max Sharpe', 'Sharpe']:.3f}."))
    if len(fr) > 2:
        x = float(np.interp(perf.loc["Max Sharpe", "Exp. return"], fr["Return"], fr["Volatility"]))
        if fr["Return"].min() <= perf.loc["Max Sharpe", "Exp. return"] <= fr["Return"].max() + 1e-6:
            out.append((abs(x - perf.loc["Max Sharpe", "Volatility"]) < 0.005, "The star sits on the curve.",
                        f"At the same return, the curve is at {x:.2%} risk and Max Sharpe is at {perf.loc['Max Sharpe', 'Volatility']:.2%}."))
    return out


def page_portfolio(v: str):
    with st.expander("⚙️ Portfolio settings"):
        c1, c2 = st.columns(2)
        c1.slider(
            "Maximum weight per bank",
            MIN_CAP,
            1.0,
            step=0.05,
            key="p_maxw",
            help="Cap concentration, e.g. 0.40 means no bank above 40%.",
        )
        c2.select_slider("Random portfolios to simulate", [1000, 2500, 5000, 10000], key="p_nsims")
    po = c_portfolio(prices, rf, st.session_state.p_maxw, st.session_state.p_nsims)
    perf, W = po["perf"], po["weights"]
    ms, mv, ew = perf.loc["Max Sharpe"], perf.loc["Min Variance"], perf.loc["Equal Weight"]

    if v == "frontier":
        sims, fr = po["sims"], po["frontier"]
        # Only the part from the lowest-risk point upwards is efficient: below it, the same risk can earn more
        fr = fr[fr["Return"] >= mv["Exp. return"] - 1e-6].sort_values("Return") if len(fr) else fr
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sims["Volatility"],
                y=sims["Return"],
                mode="markers",
                name="Random portfolios",
                marker=dict(
                    size=4,
                    color=sims["Sharpe"],
                    colorscale="Teal",
                    opacity=0.6,
                    showscale=True,
                    colorbar=dict(title="Sharpe ratio", thickness=14),
                ),
            )
        )
        if len(fr):
            fig.add_trace(
                go.Scatter(
                    x=fr["Volatility"],
                    y=fr["Return"],
                    mode="lines",
                    name="Efficient frontier",
                    line=dict(color="#0b192c", width=3),
                )
            )
        for name, sym in [("Max Sharpe", "star"), ("Min Variance", "diamond"), ("Equal Weight", "circle")]:
            fig.add_trace(
                go.Scatter(
                    x=[perf.loc[name, "Volatility"]],
                    y=[perf.loc[name, "Exp. return"]],
                    mode="markers",
                    name=name,
                    marker=dict(size=18, symbol=sym, color=INK, line=dict(color="white", width=1.5)),
                )
            )
        for b in BANKS:
            fig.add_trace(
                go.Scatter(
                    x=[np.sqrt(po["cov"].loc[b, b])],
                    y=[po["mu"][b]],
                    mode="markers+text",
                    text=[b],
                    textposition="top center",
                    showlegend=False,
                    marker=dict(size=11, color=color_map[b]),
                )
            )
        fig.update_layout(
            title=f"Efficient frontier — {period_label}",
            xaxis_title="Annual volatility (risk)",
            yaxis_title="Expected annual return",
            xaxis_tickformat=".0%",
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", y=-0.18),
        )
        chart(fig, 540)
        single_min_vol = float(np.sqrt(np.diag(po["cov"])).min())
        guide = [
            ("Each dot", f"One possible way to split your money across the {len(BANKS)} banks. We tried {len(sims):,} random splits."),
            ("Left → right", "Risk (annual volatility): how much the portfolio's value swings in a year. Further right = a bumpier ride."),
            ("Bottom → top", "Expected return per year, based on the past."),
            ("Dot colour", "The Sharpe ratio of that split: return earned per unit of risk. Darker teal = a better deal."),
            ("Black curve", "The efficient frontier: the highest return you can get for each level of risk."),
            ("Coloured dots", "Each bank on its own (100% in one bank)."),
        ]
        st.markdown(
            '<div class="guide"><div class="gt">How to read this chart</div>'
            + "".join(f'<div class="guide-row"><span class="guide-key">{k}</span><span>{t}</span></div>' for k, t in guide)
            + f'<div class="formula"><b class="f">Sharpe ratio = (Expected return − Risk-free rate) ÷ Volatility</b><br>'
            f'Example, Max Sharpe: ({ms["Exp. return"]:.1%} − {rf:.1%}) ÷ {ms["Volatility"]:.1%} = '
            f'<b>{ms["Sharpe"]:.2f}</b>.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="guide"><div class="gt">Is this frontier correct? Checks on the data you are looking at</div>'
            + "".join(
                f'<div class="chk"><i class="{"pos" if ok else "neg"}">{"✓" if ok else "✗"}</i><span><b>{t}</b> {d}</span></div>'
                for ok, t, d in frontier_checks(po, st.session_state.p_maxw, fr)
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        beat = (sims["Sharpe"] < ms["Sharpe"]).mean() if len(sims) else np.nan
        mv_note = (
            f"That is lower than even the calmest single bank ({single_min_vol:.1%}), because the banks don't "
            "always move together, so some ups and downs cancel out."
            if mv["Volatility"] <= single_min_vol + 1e-4
            else "Spreading money across banks reduces risk because they don't always move together."
        )
        insight(
            "What the frontier tells us",
            [
                f"<b>Best balance of risk and reward: Max Sharpe (★).</b> It expects about <b>{ms['Exp. return']:.1%}</b> "
                f"a year with <b>{ms['Volatility']:.1%}</b> volatility. Its Sharpe ratio of <b>{ms['Sharpe']:.2f}</b> is "
                f"higher than {beat:.0%} of the {len(sims):,} random portfolios.",
                f"<b>Lowest risk: Min Variance (◆)</b> at <b>{mv['Volatility']:.1%}</b> volatility, with expected return "
                f"{mv['Exp. return']:.1%}. {mv_note}",
                f"<b>Equal split, {100 / len(BANKS):.3g}% each (●)</b>: Sharpe <b>{ew['Sharpe']:.2f}</b> vs {ms['Sharpe']:.2f}.",
            ],
            "Pick the point on the black curve that matches how much risk you can live with.",
        )

    elif v == "weights":
        fig = make_subplots(rows=1, cols=3, specs=[[{"type": "domain"}] * 3], horizontal_spacing=0.04)
        for i, col in enumerate(W.columns, start=1):
            vals = W[col].clip(lower=0).round(4)
            txt = [f"<b>{b}</b><br>{x:.0%}" if x >= 0.04 else "" for b, x in vals.items()]
            fig.add_trace(
                go.Pie(
                    labels=W.index,
                    values=vals,
                    hole=0.56,
                    sort=False,
                    direction="clockwise",
                    marker=dict(colors=[color_map[b] for b in W.index], line=dict(color="#ffffff", width=2)),
                    text=txt,
                    textinfo="text",
                    textposition="inside",
                    insidetextorientation="horizontal",
                    textfont=dict(color="#ffffff", size=13, family="Inter, sans-serif"),
                    hovertemplate="<b>%{label}</b>: %{percent}<extra></extra>",
                    name=col,
                ),
                1,
                i,
            )
        fig.update_layout(title="Portfolio weights", showlegend=True, legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.06))
        for tr in fig.data:
            fig.add_annotation(
                x=sum(tr.domain.x) / 2,
                y=sum(tr.domain.y) / 2,
                xref="paper",
                yref="paper",
                text=f"<b>{tr.name.replace(' ', '<br>')}</b>",
                showarrow=False,
                font=dict(size=15, color="#0b192c", family="Plus Jakarta Sans, sans-serif"),
            )
        chart(fig, 430)
        st.markdown(
            '<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Bank</th>'
            + "".join(f"<th>{c}</th>" for c in W.columns)
            + "</tr></thead><tbody>"
            + "".join(
                f'<tr><th><span class="dot" style="background:{color_map[b]}"></span>{b}</th>'
                + "".join(f"<td>{W.loc[b, c]:.2%}</td>" for c in W.columns)
                + "</tr>"
                for b in W.index
            )
            + "</tbody></table></div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="sec-title2">Build your own portfolio</div>'
            '<div class="sec-note">Choose how much goes into each bank. Once it adds up to 100%, '
            'your mix is scored against the optimiser\'s best portfolio.</div>',
            unsafe_allow_html=True,
        )
        vals = []
        for i_, (c, b) in enumerate(zip(card_columns(len(BANKS), gap="small"), BANKS)):
            with c.container(key=f"cw_{i_}"):
                st.markdown(f'<div class="cw-top" style="--c:{color_map[b]}">{b}<i></i></div>', unsafe_allow_html=True)
                x = st.number_input(f"{b} (%)", 0.0, 100.0, step=1.0, key=f"p_cw_{b}", label_visibility="collapsed")
                st.markdown(f'<div class="cw-amt"><b>{inr(1000 * x)}</b> of every ₹1 lakh</div>', unsafe_allow_html=True)
                vals.append(x)
        custom = np.array(vals, dtype=float)
        st.markdown(portfolio_panel(custom, po, ms), unsafe_allow_html=True)
        wms = W["Max Sharpe"].sort_values(ascending=False)
        held = [b for b in BANKS if W.loc[b, "Max Sharpe"] >= 0.01]
        zero = [b for b in BANKS if W.loc[b, "Max Sharpe"] < 0.01]
        mvw = W["Min Variance"].sort_values(ascending=False)
        lakh = lambda w_: ", ".join(f"<b>{b}</b> {inr(1e5 * x)}" for b, x in w_.items() if x >= 0.005)
        if len(held) == 1:
            ms_line = (
                f"<b>Max Sharpe puts all its money in {held[0]}.</b> Set a cap such as 40% under "
                f"⚙️ Portfolio settings → Maximum weight per bank to force diversification."
            )
        else:
            ms_line = f"<b>Max Sharpe</b> spreads ₹1 lakh as: {lakh(wms)}" + (f", and leaves out {', '.join(zero)}." if zero else ".")
        insight(
            "How the money is allocated",
            [
                ms_line,
                f"<b>Min Variance</b> splits ₹1 lakh as: {lakh(mvw)}.",
                f"<b>Equal Weight</b> puts {inr(1e5 / len(BANKS))} in each bank.",
            ],
            "Each donut shows how every ₹100 is divided between the banks.",
        )

    elif v == "scorecard":
        st.markdown(
            '<div class="pf-grid">'
            + "".join(pf_card(n, perf.loc[n, "Exp. return"], perf.loc[n, "Volatility"], perf.loc[n, "Sharpe"]) for n in perf.index)
            + "</div>",
            unsafe_allow_html=True,
        )
        long = perf[["Exp. return", "Volatility"]].reset_index().melt(id_vars="Portfolio", var_name="Measure")
        fig = px.bar(
            long,
            x="Portfolio",
            y="value",
            color="Measure",
            barmode="group",
            text_auto=".1%",
            title="Return vs risk",
            color_discrete_sequence=[TEAL, INDIGO],
        )
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title="")
        chart(fig, 380)
        insight(
            "Which portfolio wins?",
            [
                f"Highest Sharpe: <b>{perf['Sharpe'].idxmax()}</b> ({perf['Sharpe'].max():.2f}).",
                f"Going from Min Variance to Max Sharpe adds <b>{(ms['Exp. return'] - mv['Exp. return']) * 100:+.1f} pp</b> "
                f"of return for <b>{(ms['Volatility'] - mv['Volatility']) * 100:+.1f} pp</b> of extra risk.",
            ],
            "Expected return and volatility are annualised from daily data.",
        )

    elif v == "growth":
        g = po["growth"].copy()
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(g.index).ffill()
            g["NIFTY 50"] = n50 / bench["NIFTY 50"].dropna().iloc[0]
        init("p_gr_amt", 100000)
        st.number_input("Amount invested (₹)", 1000, 100_000_000, step=10_000, key="p_gr_amt",
                        help="Change this to see what your own amount would have become.")
        amt = float(st.session_state.p_gr_amt)
        g = g.dropna()
        yrs = max((g.index[-1] - g.index[0]).days / 365.25, 0.01)
        fin = g.iloc[-1].sort_values(ascending=False)
        cagr = fin ** (1 / yrs) - 1
        dips = g.apply(an.drawdown_series)
        cols_ = {"Max Sharpe": TEAL, "Min Variance": INDIGO, "Equal Weight": AMBER, "NIFTY 50": INK}
        st.markdown(
            f'<div class="sec-title2">{inr(amt)} invested on {g.index[0]:%d %b %Y} became</div>'
            '<div class="gr-grid">'
            + "".join(
                f'<div class="gr-card" style="--c:{cols_.get(k, MUTED)}"><div class="gr-name">{k}'
                f'{"<span class=gr-win>Highest</span>" if k == fin.index[0] else ""}</div>'
                f'<div class="gr-val">{inr(amt * x)}</div>'
                f'<div class="gr-prof {"pos" if x >= 1 else "neg"}">{"Profit" if x >= 1 else "Loss"} of {inr(amt * abs(x - 1))} ({x - 1:+.0%})</div>'
                f'<div class="gr-row"><span>Growth per year</span><b>{cagr[k]:+.1%}</b></div>'
                f'<div class="gr-row"><span>Worst fall on the way</span><b>{dips[k].min():.0%}</b></div></div>'
                for k, x in fin.items()
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        fig = go.Figure()
        for k in g.columns:
            fig.add_trace(go.Scatter(x=g.index, y=g[k] * amt, name=k, mode="lines",
                                     line=dict(color=cols_.get(k, MUTED), width=2.4, dash="dash" if k == "NIFTY 50" else None)))
        fig.update_layout(title=f"How {inr(amt)} moved day by day", hovermode="x unified", yaxis_tickprefix="₹", yaxis_tickformat=",.0f")
        chart(fig, 460)

        by_year = g.groupby(g.index.year).last()
        yearly = by_year.div(by_year.shift().fillna(g.iloc[0]))-1
        ends = [f"{y}" if y != g.index[-1].year else f"{g.index[-1]:%d %b %Y}" for y in by_year.index]
        c1, c2 = st.columns([1, 1], gap="medium")
        with c1:
            bars = go.Figure()
            for k in yearly.columns:
                bars.add_trace(go.Bar(x=[str(y) for y in yearly.index], y=yearly[k], name=k, marker_color=cols_.get(k, MUTED)))
            bars.update_layout(title="Gain or loss in each year", barmode="group", yaxis_tickformat=".0%",
                               legend=dict(orientation="h", y=-0.12))
            bars.update_xaxes(type="category")
            chart(bars, 400)
        c2.markdown(
            '<div class="input-heading" style="font-size:1.1rem">What it was worth at each year end</div>'
            '<div class="matrix-wrap"><table class="matrix"><thead><tr><th></th>'
            + "".join(f"<th>{k}</th>" for k in by_year.columns) + "</tr></thead><tbody>"
            + "".join(f"<tr><th>{lab}</th>" + "".join(f"<td>{inr(amt * x)}</td>" for x in row) + "</tr>"
                      for lab, row in zip(ends, by_year.to_numpy(float)))
            + "</tbody></table></div>",
            unsafe_allow_html=True,
        )
        safe = amt * (1 + rf) ** yrs
        top = fin.index[0]
        low = dips[top].idxmin()
        insight(
            "What this tells you",
            [
                f"<b>{top}</b> grew the most: every ₹1 became <b>₹{fin.iloc[0]:.2f}</b>, which is <b>{cagr[top]:.1%} a year</b>.",
                f"A risk-free {rf:.1%} a year would have turned {inr(amt)} into <b>{inr(safe)}</b>. "
                + (f"<b>{', '.join(k for k in fin.index if amt * fin[k] > safe)}</b> did better than that."
                   if (amt * fin > safe).any() else "None of the portfolios beat that."),
                f"It wasn't a smooth ride: {top} was down <b>{dips[top].min():.0%}</b> from its peak on {low:%d %b %Y}. "
                f"An investor who sold then would have locked in that fall.",
                "Max Sharpe and Min Variance were chosen using this same period, so they had the benefit of hindsight. "
                "Equal Weight and NIFTY 50 are the fairer guides to what someone could have earned.",
            ],
            "Growth per year is the steady yearly rate that gives the same final amount. Worst fall is the biggest drop from a previous high.",
        )

    elif v == "forecast":
        st.markdown(
            '<div class="sec-note">A Monte Carlo simulation: 5,000 possible futures are generated from the '
            "portfolio's own historical daily returns, and the spread of outcomes is shown as a fan.</div>",
            unsafe_allow_html=True,
        )
        HORIZONS = {"3 months": 63, "6 months": 126, "1 year": 252, "2 years": 504}
        opts = list(W.columns)
        custom_w = np.array([st.session_state[f"p_cw_{b}"] for b in BANKS], dtype=float)
        if abs(custom_w.sum() - 100) < 0.05:
            opts.append("Your portfolio")
        if st.session_state.p_fc_port not in opts:
            st.session_state.p_fc_port = "Max Sharpe"
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Portfolio", opts, key="p_fc_port")
        c2.select_slider("Forecast horizon", list(HORIZONS), key="p_fc_h")
        c3.number_input("Amount invested (₹)", 10_000, 10_000_000, step=10_000, key="p_fc_amt")
        c1, c2 = st.columns(2)
        c1.radio("Simulation method", ["Bootstrap (historical days)", "Normal (GBM)"], key="p_fc_method", horizontal=True)
        c2.radio("Return assumption", ["Historical average", "Conservative (risk-free)"], key="p_fc_drift", horizontal=True)

        name = st.session_state.p_fc_port
        wts = custom_w / custom_w.sum() if name == "Your portfolio" else W[name].reindex(BANKS).to_numpy(dtype=float)
        h = HORIZONS[st.session_state.p_fc_h]
        amt = float(st.session_state.p_fc_amt)
        method = "bootstrap" if st.session_state.p_fc_method.startswith("Bootstrap") else "normal"
        drift = "riskfree" if st.session_state.p_fc_drift.startswith("Conservative") else "historical"
        fc_res = c_forecast(prices, tuple(np.round(wts, 6)), h, method, drift, rf)

        hist = (1 + prices.pct_change().dropna() @ wts).cumprod()
        hist = hist.iloc[-min(len(hist), h) :]
        hist = hist / hist.iloc[-1] * amt
        fdates = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=h)
        b = fc_res["bands"] * amt
        x0 = [prices.index[-1]] + list(fdates)
        band = lambda col: [amt] + list(b[col])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Past (rebased to today)", line=dict(color="#64748b", width=2)))
        fig.add_trace(go.Scatter(x=x0, y=band("p95"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=x0, y=band("p5"), fill="tonexty", fillcolor="rgba(14, 148, 148, 0.14)",
                line=dict(width=0), name="90% range (5th–95th)",
            )
        )
        fig.add_trace(go.Scatter(x=x0, y=band("p75"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=x0, y=band("p25"), fill="tonexty", fillcolor="rgba(14, 148, 148, 0.28)",
                line=dict(width=0), name="50% range (25th–75th)",
            )
        )
        fig.add_trace(go.Scatter(x=x0, y=band("p50"), name="Median path", line=dict(color=TEAL, width=3)))
        fig.add_hline(y=amt, line_dash="dot", line_color="#94a3b8")
        fig.add_vline(x=prices.index[-1], line_dash="dot", line_color="#94a3b8")
        fig.update_layout(
            title=f"{name}: {inr(amt)} over the next {st.session_state.p_fc_h}",
            yaxis_title="Portfolio value (₹)",
            hovermode="x unified",
            legend=dict(orientation="h", y=-0.15),
        )
        chart(fig, 500)
        end_ = b.iloc[-1]
        explain(
            "Forecast graph: what it is and how to read it",
            [
                "This is a <b>fan chart</b> from a <b>Monte Carlo simulation</b>. Nobody knows the future price, so the computer "
                "plays out <b>5,000 possible futures</b> and the chart shows how widely they spread.",
                "Left of the vertical line is what really happened. Right of it is simulated. The fan gets wider because "
                "uncertainty builds up with every extra day.",
            ],
            [
                ("One simulated day", ("Pick one past trading day at random and apply its return."
                                       if method == "bootstrap" else "Draw a random return from a bell curve with the portfolio's average and volatility.")
                 + f" Example: {inr(amt)} × (1 + 1.2%) = <b>{inr(amt * 1.012)}</b>"),
                ("One simulated path", f"Repeat that for {h} trading days, each day building on the last. Example, second day −0.8%: "
                                       f"{inr(amt * 1.012)} × (1 − 0.8%) = <b>{inr(amt * 1.012 * 0.992)}</b>"),
                ("The fan", "Do 5,000 paths. On each date, sort the 5,000 values from low to high and mark the 5th, 25th, 50th, 75th and 95th percentiles."),
                ("Median on the last day", f"{inr(end_['p50'])} ÷ {inr(amt)} − 1 = <b>{end_['p50'] / amt - 1:+.1%}</b>"),
            ],
            [
                (key_line("#64748b"), "Grey line", f"the portfolio's real past, scaled so that today equals {inr(amt)}."),
                (key_line("#94a3b8", "dotted"), "Dotted lines", f"the vertical one is today. The horizontal one is your {inr(amt)}; below it you have lost money."),
                (key_line(TEAL), "Teal line", f"the median. Half the futures end above {inr(end_['p50'])}, half below."),
                (key_box("rgba(14,148,148,0.40)"), "Dark band", f"the middle half of all futures: {inr(end_['p25'])} to {inr(end_['p75'])} at the end."),
                (key_box("rgba(14,148,148,0.16)"), "Light band", f"9 out of 10 futures: {inr(end_['p5'])} to {inr(end_['p95'])}. 1 in 20 ends below it and 1 in 20 above it."),
            ],
            ("The forecast assumes that future days will behave like past days. If the past few years were unusually good, the teal line "
             "will look too hopeful. Choose <b>Conservative (risk-free)</b> above to see the fan without that assumption.")
            if drift == "historical" else
            "This run assumes the portfolio only earns the risk-free rate on average, so the slope of the teal line is deliberately modest.",
        )

        med, p5, p95 = (fc_res[k] * amt for k in ("median", "p5", "p95"))
        pl = fc_res["prob_loss"]
        cards = [
            ("Median outcome", inr(med), f"{med / amt - 1:+.1%}", "pos" if med >= amt else "neg", True),
            ("Bad case (5%)", inr(p5), f"{p5 / amt - 1:+.1%} · 1 in 20 chance of worse", "neg" if p5 < amt else "pos", False),
            ("Good case (95%)", inr(p95), f"{p95 / amt - 1:+.1%} · 1 in 20 chance of better", "pos", False),
            ("Chance of a loss", f"{pl:.0%}", f"value below {inr(amt)} at the end", "neg" if pl > 0.5 else "navy", False),
        ]
        st.markdown(
            '<div class="fc-grid">'
            + "".join(
                f'<div class="fc-card{" hl" if hl else ""}"><div class="fc-lbl">{l}</div>'
                f'<div class="fc-val {cls}">{val}</div><div class="fc-sub">{sub}</div></div>'
                for l, val, sub, cls, hl in cards
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns([3, 2])
        with c1:
            hf = go.Figure(
                go.Histogram(x=fc_res["terminal"] * amt, nbinsx=60, marker_color=TEAL, opacity=0.85, name="Simulated end values")
            )
            hf.add_vline(x=p5, line_dash="dash", line_color="#dc2626")
            hf.add_annotation(x=p5, y=1, yref="paper", yanchor="bottom", xanchor="right", text="Bad case", showarrow=False, font=dict(size=12, color="#b91c1c"))
            hf.add_annotation(x=med, y=1, yref="paper", yanchor="bottom", xanchor="left", text="Median", showarrow=False, font=dict(size=12, color="#3a489f"))
            hf.add_vline(x=amt, line_dash="dot", line_color="#64748b")
            hf.add_vline(x=med, line_dash="solid", line_color=INDIGO)
            hf.update_layout(title="Distribution of ending values", xaxis_title="₹", yaxis_title="Number of paths", showlegend=False)
            chart(hf, 360)
        with c2:
            rows = ""
            for pn in W.columns:
                r_ = c_forecast(prices, tuple(np.round(W[pn].reindex(BANKS).to_numpy(dtype=float), 6)), h, method, drift, rf)
                rows += (
                    f"<tr><th>{pn}</th><td>{inr(r_['median'] * amt)}</td><td>{inr(r_['p5'] * amt)}</td>"
                    f"<td>{r_['prob_loss']:.0%}</td></tr>"
                )
            st.markdown(
                '<div class="input-heading" style="font-size:1.1rem">All portfolios, same settings</div>'
                '<div class="matrix-wrap"><table class="matrix"><thead><tr><th></th><th>Median</th>'
                f'<th>Bad case</th><th>P(loss)</th></tr></thead><tbody>{rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )

        ends = np.asarray(fc_res["terminal"], dtype=float) * amt
        n_all, n_low, n_loss = len(ends), int((ends < p5).sum()), int((ends < amt).sum())
        near = int(((ends >= amt) & (ends < amt * 1.1)).sum())
        explain(
            "Distribution of ending values: what it is and how to read it",
            [
                "This is a <b>histogram</b>. It takes only the <b>last day</b> of the forecast graph and counts where the "
                f"{n_all:,} simulated paths finished.",
                "Left to right is the final value of your money. The height of a bar is how many paths finished in that range, "
                "so <b>taller means more likely</b>.",
                f"The average ending value is {inr(ends.mean())} and the median is {inr(med)}."
                + (" The average is higher because of the long tail on the right: a few paths do extremely well, "
                   "while on the downside you cannot lose more than you put in." if ends.mean() > med else ""),
            ],
            [
                ("Reading a range", f"{near:,} of {n_all:,} paths finished between {inr(amt)} and {inr(amt * 1.1)}: {near:,} ÷ {n_all:,} = <b>{near / n_all:.1%}</b>"),
                ("Chance of a loss", f"{n_loss:,} paths finished below {inr(amt)}: {n_loss:,} ÷ {n_all:,} = <b>{n_loss / n_all:.1%}</b>"),
                ("Bad case (5th percentile)", f"Sort all endings from low to high; 5% of {n_all:,} = {n_low:,} paths finish below <b>{inr(p5)}</b>"),
                ("Value at Risk (95%)", f"{inr(amt)} − {inr(p5)} = <b>{inr(amt - p5)}</b>" if p5 < amt
                 else "Even the bad case is above what you invested, so it is <b>zero</b>"),
            ],
            [
                (key_box(TEAL), "Teal bars", "number of simulated paths that finished in that range."),
                (key_line("#dc2626", "dashed"), "Red dashed line", f"the bad case, {inr(p5)}. Only 1 path in 20 finishes to the left of it."),
                (key_line("#64748b", "dotted"), "Grey dotted line", f"your {inr(amt)}. Bars to the left are losses, bars to the right are gains."),
                (key_line(INDIGO), "Blue line", f"the median, {inr(med)}. Half the paths finish on each side."),
            ],
        )

        var_amt = amt - p5
        insight(
            "What the forecast says",
            [
                f"Investing <b>{inr(amt)}</b> in <b>{name}</b>, the median outcome after {st.session_state.p_fc_h} is <b>{inr(med)}</b>.",
                f"95% Value-at-Risk: <b>{inr(max(var_amt, 0))}</b> (bad case <b>{inr(p5)}</b>).",
                f"Chance of ending below initial investment: <b>{pl:.0%}</b>.",
            ],
            "The dark band holds the middle 50% of simulated outcomes, the light band 90%.",
        )

    elif v == "inputs":
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            st.markdown('<div class="input-heading">Expected annual return (μ)</div>', unsafe_allow_html=True)
            rows = "".join(f'<div class="return-row"><span>{bank}</span><strong>{val:.2%}</strong></div>' for bank, val in po["mu"].items())
            st.markdown(f'<div class="return-panel">{rows}</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="input-heading">Annualised covariance matrix (Σ)</div>', unsafe_allow_html=True)
            cov = po["cov"]
            headers = "".join(f"<th>{bank}</th>" for bank in cov.columns)
            rows = "".join(
                "<tr><th>"
                + str(bank)
                + "</th>"
                + "".join(f'<td class="{"diag" if i == j else ""}">{cov.iloc[i, j]:.4f}</td>' for j in range(len(cov.columns)))
                + "</tr>"
                for i, bank in enumerate(cov.index)
            )
            st.markdown(
                f'<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Σ</th>{headers}</tr></thead><tbody>{rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )
        insight(
            "Where the numbers come from",
            [
                "<b>μ (expected annual return)</b> = average daily return × 252 trading days.",
                "<b>Σ (covariance matrix)</b> shows individual variance on the shaded diagonal and co-movement off-diagonal.",
            ],
            "Everything on the portfolio pages is computed directly from μ and Σ.",
        )


# ===========================================================================
# ARDL
# ===========================================================================
# ---------------------------------------------------------------------------
# DISTRIBUTED LAG TEST — the Group 8 method: daily prices, two lags, restricted vs unrestricted
# ---------------------------------------------------------------------------
# Figures exactly as submitted in the group report, December 2026 (base bank: Central Bank of India).
# (observations, F, p, SSE restricted, SSE unrestricted, R², λ, λ/(1-λ), weighted mean lag)
LAG_REPORT = {
    ("UCOBANK", "1 Year"): (245, 0.132, 0.8763, 88.81, 88.72, 0.947, -1.0038, -0.501, 265.285),
    ("IOB", "1 Year"): (245, 0.557, 0.5739, 88.81, 88.40, 0.947, -0.3825, -0.277, 0.380),
    ("CANBK", "5 Years"): (1234, 0.822, 0.4398, 1499.50, 1497.50, 0.993, -1.0136, -0.503, 75.421),
    ("IOB", "5 Years"): (1234, 4.930, 0.0074, 1499.50, 1487.57, 0.993, -1.5414, -0.607, 3.847),
    ("UCOBANK", "5 Years"): (1234, 0.374, 0.6883, 1499.50, 1498.59, 0.993, -0.9439, -0.486, -15.817),
}


def lag_regression(y, own, other) -> dict:
    """Fit both models by least squares and compare them with a joint F-test.

    own and other are lists of lagged columns. H0: every coefficient on `other` is zero."""
    from scipy import stats as sps
    y, own, other = np.asarray(y, float), np.column_stack(own), np.column_stack(other)
    n, q = len(y), other.shape[1]
    Xr = np.column_stack([np.ones(n), own])
    Xu = np.column_stack([Xr, other])

    def ols(X):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        return b, e, float(e @ e)

    br, er, sse_r = ols(Xr)
    bu, eu, sse_u = ols(Xu)
    df2 = n - Xu.shape[1]
    F = ((sse_r - sse_u) / q) / (sse_u / df2)
    # solve through QR: price levels are close to collinear, and this keeps the standard errors accurate
    Ri = np.linalg.inv(np.linalg.qr(Xu)[1])
    se = np.sqrt(sse_u / df2 * (Ri ** 2).sum(axis=1))
    t = bu / se
    tss = float(((y - y.mean()) ** 2).sum())
    g1, g2 = bu[1 + own.shape[1]], bu[2 + own.shape[1]]
    lam = g2 / g1 if abs(g1) > 1e-12 else np.nan
    m = eu - eu.mean()
    return {
        "n": n, "q": q, "df2": df2, "F": F, "p": float(sps.f.sf(F, q, df2)), "crit": float(sps.f.ppf(0.95, q, df2)),
        "sse_r": sse_r, "sse_u": sse_u, "r2_r": 1 - sse_r / tss, "r2_u": 1 - sse_u / tss,
        "coef_r": br, "coef": bu, "se": se, "pv": 2 * sps.t.sf(np.abs(t), df2), "half": sps.t.ppf(0.975, df2) * se,
        "g1": g1, "g2": g2, "lam": lam,
        "mean_lam": lam / (1 - lam) if np.isfinite(lam) and abs(1 - lam) > 1e-12 else np.nan,
        "mean_w": (g1 + 2 * g2) / (g1 + g2) if abs(g1 + g2) > 1e-12 else np.nan,
        "own_sum": float(br[1:].sum()), "dw": float((np.diff(eu) ** 2).sum() / sse_u),
        "kurt": float((m ** 4).mean() / (m ** 2).mean() ** 2),
    }


@st.cache_data(show_spinner=False)
def c_lag(px_: pd.DataFrame, base: str, other: str) -> dict:
    """Today's price of `base` on its own last two prices, with and without the last two prices of `other`."""
    d = px_[[base, other]].dropna()
    f = pd.DataFrame({"y": d[base], "a1": d[base].shift(1), "a2": d[base].shift(2),
                      "b1": d[other].shift(1), "b2": d[other].shift(2)}).dropna()
    return lag_regression(f["y"], [f["a1"], f["a2"]], [f["b1"], f["b2"]])


def lag_picture(base: str, other: str, hit: bool) -> str:
    """Diagram of the question: which past prices feed into today's price?"""
    col, line = color_map[other], GAIN if hit else "#94a3b8"
    box = lambda x, y, t, sub, c, fill: (
        f'<rect x="{x}" y="{y}" width="190" height="64" rx="14" fill="{fill}" stroke="{c}" stroke-width="2"/>'
        f'<text x="{x + 95}" y="{y + 28}" text-anchor="middle" font-size="16" font-weight="700" fill="{INK}">{t}</text>'
        f'<text x="{x + 95}" y="{y + 49}" text-anchor="middle" font-size="14" fill="#475569">{sub}</text>')
    head = lambda i, c: (f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                         f'<path d="M0 0L10 5L0 10z" fill="{c}"/></marker>')
    cb = color_map[base]
    return (
        f'<div class="lag-pic"><svg viewBox="0 0 1000 250" role="img" font-family="Inter, sans-serif" '
        f'aria-label="Past prices of {base} explain its price today. Do past prices of {other} add anything?">'
        f'<defs>{head("lagA", cb)}{head("lagB", line)}</defs>'
        + box(20, 22, base, "2 days ago", cb, "#ffffff") + box(240, 22, base, "yesterday", cb, "#ffffff")
        + box(20, 164, other, "2 days ago", col, "#ffffff") + box(240, 164, other, "yesterday", col, "#ffffff")
        + box(780, 93, base, "price today", INK, "#eef4f7")
        + f'<path d="M430 54 C590 54, 640 100, 772 114" fill="none" stroke="{cb}" stroke-width="7" marker-end="url(#lagA)"/>'
        f'<path d="M430 196 C590 196, 640 150, 772 136" fill="none" stroke="{line}" stroke-width="{5 if hit else 3}" '
        f'stroke-dasharray="{"none" if hit else "8 8"}" marker-end="url(#lagB)"/>'
        f'<text x="600" y="42" text-anchor="middle" font-size="16" font-weight="700" fill="{INK}">Explains almost everything</text>'
        f'<text x="600" y="222" text-anchor="middle" font-size="16" font-weight="700" fill="{INK}">'
        f'{"Adds a small, real improvement" if hit else "Adds nothing we can be sure of"}</text></svg></div>')


def lag_tag(p: float) -> str:
    return f'<span class="lag-tag {"lag-yes" if p < 0.05 else "lag-no"}">{"Lags matter" if p < 0.05 else "No lag effect found"}</span>'


def page_lag(v: str):
    nm = lambda b: SYM_TO_NAME.get(b, b)
    ss = st.session_state
    if ss.get("p_lag_base") not in BANKS:
        ss.p_lag_base = "CENTRALBK" if "CENTRALBK" in BANKS else BANKS[0]
    base = ss.p_lag_base
    others = [b for b in BANKS if b != base]
    if ss.get("p_lag_other") not in others:
        ss.p_lag_other = "IOB" if "IOB" in others else others[0]

    if v == "lag":
        c1, c2 = st.columns(2)
        c1.selectbox("Bank to explain", BANKS, key="p_lag_base", format_func=nm)
        c2.selectbox("Does this bank's past price help?", others, key="p_lag_other", format_func=nm)
        other = ss.p_lag_other
        R = c_lag(prices, base, other)
        hit = R["p"] < 0.05
        cut = (R["sse_r"] - R["sse_u"]) / R["sse_r"]
        st.markdown(
            f'<div class="lag-v"><b class="big">{"Yes, a little." if hit else "No."} {nm(other)}\'s last two prices '
            f'{"help" if hit else "don’t help"} explain {nm(base)}\'s price today.</b>'
            f'Tested on {R["n"]:,} trading days ({win}). Adding {other} cuts the unexplained error by only {cut:.2%}'
            + (", but over this many days that is more than luck would give." if hit else ", which is no more than luck would give.") + "</div>",
            unsafe_allow_html=True)
        st.markdown(lag_picture(base, other, hit), unsafe_allow_html=True)

        # 1. restricted vs unrestricted
        st.markdown(sec_title("Restricted and unrestricted models", "scale")
                    + '<div class="sec-note">The same regression twice: once without the other bank, once with it. '
                    "If the second is clearly better, the other bank matters.</div>", unsafe_allow_html=True)
        rows_r = zip(["Constant", f"{base}, yesterday", f"{base}, 2 days ago"], R["coef_r"])
        rows_u = zip(["Constant", f"{base}, yesterday", f"{base}, 2 days ago", f"{other}, yesterday (γ₁)", f"{other}, 2 days ago (γ₂)"], R["coef"], R["pv"])
        st.markdown(
            f'<div class="lag-m"><div><h4>Restricted</h4>Only {nm(base)}\'s own past prices.'
            f'<div class="lag-eq">{base} today = a + b₁ × yesterday + b₂ × 2 days ago</div>'
            "<table><tr><th>Term</th><th>Coefficient</th></tr>" + "".join(f"<tr><td>{a}</td><td>{x:.4f}</td></tr>" for a, x in rows_r)
            + f'<tr><td>R²</td><td>{R["r2_r"]:.4f}</td></tr><tr><td><b>Unexplained error (SSE)</b></td><td><b>{R["sse_r"]:,.2f}</b></td></tr></table></div>'
            f'<div><h4>Unrestricted</h4>The same, plus {nm(other)}\'s past prices.'
            f'<div class="lag-eq">… + γ₁ × {other} yesterday + γ₂ × {other} 2 days ago</div>'
            "<table><tr><th>Term</th><th>Coefficient</th><th>p-value</th></tr>"
            + "".join(f"<tr><td>{a}</td><td>{x:.4f}</td><td>{p_:.3f}</td></tr>" for a, x, p_ in rows_u)
            + f'<tr><td>R²</td><td>{R["r2_u"]:.4f}</td><td></td></tr><tr><td><b>Unexplained error (SSE)</b></td><td><b>{R["sse_u"]:,.2f}</b></td><td></td></tr></table></div></div>',
            unsafe_allow_html=True)
        lab = [f"{base}<br>yesterday", f"{base}<br>2 days ago", f"{other}<br>yesterday", f"{other}<br>2 days ago"]
        fig = go.Figure(go.Bar(x=lab, y=R["coef"][1:], width=0.55, marker_color=[color_map[base]] * 2 + [color_map[other]] * 2,
                               error_y=dict(type="data", array=R["half"][1:], color=INK, thickness=1.6, width=7),
                               text=[f"{x:.3f}" for x in R["coef"][1:]], textposition="inside", insidetextanchor="start"))
        fig.add_hline(y=0, line_color="#64748b")
        fig.update_layout(title="How much each past price counts", yaxis_title="Coefficient", showlegend=False)
        chart(fig, 430)
        insight("What drives today's price?", [
            f"<b>{nm(base)}'s own price yesterday</b> does nearly all the work, with a weight of <b>{R['coef'][1]:.2f}</b>.",
            f"{nm(other)}'s two weights are {R['g1']:+.3f} and {R['g2']:+.3f}"
            + (". They point in opposite directions, so they largely cancel out." if R["g1"] * R["g2"] < 0 else "."),
        ], "The thin black line on each bar is the 95% range. If it crosses zero, that price on its own could easily have no effect.")

        # 2. F-test
        from scipy import stats as sps
        st.markdown(sec_title("F-test on the lags", "flask")
                    + f'<div class="sec-note">H₀: γ₁ = γ₂ = 0, meaning {nm(other)}\'s past prices add nothing.</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpis">' + kpi("F-statistic", f'{R["F"]:.3f}', f'needs to beat {R["crit"]:.3f}', "pos" if hit else "navy")
                    + kpi("Critical value (5%)", f'{R["crit"]:.3f}', f'with {R["q"]} and {R["df2"]:,} degrees of freedom')
                    + kpi("p-value", f'{R["p"]:.4f}', "below 0.05 counts as real", "pos" if hit else "navy")
                    + kpi("Decision", "Reject H₀" if hit else "Keep H₀", "the lags matter" if hit else "no lag effect found", "pos" if hit else "navy")
                    + "</div>", unsafe_allow_html=True)
        top = max(6.0, R["F"] * 1.2, R["crit"] * 1.5)
        gx = np.linspace(0, top, 300)
        gy = sps.f.pdf(gx, R["q"], R["df2"])
        tail = gx >= R["crit"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color=INDIGO, width=3), name="If the lags did nothing", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=gx[tail], y=gy[tail], mode="lines", fill="tozeroy", line=dict(width=0), fillcolor="rgba(21,128,61,0.35)",
                                 name="Reject H₀ (5%)", hoverinfo="skip"))
        fig.add_vline(x=R["crit"], line_dash="dash", line_color="#475569", annotation_text=f"critical {R['crit']:.2f}", annotation_position="top right")
        fig.add_vline(x=R["F"], line_width=3, line_color=GAIN if hit else AMBER, annotation_text=f"<b>ours {R['F']:.2f}</b>",
                      annotation_position="top right" if abs(R["F"] - R["crit"]) > 0.7 or R["F"] > R["crit"] else "top left")
        fig.update_layout(title="Where does our F-statistic fall?", xaxis_title="F-statistic", yaxis_title="How likely by chance",
                          legend=dict(orientation="h", y=-0.2), yaxis_range=[0, 1.12])
        chart(fig, 430)
        insight("Reading the F-test", [
            f"F = (({R['sse_r']:,.2f} − {R['sse_u']:,.2f}) ÷ {R['q']}) ÷ ({R['sse_u']:,.2f} ÷ {R['df2']:,}) = <b>{R['F']:.3f}</b>.",
            (f"It lands in the green zone, past {R['crit']:.2f}, so we <b>reject H₀</b>." if hit
             else f"It falls short of the green zone at {R['crit']:.2f}, so we <b>can't reject H₀</b>."),
            f"If {other}'s lags really did nothing, a result this large would turn up by chance about <b>{R['p']:.1%}</b> of the time.",
        ], "The curve shows the F values you'd expect if the other bank had no effect. Only 5% of them reach the green zone.")

        # 3. lambda and mean lag
        st.markdown(sec_title("λ and mean lag", "activity")
                    + '<div class="sec-note">λ is how much of the effect is left after each day. The mean lag is how long the effect takes on average.</div>',
                    unsafe_allow_html=True)
        lam_ok = 0 < R["lam"] < 1
        w_ok = R["g1"] * R["g2"] > 0
        st.markdown('<div class="kpis">' + kpi("λ = γ₂ ÷ γ₁", f'{R["lam"]:.4f}', "between 0 and 1, so it can be used" if lam_ok else "must be between 0 and 1")
                    + kpi("Mean lag, λ ÷ (1 − λ)", f'{R["mean_lam"]:.3f}', "days" if lam_ok else "no real meaning here")
                    + kpi("Weighted mean lag", f'{R["mean_w"]:,.3f}', "days" if w_ok else "no real meaning here")
                    + kpi("Can we use them?", "Yes" if hit and lam_ok else "No", "see the reason beside the chart") + "</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Yesterday (γ₁)", "2 days ago (γ₂)"], y=[R["g1"], R["g2"]], width=0.4, name=f"{other}, what we found",
                             marker_color=color_map[other], text=[f"{R['g1']:+.4f}", f"{R['g2']:+.4f}"], textposition="outside", cliponaxis=False))
        fig.add_trace(go.Scatter(x=["Yesterday (γ₁)", "2 days ago (γ₂)"], y=[R["g1"], R["g1"] * 0.5], mode="lines+markers", name="What a fading effect looks like",
                                 line=dict(color="#64748b", width=2.5, dash="dash"), marker=dict(size=9)))
        fig.add_hline(y=0, line_color="#64748b")
        fig.update_layout(title="Does the effect fade day by day?", yaxis_title="Effect on price", legend=dict(orientation="h", y=-0.16))
        chart(fig, 430)
        why = ("λ is between 0 and 1, so the effect fades the way the formula expects." if lam_ok
               else "The two effects have <b>opposite signs</b>, so λ is negative. The formula needs an effect that shrinks steadily, and this one flips instead."
               if R["lam"] < 0 else "The second day's effect is <b>bigger</b> than the first, so the effect isn't fading and the formula doesn't apply.")
        insight("Can we trust the mean lag?", [
            why,
            (f"The weighted mean lag divides by γ₁ + γ₂, which is only {R['g1'] + R['g2']:+.4f}. Dividing by a number near zero gives a misleading answer."
             if not w_ok else ""),
            ("" if hit else "The F-test found no lag effect either, so there is no delay to measure."),
            "Report these numbers, but don't read them as a number of days." if not (hit and lam_ok) else "",
        ], "In a true fading effect, the second bar would be shorter than the first and point the same way, like the dashed line.")

        checks = [
            (R["own_sum"] < 0.95, "Prices wander.", f"{base}'s own two lags add up to {R['own_sum']:.3f}. "
             + ("Close to 1 means the price behaves almost like a random walk, so a high R² mostly says that today is close to yesterday."
                if R["own_sum"] >= 0.95 else "That is comfortably below 1.")),
            (1.8 < R["dw"] < 2.2, "Leftover pattern.", f"Durbin-Watson is {R['dw']:.2f}. " + ("Close to 2, so two lags are enough." if 1.8 < R["dw"] < 2.2 else "Away from 2, so two lags may not be enough.")),
            (R["kurt"] < 5, "Extreme days.", f"Kurtosis is {R['kurt']:.1f}, against 3 for normal data. " + ("A few very large days could be driving the result." if R["kurt"] >= 5 else "No sign that a few days drive the result.")),
        ]
        st.markdown('<div class="guide"><div class="gt">How far can we trust this test?</div>' + "".join(
            f'<div class="chk"><i class="{"pos" if ok else "neg"}">{"✓" if ok else "!"}</i><span><b>{a}</b> {b}</span></div>' for ok, a, b in checks) + "</div>",
            unsafe_allow_html=True)
        if base == "CENTRALBK" and (other, period_label) in LAG_REPORT:
            q_ = LAG_REPORT[(other, period_label)]
            insight("Compared with our report", [
                f"Our report found F = <b>{q_[1]:.3f}</b> and p = <b>{q_[2]:.4f}</b> on {q_[0]:,} days: {'reject' if q_[2] < 0.05 else 'fail to reject'} H₀.",
                f"The live data gives F = <b>{R['F']:.3f}</b> and p = <b>{R['p']:.4f}</b>: "
                + ("the same decision." if (q_[2] < 0.05) == hit else "<b>a different decision</b>, because the period has moved on since the report."),
            ], "Small differences are normal. The live window moves forward each day, and Yahoo adjusts past prices for dividends.")
        return

    # ---------------------------------------------------------------- summary page
    st.selectbox("Bank to explain", BANKS, key="p_lag_base", format_func=nm)
    res = {(b, k): c_lag(df, base, b) for k, df in data_by_period.items() for b in others}
    wins = [k for k, x in res.items() if x["p"] < 0.05]
    shown = base == "CENTRALBK"
    st.markdown(
        f'<div class="lag-v"><b class="big">{len(wins)} of {len(res)} tests found a lag effect on {nm(base)}.</b>'
        + (("It came from " + " and ".join(f"{nm(b)} over {k.lower()}" for b, k in wins) + ". ") if wins else "")
        + f"In every other case, yesterday's price of {nm(base)} already tells us what the other bank could.</div>", unsafe_allow_html=True)
    fig = go.Figure()
    for k, c in zip(data_by_period, (TEAL, INDIGO)):
        fig.add_trace(go.Bar(x=[nm(b) for b in others], y=[res[(b, k)]["F"] for b in others], name=k, marker_color=c,
                             text=[f"{res[(b, k)]['F']:.2f}" for b in others], textposition="outside", cliponaxis=False))
    crit = max(x["crit"] for x in res.values())
    fig.add_hline(y=crit, line_dash="dash", line_color=LOSS, annotation_text=f"needs to pass about {crit:.2f}", annotation_position="top left")
    fig.update_layout(title=f"F-statistic for each bank, explaining {nm(base)}", barmode="group", yaxis_title="F-statistic",
                      legend=dict(orientation="h", y=-0.14))
    chart(fig, 450)
    best = max(res, key=lambda k: res[k]["F"])
    insight("What the chart shows", [
        f"The strongest result is <b>{nm(best[0])}</b> over {best[1].lower()}: F = <b>{res[best]['F']:.2f}</b>, p = {res[best]['p']:.4f}.",
        "A bar must reach the dashed line before we can say the other bank's past prices matter.",
        f"With {len(res)} tests at the 5% level, about {0.05 * len(res):.1f} would pass by luck alone, so one narrow pass isn't strong proof.",
    ], "Taller bars mean the other bank's last two prices improved the model more.")

    st.markdown(sec_title("Every test in one table", "table")
                + ('<div class="sec-note">Live figures update with the market. The report figures are the ones Group 8 submitted.</div>' if shown else ""),
                unsafe_allow_html=True)
    head = "<th>Bank</th><th>Period</th><th>Days</th><th>SSE without</th><th>SSE with</th><th>F</th><th>p-value</th><th>Live result</th>"
    if shown:
        head += "<th>Report F</th><th>Report p</th><th>Report result</th>"
    body = ""
    for b in others:
        for k in data_by_period:
            x = res[(b, k)]
            body += (f'<tr><th><span class="dot" style="background:{color_map[b]}"></span>{nm(b)}</th><td>{k}</td><td>{x["n"]:,}</td><td>{x["sse_r"]:,.2f}</td>'
                     f'<td>{x["sse_u"]:,.2f}</td><td>{x["F"]:.3f}</td><td>{x["p"]:.4f}</td><td>{lag_tag(x["p"])}</td>')
            if shown:
                q_ = LAG_REPORT.get((b, k))
                body += (f"<td>{q_[1]:.3f}</td><td>{q_[2]:.4f}</td><td>{lag_tag(q_[2])}</td>" if q_ else '<td colspan="3" style="color:#475569">Not in the report</td>')
            body += "</tr>"
    st.markdown(f'<div class="matrix-wrap"><table class="matrix"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)

    st.markdown(sec_title("λ and mean lag for every pair", "activity"), unsafe_allow_html=True)
    body = "".join(
        f'<tr><th><span class="dot" style="background:{color_map[b]}"></span>{nm(b)}</th><td>{k}</td><td>{x["g1"]:+.4f}</td><td>{x["g2"]:+.4f}</td>'
        f'<td>{x["lam"]:.4f}</td><td>{x["mean_lam"]:.3f}</td><td>{x["mean_w"]:,.3f}</td>'
        f'<td>{"Usable" if x["p"] < 0.05 and 0 < x["lam"] < 1 else "Report only, don’t interpret"}</td></tr>'
        for b in others for k in data_by_period for x in [res[(b, k)]])
    st.markdown('<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Bank</th><th>Period</th><th>γ₁, yesterday</th><th>γ₂, 2 days ago</th><th>λ</th>'
                f"<th>λ ÷ (1 − λ)</th><th>Weighted mean lag</th><th>Can we use it?</th></tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)
    neg = sum(x["lam"] < 0 for x in res.values())
    insight("Why the mean lags look strange", [
        f"λ is negative in <b>{neg} of {len(res)}</b> tests, because γ₁ and γ₂ point in opposite directions." if neg else "No λ is negative in the current data.",
        "The formula only works when the effect fades steadily, which needs λ between 0 and 1.",
        "When γ₁ and γ₂ nearly cancel, the weighted mean lag divides by almost zero, which is how our report got 265 for UCO Bank over 1 year." if shown else "",
    ])
    if shown:
        st.markdown(
            '<div class="lag-m"><div><h4>What our report concluded</h4>Central Bank of India\'s price is explained almost entirely by its own past prices. '
            "UCO Bank and Canara Bank showed no lag effect in the periods tested. IOB showed a real but small one over 5 years (F = 4.930, p = 0.0074) "
            "that didn't hold over the latest year.</div>"
            "<div><h4>Why so little lag effect?</h4>All four are public sector banks. News such as recapitalisation, RBI policy and PSU bank rallies "
            "tends to hit them on the same day, so yesterday's price of one bank has little left to tell us about another.</div>"
            "<div><h4>Limits to mention</h4>Share prices wander, so the high R² mostly shows that today is close to yesterday. A few extreme days may drive "
            "the IOB result. The stationarity and bounds test pages check the first point.</div></div>", unsafe_allow_html=True)


def page_ardl(v: str):
    if v in ("lag", "lagsum"):
        page_lag(v)
        return
    with st.expander("⚙️ ARDL settings", expanded=(v == "model")):
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Dependent variable (Y)", BANKS, key="p_ardl_dep")
        others = [b for b in BANKS if b != st.session_state.p_ardl_dep]
        st.session_state.p_ardl_x = [x for x in st.session_state.p_ardl_x if x in others] or others[:MAX_ARDL_X]
        c2.multiselect("Explanatory variables (X)", others, key="p_ardl_x", max_selections=MAX_ARDL_X,
                       help=f"Up to {MAX_ARDL_X}, because each one adds many lag combinations to test.")
        c3.radio("Variable form", ARDL_FORMS, key="p_ardl_form")
        c1, c2, c3 = st.columns(3)
        c1.slider("Max lags of Y (p)", 1, 8, key="p_ardl_p")
        c2.slider("Max lags of X (q)", 0, 8, key="p_ardl_q")
        c3.selectbox("Selection criterion", ["aic", "bic", "hqic"], key="p_ardl_ic")

    dep, exogs = st.session_state.p_ardl_dep, list(st.session_state.p_ardl_x)
    if not exogs:
        st.warning("Pick at least one explanatory variable in ARDL settings.")
        return
    p, q, ic = st.session_state.p_ardl_p, st.session_state.p_ardl_q, st.session_state.p_ardl_ic
    is_ret = st.session_state.p_ardl_form.startswith("Log returns")
    levels = np.log(prices[[dep] + exogs])
    returns = an.log_returns(prices[[dep] + exogs]) * 100
    data = returns if is_ret else levels

    try:
        if v == "adf":
            sm = pd.concat(
                {
                    **{f"{c} – log price": levels[c] for c in levels.columns},
                    **{f"{c} – log return": returns[c] for c in returns.columns},
                },
                axis=1,
            )
            adf = c_adf(sm)
            show = adf.copy()
            show["Conclusion"] = np.where(show["p-value"] < 0.05, "✅ Stationary", "⚠️ Non-stationary")
            st.dataframe(style(show, num_cols=["ADF stat", "p-value", "5% critical"]), width="stretch")
            n_px = int((adf.loc[[i for i in adf.index if "price" in i], "p-value"] >= 0.05).sum())
            n_rt = int((adf.loc[[i for i in adf.index if "return" in i], "p-value"] < 0.05).sum())
            insight(
                "Stationarity check",
                [
                    f"<b>{n_px} of {len(levels.columns)}</b> log-price series are non-stationary (I(1)).",
                    f"<b>{n_rt} of {len(returns.columns)}</b> return series are stationary (I(0)).",
                    "Because variables are a mix of I(0) and I(1) with none at I(2), ARDL is econometrically valid.",
                ],
                "ADF null: series has a unit root. p-value < 0.05 → stationary.",
            )

        elif v in ("model", "fit", "diag", "output"):
            out = c_ardl(data, dep, tuple(exogs), p, q, ic)
            order_txt = ", ".join(str(o) for o in out["order"])
            if v == "model":
                k = st.columns(4)
                k[0].metric("Selected model", f"ARDL({order_txt})")
                k[1].metric("R²", f"{out['r2']:.3f}")
                k[2].metric("AIC", f"{out['aic']:.1f}")
                k[3].metric("Observations", f"{int(out['diag'].loc['Observations', 'Value']):,}")
                coefs = out["coefs"].copy()
                coefs["Significant (5%)"] = np.where(coefs["p-value"] < 0.05, "✅", "")
                st.dataframe(style(coefs, num_cols=["Coefficient", "Std. error", "t-stat", "p-value"]), width="stretch")
                insight(
                    "What the model says",
                    [
                        f"The {ic.upper()} criterion picked <b>ARDL({order_txt})</b>.",
                        "✅ marks terms significant at the 5% level (p < 0.05).",
                    ],
                    ".L0 = same-day value; .L1 = 1-day lag.",
                )

            elif v == "fit":
                fit = out["fit"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Actual"], name="Actual", line=dict(color="#94a3b8")))
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Fitted"], name="Fitted (ARDL)", line=dict(color=TEAL)))
                fig.update_layout(
                    title=f"{dep}: actual vs fitted",
                    hovermode="x unified",
                    yaxis_title="Log return (%)" if is_ret else "Log price",
                )
                chart(fig, 460)
                rmse = float(np.sqrt((fit["Residual"] ** 2).mean()))
                insight(
                    "How well does it fit?",
                    [
                        f"R² = <b>{out['r2']:.0%}</b> · RMSE = <b>{rmse:.3f}</b>.",
                    ],
                    "The closer the teal line tracks the grey line, the better the in-sample fit.",
                )
                fd = fit[["Actual", "Fitted", "Residual"]].astype(float).dropna()
                sse, sst = float((fd["Residual"] ** 2).sum()), float(((fd["Actual"] - fd["Actual"].mean()) ** 2).sum())
                miss, last = fd["Residual"].abs().idxmax(), fd.index[-1]
                unit = "%" if is_ret else ""
                explain(
                    "What is happening in this chart",
                    [
                        f"The grey line is what {dep} <b>actually</b> did each day. The teal line is what the ARDL model <b>says</b> it should have done, "
                        f"using {dep}'s own past and the moves of {', '.join(exogs)}.",
                        "Where the two overlap, the model got the day right. Where a grey spike sticks out past the teal one, "
                        "something happened that the other banks do not explain, such as news about this bank alone.",
                        f"The biggest miss was on {miss:%d %b %Y}: actual {fd.loc[miss, 'Actual']:.2f}{unit}, model {fd.loc[miss, 'Fitted']:.2f}{unit}.",
                    ],
                    [
                        (f"Miss on the last day, {last:%d %b %Y}", f"actual {fd.loc[last, 'Actual']:.2f}{unit} − fitted {fd.loc[last, 'Fitted']:.2f}{unit} "
                                                                  f"= <b>{fd.loc[last, 'Actual'] - fd.loc[last, 'Fitted']:+.2f}</b>"),
                        ("R²: share of the movement explained", f"1 − (squared misses ÷ total squared movement) = 1 − ({sse:,.2f} ÷ {sst:,.2f}) = <b>{1 - sse / sst:.1%}</b>")
                        if sst and abs(1 - sse / sst - out["r2"]) < 0.01 else None,
                        ("RMSE: size of a typical miss", f"√(squared misses ÷ days) = √({sse:,.2f} ÷ {len(fd):,}) = <b>{rmse:.3f}</b>"
                         + (" percentage points a day" if is_ret else "")),
                    ],
                    note="The model is allowed to see what the other banks did on the <b>same day</b>, so this shows how closely the banks move together. "
                         "It is not a forecast of tomorrow.",
                )

            elif v == "diag":
                d = out["diag"]
                show = d.copy()
                show["Value"] = [f"{int(x):,}" if t == "Observations" else f"{x:,.4f}" for t, x in d["Value"].items()]
                c1, c2 = st.columns([2, 3])
                c1.dataframe(show, width="stretch")
                fig = px.histogram(out["fit"], x="Residual", nbins=50, title="Residual distribution", color_discrete_sequence=[TEAL])
                with c2:
                    chart(fig, 340)
                dw = d.loc["Durbin-Watson", "Value"]
                jb = d.loc["Jarque-Bera p-value", "Value"]
                lb = d.loc["Ljung-Box (10) p-value", "Value"]
                insight(
                    "Is the model valid?",
                    [
                        f"Durbin-Watson = <b>{dw:.2f}</b> ({'✅ clean' if 1.5 < dw < 2.5 else '⚠️ check autocorrelation'}).",
                        f"Ljung-Box (10) p = <b>{lb:.3f}</b> ({'✅ no pattern left over' if lb > 0.05 else '⚠️ some pattern left over'}).",
                        f"Jarque-Bera p = <b>{jb:.3f}</b> ({'✅ misses look normal' if jb > 0.05 else '⚠️ misses are not bell-shaped'}).",
                    ],
                    "Good residuals look like white noise without serial correlation.",
                )
                e = out["fit"]["Residual"].astype(float).dropna()
                n_e, k_e, sd_e = len(e), len(out["coefs"]) - 1, float(e.std())
                inside = int((e.abs() <= sd_e).sum())
                sq, step = float((e ** 2).sum()), float((e.diff().dropna() ** 2).sum())
                r2_, adj_ = float(out["r2"]), float(d.loc["Adj. R-squared", "Value"]) if "Adj. R-squared" in d.index else np.nan
                adj_ok = np.isfinite(adj_) and abs(1 - (1 - r2_) * (n_e - 1) / (n_e - k_e - 1) - adj_) < 0.0006
                explain(
                    "What is happening on this page",
                    [
                        "A <b>residual</b> is the model's miss on one day: actual minus fitted. This page checks whether the misses are just random noise. "
                        "If they are, the model has picked up everything that was there to find.",
                        f"The chart counts the misses by size. Most sit close to zero, which is good. {inside:,} of {n_e:,} days "
                        f"({inside / n_e:.0%}) missed by less than {sd_e:.2f}. The thin tails on both sides are the rare days with a big miss.",
                        "<b>Durbin-Watson</b> asks whether today's miss is linked to yesterday's. <b>Ljung-Box</b> asks the same for the last 10 days. "
                        "<b>Jarque-Bera</b> asks whether the misses follow a bell curve. <b>AIC</b> and <b>BIC</b> only matter when comparing two models: the lower one wins.",
                    ],
                    [
                        ("Durbin-Watson", f"squared day-to-day changes in the miss ÷ squared misses = {step:,.1f} ÷ {sq:,.1f} = <b>{dw:.2f}</b>")
                        if sq and abs(step / sq - dw) < 0.02 else None,
                        ("Adjusted R²", f"1 − (1 − {r2_:.4f}) × ({n_e:,} − 1) ÷ ({n_e:,} − {k_e} − 1) = <b>{adj_:.4f}</b>, "
                                        f"a small penalty for using {k_e} terms") if adj_ok else None,
                        ("Shape of the misses", f"skew = {e.skew():.2f} and excess kurtosis = {e.kurt():.2f}. A perfect bell curve has <b>0 and 0</b>"),
                    ],
                    note=("The Jarque-Bera test fails here because of the days with very large moves. That is normal for daily share returns. "
                          f"With {n_e:,} days the coefficients are still usable, but treat borderline p-values with care." if jb <= 0.05 else ""),
                )

            else:
                st.code(out["summary"])

        elif v == "bounds":
            out_l = c_ardl(levels, dep, tuple(exogs), p, q, ic)
            bt = c_bounds(levels, dep, tuple(exogs), out_l["order"])
            k = st.columns(3)
            k[0].metric("F-statistic", f"{bt['stat']:.3f}")
            k[1].metric("p-value (I(0) bound)", f"{float(bt['pvals'].iloc[0]):.3f}")
            k[2].metric("p-value (I(1) bound)", f"{float(bt['pvals'].iloc[-1]):.3f}")
            c1, c2 = st.columns(2)
            c1.markdown("**Critical values**")
            c1.dataframe(bt["crit"], width="stretch")
            if bt["long_run"] is not None:
                c2.markdown("**Long-run coefficients**")
                c2.dataframe(bt["long_run"], width="stretch")
            p_lo, p_hi = float(bt["pvals"].iloc[0]), float(bt["pvals"].iloc[-1])
            verdict = (
                "✅ F-stat exceeds the upper bound → <b>cointegrated</b> (long-run relationship exists)."
                if p_hi < 0.05
                else "❌ F-stat is below the lower bound → <b>no</b> long-run relationship."
                if p_lo >= 0.05
                else "⚠️ F-stat falls between bounds → <b>inconclusive</b>."
            )
            insight("Pesaran–Shin–Smith Bounds Test", [verdict])
            with st.expander("UECM (error-correction form) full output"):
                st.code(bt["summary"])
    except Exception as e:
        st.error(f"This ARDL step failed: {e}. Try fewer lags in ARDL settings.")


# ===========================================================================
# ALGORITHMIC TRADING
# ===========================================================================
RULES = {
    "SMA Crossover": "Buy when the short moving average crosses above the long one; sell when it crosses below.",
    "MACD": "Buy when the MACD line crosses above its signal line; sell when it crosses below.",
    "RSI Mean Reversion": "Buy when RSI falls below the oversold level; sell when it rises above the overbought level.",
    "Bollinger Bands": "Buy when the price closes below the lower band; sell when it recovers to the middle band.",
}


def algo_params(strategy: str) -> dict:
    s = st.session_state
    if strategy == "SMA Crossover":
        return {"short": s.p_sma_s, "long": s.p_sma_l}
    if strategy == "MACD":
        return {"fast": s.p_macd_f, "slow": s.p_macd_s, "signal": s.p_macd_sig}
    if strategy == "RSI Mean Reversion":
        return {"period": s.p_rsi_n, "lower": s.p_rsi_lo, "upper": s.p_rsi_hi}
    return {"window": s.p_bb_w, "k": s.p_bb_k}


def page_algo(v: str):
    with st.expander("⚙️ Strategy settings", expanded=(v == "signals")):
        c1, c2, c3, c4 = st.columns(4)
        c1.selectbox("Bank", BANKS, key="p_algo_bank")
        c2.selectbox("Strategy", list(an.STRATEGY_DEFAULTS), key="p_algo_strat")
        c3.number_input("Cost per trade (bps)", 0.0, 100.0, step=1.0, key="p_cost")
        c4.number_input("Starting capital (₹)", 10_000, 10_000_000, step=10_000, key="p_capital")
        strat = st.session_state.p_algo_strat
        pc = st.columns(3)
        if strat == "SMA Crossover":
            pc[0].slider("Short SMA", 5, 100, key="p_sma_s")
            pc[1].slider("Long SMA", 10, 250, key="p_sma_l")
        elif strat == "MACD":
            pc[0].slider("Fast EMA", 5, 30, key="p_macd_f")
            pc[1].slider("Slow EMA", 15, 60, key="p_macd_s")
            pc[2].slider("Signal EMA", 3, 20, key="p_macd_sig")
        elif strat == "RSI Mean Reversion":
            pc[0].slider("RSI period", 5, 30, key="p_rsi_n")
            pc[1].slider("Buy below (oversold)", 10, 45, key="p_rsi_lo")
            pc[2].slider("Sell above (overbought)", 55, 90, key="p_rsi_hi")
        else:
            pc[0].slider("Window", 10, 50, key="p_bb_w")
            pc[1].slider("Band width (std devs)", 1.0, 3.0, step=0.25, key="p_bb_k")

    bank, strat = st.session_state.p_algo_bank, st.session_state.p_algo_strat
    cost, capital = st.session_state.p_cost, st.session_state.p_capital
    params = algo_params(strat)
    if strat == "SMA Crossover" and params["short"] >= params["long"]:
        st.warning("Short SMA should be smaller than long SMA.")
    price = prices[bank]
    pos, ind = an.generate_signals(price, strat, params)
    bt = an.backtest(price, pos, cost, rf)
    mt, trades = bt["metrics"], bt["trades"]
    s_tr, b_tr = mt.loc["Total return", "Strategy"], mt.loc["Total return", "Buy & Hold"]
    tag = f"<b>{strat}</b> on <b>{bank}</b> ({win})"

    if v == "signals":
        has_sub = strat in ("MACD", "RSI Mean Reversion")
        fig = make_subplots(
            rows=2 if has_sub else 1,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.7, 0.3] if has_sub else [1.0],
        )
        fig.add_trace(go.Scatter(x=price.index, y=price, name=bank, line=dict(color="#0b192c")), 1, 1)
        if strat in ("SMA Crossover", "Bollinger Bands"):
            for c in ind.columns:
                fig.add_trace(
                    go.Scatter(
                        x=ind.index,
                        y=ind[c],
                        name=c,
                        line=dict(
                            width=1.6,
                            color=(TEAL if c == "Middle" else "#94a3b8") if strat == "Bollinger Bands"
                            else (TEAL if c == ind.columns[0] else AMBER),
                            dash="dot" if strat == "Bollinger Bands" and c != "Middle" else None,
                        ),
                    ),
                    1,
                    1,
                )
        ch = pos.diff().fillna(pos)
        buys, sells = price[ch > 0], price[ch < 0]
        fig.add_trace(
            go.Scatter(x=buys.index, y=buys, mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=13, color="#16a34a")),
            1,
            1,
        )
        fig.add_trace(
            go.Scatter(x=sells.index, y=sells, mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=13, color="#dc2626")),
            1,
            1,
        )
        if strat == "MACD":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color=TEAL)), 2, 1)
            fig.add_trace(go.Scatter(x=ind.index, y=ind["Signal"], name="Signal", line=dict(color=AMBER)), 2, 1)
        elif strat == "RSI Mean Reversion":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI", line=dict(color=INDIGO)), 2, 1)
            fig.add_hline(y=params["lower"], line_dash="dash", line_color="green", row=2, col=1)
            fig.add_hline(y=params["upper"], line_dash="dash", line_color="red", row=2, col=1)
        fig.update_layout(title=f"{bank}: price and {strat} signals", hovermode="x unified", legend=dict(orientation="h", y=-0.12))
        chart(fig, 580 if has_sub else 480)
        insight(
            "What the strategy did",
            [
                f"<b>Rule:</b> {RULES[strat]}",
                f"{tag} made <b>{len(trades)}</b> trade(s) and returned <b>{s_tr:+.1%}</b> vs buy-and-hold <b>{b_tr:+.1%}</b>.",
            ],
            "▲ green = buy signal, ▼ red = sell signal.",
        )
        now_in = float(pos.iloc[-1]) > 0
        day = price.index[-1]
        if strat == "SMA Crossover":
            n1, n2 = params["short"], params["long"]
            m1, m2 = float(price.iloc[-n1:].mean()), float(price.iloc[-n2:].mean())
            what = [f"The dark line is the {bank} price. The two smoother lines are its average price over the last <b>{n1}</b> and <b>{n2}</b> days. "
                    f"The {n1}-day line reacts quickly, the {n2}-day line slowly.",
                    f"When the quick line rises above the slow one, the price is gaining strength and the strategy buys (green ▲). "
                    "When it drops below, the strategy sells (red ▼) and waits in cash."]
            work = [(f"{n1}-day average on {day:%d %b %Y}", f"sum of the last {n1} closing prices ÷ {n1} = {price.iloc[-n1:].sum():,.2f} ÷ {n1} = <b>₹{m1:,.2f}</b>"),
                    (f"{n2}-day average on {day:%d %b %Y}", f"{price.iloc[-n2:].sum():,.2f} ÷ {n2} = <b>₹{m2:,.2f}</b>"),
                    ("Signal", f"₹{m1:,.2f} is {'above' if m1 > m2 else 'below'} ₹{m2:,.2f}, so the rule says <b>{'hold the share' if m1 > m2 else 'stay in cash'}</b>")]
        else:
            what = {
                "MACD": ["The top chart is the price. The lower chart shows the MACD line, which is a fast average of the price minus a slow one, and its own smoothed version called the signal line.",
                         "MACD crossing above the signal line means momentum is improving, so the strategy buys (green ▲). Crossing below means it is fading, so it sells (red ▼)."],
                "RSI Mean Reversion": ["The top chart is the price. The lower chart is the RSI, a score from 0 to 100 that compares recent gains with recent losses.",
                                       f"Below {params.get('lower')} the share has fallen a lot and may bounce, so the strategy buys (green ▲). Above {params.get('upper')} it has risen a lot, so it sells (red ▼)."],
            }.get(strat, ["The solid middle line is the average price. The dotted lines are bands placed a set number of standard deviations above and below it.",
                          "A close below the lower band means the price is unusually low, so the strategy buys (green ▲). It sells (red ▼) when the price is back at the middle line."])
            work = [(f"Readings on {day:%d %b %Y}", f"price ₹{price.iloc[-1]:,.2f}, " + ", ".join(f"{c} {ind[c].iloc[-1]:,.2f}" for c in ind.columns if pd.notna(ind[c].iloc[-1]))),
                    ("Position now", f"<b>{'holding the share' if now_in else 'in cash'}</b>")]
        explain(
            "What is happening in this chart", what,
            work + [("Strategy against holding", f"{s_tr:+.1%} − ({b_tr:+.1%}) = <b>{(s_tr - b_tr) * 100:+.1f} percentage points</b>")],
            note=(("Why it can lag: this rule acts only after a move has started, so it buys a little late and sells a little late. "
                   if strat in ("SMA Crossover", "MACD") else "Why it can lag: this rule sells soon after a bounce, so it misses the rest of a long rise. ")
                  + "It also pays a cost on each trade and earns nothing while it waits in cash." if s_tr < b_tr else
                  "The strategy came out ahead of holding. Time spent in cash during falls is the usual reason; the Drawdown page shows whether that happened here."),
        )

    elif v == "equity":
        eq = pd.DataFrame({"Strategy": capital * bt["equity"], "Buy & Hold": capital * bt["bh"]})
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(eq.index).ffill()
            eq["NIFTY 50"] = capital * n50 / n50.dropna().iloc[0]
        fig = px.line(render_mode="svg", data_frame=eq, title=f"Growth of {inr(capital)}", labels={"value": "₹", "variable": ""}, color_discrete_sequence=[TEAL, INDIGO, "#0b192c"])
        fig.update_layout(hovermode="x unified")
        chart(fig, 460)
        insight(
            "Money made",
            [
                f"{inr(capital)} with {tag} → <b>{inr(capital * bt['equity'].iloc[-1])}</b> ({s_tr:+.1%}).",
                f"Buy-and-hold → <b>{inr(capital * bt['bh'].iloc[-1])}</b> ({b_tr:+.1%}).",
            ],
        )
        e1, e2 = float(capital * bt["equity"].iloc[-1]), float(capital * bt["bh"].iloc[-1])
        n_end = float(eq["NIFTY 50"].dropna().iloc[-1]) if "NIFTY 50" in eq else None
        top_day = bt["equity"].idxmax()
        explain(
            "What is happening in this chart",
            [
                f"All lines start with the same {inr(capital)}, so you can compare them directly. The teal line follows the strategy. "
                f"The blue line simply buys {bank} on day one and keeps it." + (" The black line puts the same money in the NIFTY 50." if n_end else ""),
                "Where the teal line is <b>flat</b>, the strategy has sold and is sitting in cash. It misses the falls then, but also the rises.",
                f"The strategy was at its highest on {top_day:%d %b %Y}, at {inr(capital * bt['equity'].max())}, and finished at {inr(e1)}.",
            ],
            [
                ("Strategy", f"{inr(e1)} ÷ {inr(capital)} − 1 = <b>{e1 / capital - 1:+.1%}</b>"),
                ("Buy and hold", f"{inr(e2)} ÷ {inr(capital)} − 1 = <b>{e2 / capital - 1:+.1%}</b>"),
                ("NIFTY 50", f"{inr(n_end)} ÷ {inr(capital)} − 1 = <b>{n_end / capital - 1:+.1%}</b>") if n_end else None,
                ("Difference in rupees", f"{inr(e1)} − {inr(e2)} = <b>{'−' if e1 < e2 else '+'}{inr(abs(e1 - e2))}</b> for the strategy against holding"),
            ],
        )

    elif v == "drawdown":
        ddf = pd.DataFrame({"Strategy": an.drawdown_series(bt["equity"]), "Buy & Hold": an.drawdown_series(bt["bh"])})
        fig = px.line(render_mode="svg", data_frame=ddf, title="Drawdown", labels={"value": "Drawdown", "variable": ""}, color_discrete_sequence=[TEAL, INDIGO])
        fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 440)
        sd, bd = mt.loc["Max drawdown", "Strategy"], mt.loc["Max drawdown", "Buy & Hold"]
        insight("Downside protection", [f"Worst fall — strategy: <b>{sd:.1%}</b>, buy-and-hold: <b>{bd:.1%}</b>."])
        now_s, now_b = float(ddf["Strategy"].iloc[-1]), float(ddf["Buy & Hold"].iloc[-1])
        explain(
            "What is happening in this chart",
            [
                "Drawdown is <b>how far the money is below its own highest point so far</b>. 0% means it is at a new high. −40% means it has lost 40% from its best day.",
                "The line drops when the value falls and climbs back to 0% only when the old high is reached again. A flat teal stretch means the strategy is in cash, so nothing changes.",
                f"On the last day the strategy is {abs(now_s):.1%} below its high and buy-and-hold is {abs(now_b):.1%} below.",
            ],
            [
                fall_work(bt["equity"], capital, "Strategy, worst fall"),
                fall_work(bt["bh"], capital, "Buy and hold, worst fall"),
                ("Gain needed to recover the strategy's worst fall", f"1 ÷ (1 − {abs(sd):.1%}) − 1 = <b>{1 / (1 + sd) - 1:+.0%}</b>") if -1 < sd < 0 else None,
            ],
            note=("Selling on signals did not protect the money here: the strategy's worst fall was as deep as holding, or deeper." if sd <= bd + 0.005 else
                  f"The strategy softened the worst fall by {(sd - bd) * 100:.1f} percentage points."),
        )

    elif v == "metrics":
        disp = mt.copy().astype(object)
        for r in mt.index:
            for c in mt.columns:
                x = mt.loc[r, c]
                disp.loc[r, c] = (
                    "–"
                    if pd.isna(x)
                    else f"{x:.2f}"
                    if r == "Sharpe"
                    else f"{int(x)}"
                    if r == "Trades"
                    else f"{x:.2%}"
                )
        k = st.columns(4)
        k[0].metric("Total return", f"{s_tr:.1%}", f"{(s_tr - b_tr) * 100:+.1f} pp vs B&H")
        k[1].metric("Sharpe", f"{mt.loc['Sharpe', 'Strategy']:.2f}", f"{mt.loc['Sharpe', 'Strategy'] - mt.loc['Sharpe', 'Buy & Hold']:+.2f} vs B&H")
        k[2].metric("Win rate", "–" if pd.isna(mt.loc["Win rate", "Strategy"]) else f"{mt.loc['Win rate', 'Strategy']:.0%}")
        k[3].metric("Trades", int(mt.loc["Trades", "Strategy"]))
        st.write("")
        st.dataframe(disp, width="stretch")
        gap = s_tr - b_tr
        insight(
            "Did the strategy earn its keep?",
            [
                f"{tag} finished <b>{abs(gap) * 100:.1f} percentage points {'ahead of' if gap >= 0 else 'behind'}</b> "
                "simply holding the share.",
                f"Its worst fall was <b>{mt.loc['Max drawdown', 'Strategy']:.1%}</b>, against "
                f"<b>{mt.loc['Max drawdown', 'Buy & Hold']:.1%}</b> for buy-and-hold.",
            ],
            "Compare return and drawdown together: a lower return can still be a fair deal if the falls were much smaller.",
        )
        n_d = len(price)
        g_ = lambda r, c="Strategy": float(mt.loc[r, c]) if r in mt.index and pd.notna(mt.loc[r, c]) else np.nan
        n_tr, wr, tim, vol_ = int(g_("Trades")), g_("Win rate"), g_("Time in market"), g_("Ann. volatility")
        r_day = float(bt["equity"].pct_change().dropna().std())
        explain(
            "What is happening in this table",
            [
                "The table scores the strategy and buy-and-hold on the same things, so you can compare the two columns row by row.",
                "<b>Total return</b> is the whole gain. <b>CAGR</b> turns it into a steady yearly rate. <b>Volatility</b> is how much the value swings. "
                "<b>Sharpe</b> is the return earned above a risk-free deposit for each unit of swing: below 0 means a deposit would have done better, and above 1 is good.",
                "<b>Max drawdown</b> is the worst fall from a high. <b>Win rate</b> is the share of trades that made money. <b>Time in market</b> is the share of days the strategy held the share.",
            ],
            [
                ("Total return", f"{inr(capital * bt['equity'].iloc[-1])} ÷ {inr(capital)} − 1 = <b>{s_tr:.2%}</b>"),
                ("CAGR", f"(1 + {s_tr:.4f}) to the power (252 ÷ {n_d:,} days) − 1 = <b>{g_('CAGR'):.2%}</b> a year")
                if abs((1 + s_tr) ** (252 / n_d) - 1 - g_("CAGR")) < 0.0006 else None,
                ("Volatility", f"daily swing {r_day:.2%} × √252 = <b>{vol_:.1%}</b>") if abs(r_day * np.sqrt(252) - vol_) < 0.003 else None,
                sharpe_work(bt["equity"], g_("Sharpe"), "Sharpe, strategy"),
                sharpe_work(bt["bh"], g_("Sharpe", "Buy & Hold"), "Sharpe, buy and hold"),
                ("Win rate", f"{round(wr * n_tr)} winning trades ÷ {n_tr} trades = <b>{wr:.1%}</b>")
                if n_tr and np.isfinite(wr) and abs(round(wr * n_tr) / n_tr - wr) < 0.0006 else None,
                ("Time in market", f"about {round(tim * n_d):,} of {n_d:,} days = <b>{tim:.1%}</b>") if np.isfinite(tim) else None,
            ],
        )

    elif v == "trades":
        if len(trades):
            tr_ret = trades["Return"].astype(float)
            st.markdown(
                '<div class="kpis">'
                + kpi("Trades", f"{len(trades)}", f"{int((tr_ret > 0).sum())} made money")
                + kpi("Average trade", f"{tr_ret.mean():+.1%}", "per round trip", "pos" if tr_ret.mean() >= 0 else "neg")
                + kpi("Best trade", f"{tr_ret.max():+.1%}", "", "pos" if tr_ret.max() >= 0 else "neg")
                + kpi("Worst trade", f"{tr_ret.min():+.1%}", "", "pos" if tr_ret.min() >= 0 else "neg")
                + "</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(style(trades, pct_cols=["Return"], money_cols=["Entry ₹", "Exit ₹"]), width="stretch", height=380)
            st.download_button(
                "Download trade log",
                trades.to_csv(index=False).encode(),
                f"trades_{bank}_{strat.replace(' ', '_')}.csv",
                "text/csv",
                icon=":material/download:",
            )
            hit = tr_ret.idxmax()
            t1 = trades.loc[hit]
            raw = float(t1["Exit ₹"]) / float(t1["Entry ₹"]) - 1
            day_txt = lambda x: x if isinstance(x, str) else f"{pd.Timestamp(x):%d %b %Y}"
            gap_, won = raw - float(t1["Return"]), tr_ret[tr_ret > 0]
            chain = float((1 + tr_ret).prod() - 1)
            explain(
                "What is happening in this table",
                [
                    "Each row is one complete trade: the day it bought, the price it paid, the day it sold, the price it got and how long it held.",
                    "The row number starts at 0, so the last row is one less than the number of trades. "
                    "<b>Open</b> means the share has not been sold yet, so the latest price is used.",
                    f"{len(won)} of {len(tr_ret)} trades made money." + (" A low share like this is common for rules that follow a trend: many small losses, partly or fully paid for by a few large wins."
                                                                       if len(won) * 2 < len(tr_ret) and strat in ("SMA Crossover", "MACD") else ""),
                ],
                [
                    (f"Best trade, bought {day_txt(t1['Entry date'])}", f"₹{float(t1['Exit ₹']):,.2f} ÷ ₹{float(t1['Entry ₹']):,.2f} − 1 = {raw:+.1%}"
                     + (f", less {gap_:.2%} trading cost = <b>{t1['Return']:+.1%}</b>" if 0.0001 < gap_ < 0.02 else f", logged as <b>{t1['Return']:+.1%}</b>")),
                    ("Average trade", f"sum of all returns {tr_ret.sum():+.1%} ÷ {len(tr_ret)} trades = <b>{tr_ret.mean():+.1%}</b>"),
                    ("All trades one after another", f"multiply (1 + return) for all {len(tr_ret)} trades, then subtract 1 = <b>{chain:+.1%}</b>")
                    if abs(chain - s_tr) < 0.02 else None,
                ],
                note=(f"The average trade is positive ({tr_ret.mean():+.1%}), yet the total is only {s_tr:+.1%}. The best trade of {tr_ret.max():+.1%} lifts the average, "
                      "but losses compound: losing 10% and then gaining 10% still leaves you 1% down.") if tr_ret.mean() > 0 and s_tr < tr_ret.sum() else "",
            )
        else:
            st.info("No trades were triggered with these settings.")

    elif v == "scoreboard":
        sb = c_scoreboard(prices, cost, rf)
        metric = st.radio("Compare by", ["Total return", "Sharpe", "Max drawdown", "CAGR"], key="p_sb_metric", horizontal=True)
        piv = sb.pivot(index="Strategy", columns="Bank", values=metric).reindex(["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
        st.dataframe(pnl_table(piv, "{:.2f}" if metric == "Sharpe" else "{:.1%}"), width="stretch")
        rules = piv.drop(index="Buy & Hold")
        top = rules.stack().idxmax()
        wins = int((rules.max() > piv.loc["Buy & Hold"]).sum())
        show_v = (lambda x: f"{x:.2f}") if metric == "Sharpe" else (lambda x: f"{x:.1%}")
        insight(
            "Which strategy came out on top?",
            [
                f"Best result: <b>{top[0]}</b> on <b>{top[1]}</b> ({metric.lower()} <b>{show_v(rules.loc[top])}</b>).",
                f"At least one strategy beat buy-and-hold on <b>{wins} of {len(piv.columns)}</b> banks.",
            ],
            "Green is above zero and red is below; stronger colour means a bigger number. "
            "The best of many combinations is partly luck, so don't read it as a forecast.",
        )
        hold = piv.loc["Buy & Hold"]
        bank_t = top[1]
        meaning = {
            "Total return": "the whole gain or loss from the first day to the last",
            "Sharpe": "the return above a risk-free deposit for each unit of swing",
            "Max drawdown": "the deepest fall from a high, so the number closest to zero is best",
            "CAGR": "the steady yearly growth rate that gives the same final amount",
        }[metric]
        p_a, p_b = float(prices[bank_t].iloc[0]), float(prices[bank_t].iloc[-1])
        explain(
            "What is happening in this table",
            [
                f"Each row is a trading rule and each column is a bank. The app tests every rule on every bank and fills in the <b>{metric.lower()}</b>: {meaning}.",
                "Look down one column to see which rule suited that bank. The top row, <b>Buy &amp; Hold</b>, is the one to beat, because it needs no work at all.",
                "Every rule uses its standard settings here, so moving the sliders in Strategy settings changes the other pages but not this table.",
            ],
            [
                (f"Buy and hold, {bank_t}", f"last price ₹{p_b:,.2f} ÷ first price ₹{p_a:,.2f} − 1 = <b>{p_b / p_a - 1:+.1%}</b>")
                if metric == "Total return" and abs(p_b / p_a - 1 - hold[bank_t]) < 0.01 else None,
            ] + [
                (b_, f"best rule {rules[b_].idxmax()} {show_v(rules[b_].max())} against holding {show_v(hold[b_])}: <b>{'beats it' if rules[b_].max() > hold[b_] else 'does not beat it'}</b>")
                for b_ in piv.columns if rules[b_].notna().any()
            ],
        )

    elif v == "heatmap":
        grid = c_grid(price, cost, rf, years)
        cells = grid.astype(float).stack().dropna()
        if len(cells):
            HEAT = ("#CDEBE8", "#58B5B0", "#07484E")  # weakest, middle, strongest third
            lo_, hi_ = cells.quantile([1 / 3, 2 / 3])
            val = grid.to_numpy(dtype=float)
            band_ = np.where(np.isnan(val), np.nan, (val > lo_).astype(float) + (val > hi_))
            third = lambda k: cells[(cells <= lo_) if k == 0 else (cells > hi_) if k == 2 else (cells > lo_) & (cells <= hi_)]
            rng = [f"{third(k).min():.2f} to {third(k).max():.2f}" if len(third(k)) else "none" for k in range(3)]
            names = ["Weakest third", "Middle third", "Strongest third"]
            fig = go.Figure(go.Heatmap(
                z=band_, x=list(grid.columns), y=list(grid.index), zmin=-0.5, zmax=2.5, xgap=2, ygap=2,
                colorscale=[[0, HEAT[0]], [1 / 3, HEAT[0]], [1 / 3, HEAT[1]], [2 / 3, HEAT[1]], [2 / 3, HEAT[2]], [1, HEAT[2]]],
                text=[["" if np.isnan(c) else f"{c:.2f}" for c in row] for row in val], texttemplate="%{text}", textfont=dict(size=13),
                hovertemplate="Short average: %{y} days<br>Long average: %{x} days<br>Sharpe: %{text}<extra></extra>", hoverongaps=False,
                colorbar=dict(title="Sharpe", tickvals=[0, 1, 2], ticktext=[f"<b>{n}</b><br>{r}" for n, r in zip(names, rng)], ticks="", thickness=18, len=0.7),
            ))
            fig.update_layout(title=f"{bank}: Sharpe ratio for each SMA pair")
            fig.update_xaxes(title="Long average (days)", tickvals=list(grid.columns))
            fig.update_yaxes(title="Short average (days)", tickvals=list(grid.index), autorange="reversed")
            chart(fig, 500)
            best_s, best_l = cells.idxmax()
            bs, bl = sorted((best_s, best_l))
            insight(
                "Which settings worked best?",
                [
                    f"The best pair was a <b>{bs}-day</b> and <b>{bl}-day</b> average, with a Sharpe of <b>{cells.max():.2f}</b>.",
                    f"Across all pairs the Sharpe ran from {cells.min():.2f} to {cells.max():.2f}, "
                    f"and <b>{(cells > 0).mean():.0%}</b> of pairs were above zero.",
                ],
                "Look for a large dark block. One dark cell surrounded by light ones is probably a fluke.",
            )
            pos_b, _ = an.generate_signals(price, "SMA Crossover", {"short": int(bs), "long": int(bl)})
            bt_b = an.backtest(price, pos_b, cost, rf)
            explain(
                "What is happening in this heat map",
                [
                    "The SMA strategy needs two numbers: a short average and a long average. This page tries <b>every pair</b> to see whether the result depends on which you pick.",
                    "Pick a row (short average) and a column (long average). The cell where they meet is the <b>Sharpe ratio</b> of trading with that pair: "
                    "the return above a risk-free deposit for each unit of swing.",
                    "Empty cells are pairs that were skipped, because the short average must be shorter than the long one.",
                ],
                [
                    ("How many tests", f"{grid.shape[0]} short × {grid.shape[1]} long = {grid.size} pairs, less {grid.size - len(cells)} skipped = <b>{len(cells)} full backtests</b>"),
                    sharpe_work(bt_b["equity"], float(cells.max()), f"Best cell, {bs} and {bl} days"),
                    ("How the shades are set", f"sort all {len(cells)} Sharpe ratios and cut the list into three equal groups, at <b>{lo_:.2f}</b> and <b>{hi_:.2f}</b>"),
                ],
                [
                    (key_box(HEAT[2]), "Dark teal", f"strongest third of pairs, Sharpe {rng[2]}."),
                    (key_box(HEAT[1]), "Medium teal", f"middle third, Sharpe {rng[1]}."),
                    (key_box(HEAT[0]), "Light teal", f"weakest third, Sharpe {rng[0]}."),
                ],
                ("<b>Take care:</b> the shades rank the pairs against each other. In this window some dark cells are still below zero, so even those pairs did worse than a risk-free deposit."
                 if len(third(2)) and third(2).min() < 0 else
                 "The shades rank the pairs against each other. Light only means weaker than the other pairs here. A pair did worse than a risk-free deposit when its number is below zero."),
                keys_title="What the three shades mean",
            )


# ===========================================================================
# 1Y vs 5Y
# ===========================================================================
def page_compare(v: str):
    if v == "risk":
        cols = ["CAGR", "Ann. volatility", "Sharpe ratio", "Max drawdown"]
        comp = pd.concat({k: c_stats(df, rf)[cols] for k, df in data_by_period.items()}, axis=1)
        st.dataframe(
            style(
                comp,
                pct_cols=[c for c in comp.columns if c[1] != "Sharpe ratio"],
                num_cols=[c for c in comp.columns if c[1] == "Sharpe ratio"],
            ),
            width="stretch",
        )
        cg = pd.DataFrame({k: c_stats(df, rf)["CAGR"] for k, df in data_by_period.items()})
        fig = px.bar(
            cg.reset_index(names="Bank").melt(id_vars="Bank", var_name="Window", value_name="CAGR"),
            x="Bank",
            y="CAGR",
            color="Window",
            barmode="group",
            text_auto=".0%",
            title="CAGR: 1 Year vs 5 Years",
            color_discrete_sequence=[TEAL, INDIGO],
        )
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        k1, k5 = list(cg.columns)
        insight(
            "Is the last year typical?",
            [
                f"Over 1 year <b>{cg[k1].idxmax()}</b> led ({cg[k1].max():+.1%}); over 5 years it was "
                f"<b>{cg[k5].idxmax()}</b> ({cg[k5].max():+.1%} a year).",
                f"<b>{int((cg[k1] > cg[k5]).sum())} of {len(cg)}</b> banks grew faster in the last year than their 5-year average.",
            ],
            "CAGR is growth per year, so the two windows can be compared directly.",
        )

    elif v == "weights":
        pw = {k: c_portfolio(df, rf, 1.0, 1000) for k, df in data_by_period.items()}
        w = pd.concat({k: r["weights"] for k, r in pw.items()}, axis=1)
        st.dataframe(style(w, pct_cols=w.columns), width="stretch")
        ms = pd.DataFrame({k: r["weights"]["Max Sharpe"] for k, r in pw.items()})
        fig = px.bar(
            ms.reset_index(names="Bank").melt(id_vars="Bank", var_name="Window", value_name="Weight"),
            x="Bank",
            y="Weight",
            color="Window",
            barmode="group",
            text_auto=".0%",
            title="Max-Sharpe weights",
            color_discrete_sequence=[TEAL, INDIGO],
        )
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        k1, k5 = list(ms.columns)
        shift = (ms[k1] - ms[k5]).abs()
        insight(
            "How stable is the best portfolio?",
            [
                f"Switching from 5 years of data to 1 year moves <b>{shift.sum() / 2:.0%}</b> of the money to different banks.",
                f"The biggest change is <b>{shift.idxmax()}</b>: {ms.loc[shift.idxmax(), k5]:.0%} on 5-year data, "
                f"{ms.loc[shift.idxmax(), k1]:.0%} on 1-year data.",
            ],
            "Large shifts mean the optimiser is sensitive to the period you feed it.",
        )
        def solo(k):
            mu_, sd_ = pw[k]["mu"], np.sqrt(np.diag(pw[k]["cov"]))
            return (mu_ - rf) / sd_, mu_, pd.Series(sd_, index=mu_.index)
        work, neg = [], []
        for k in (k1, k5):
            sh_, mu_, sd_ = solo(k)
            b_ = sh_.idxmax()
            work.append((f"{k}: Sharpe of each bank on its own", ", ".join(f"{i} {x:.2f}" for i, x in sh_.items())))
            work.append((f"{k}: highest, {b_}", f"(return {mu_[b_]:.1%} − risk-free {rf:.1%}) ÷ volatility {sd_[b_]:.1%} = <b>{sh_[b_]:.2f}</b>"))
            if sh_.max() < 0:
                neg.append(k.lower())
        parts = " + ".join(f"{x:.0%}" for x in shift)
        explain(
            "What is happening on this page",
            [
                "The table shows how to split ₹100 between the banks in three ways. <b>Max Sharpe</b> aims for the most return per unit of risk. "
                "<b>Min Variance</b> aims for the smallest swings. <b>Equal Weight</b> gives every bank the same share.",
                "The chart shows only the Max Sharpe split, once using the last year of prices and once using five years. "
                "If the bars for the two windows differ a lot, the \"best\" portfolio depends on the period you look at.",
                "A bar of 100% means the calculation put everything in one bank. That is the best answer on past data, but it has no diversification.",
            ],
            work + [("Money that changes banks", f"half of the total change = ({parts}) ÷ 2 = <b>{shift.sum() / 2:.0%}</b>")],
            note=(f"Over {' and '.join(neg)}, every bank has a negative Sharpe, so none of them beat a risk-free deposit. Max Sharpe then picks the least bad bank, not a good one."
                  if neg else ""),
        )

    elif v == "ardl":
        rows = []
        with st.spinner("Fitting ARDL for every bank in both windows…"):
            for dep_b in BANKS:
                ex = tuple(b for b in BANKS if b != dep_b)[:MAX_ARDL_X]
                for k, df in data_by_period.items():
                    try:
                        o = c_ardl(an.log_returns(df) * 100, dep_b, ex, 3, 3, "aic")
                        nsig = int(((o["coefs"]["p-value"] < 0.05) & (o["coefs"].index != "const")).sum())
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": "(" + ", ".join(str(int(x)) for x in o["order"]) + ")", "R²": o["r2"], "AIC": o["aic"], "Significant terms": nsig})
                    except Exception as e:
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": f"error: {e}"})
        ac = pd.DataFrame(rows)
        if len(BANKS) > MAX_ARDL_X + 1:
            st.caption(f"Each model uses the first {MAX_ARDL_X} other banks in your list as explanatory variables.")
        st.dataframe(style(ac.set_index(["Dependent", "Window"]), num_cols=["R²", "AIC"]), width="stretch")
        if "R²" in ac.columns and ac["R²"].notna().any():
            r2 = ac.dropna(subset=["R²"]).copy()
            fig = px.bar(r2, x="Dependent", y="R²", color="Window", barmode="group", text_auto=".2f",
                         title="Share of daily moves each model explains (R²)", color_discrete_sequence=[TEAL, INDIGO])
            fig.update_layout(xaxis_title="", yaxis_range=[0, 1])
            chart(fig, 380)
            hi = r2.loc[r2["R²"].idxmax()]
            insight(
                "Which bank is easiest to explain?",
                [
                    f"<b>{hi['Dependent']}</b> over {hi['Window'].lower()}: its own past and the other banks explain "
                    f"<b>{hi['R²']:.0%}</b> of its daily moves.",
                ],
                "R² runs from 0 to 1. AIC should only be compared between models fitted on the same window.",
            )
            low = r2.loc[r2["R²"].idxmin()]
            ex = tuple(b for b in BANKS if b != hi["Dependent"])[:MAX_ARDL_X]
            o = c_ardl(an.log_returns(data_by_period[hi["Window"]]) * 100, hi["Dependent"], ex, 3, 3, "aic")
            lag_w = lambda x, own: ("not used" if own else "same day only") if x == 0 else ("" if own else "same day and ") + ("previous day" if x == 1 else f"previous {x} days")
            ords = [int(x) for x in o["order"]]
            decode = "; ".join([f"{ords[0]} = own past, {lag_w(ords[0], True)}"] + [f"{x} = {b_}, {lag_w(x, False)}" for b_, x in zip(ex, ords[1:])])
            f_ = o["fit"].astype(float).dropna()
            sse, sst = float((f_["Residual"] ** 2).sum()), float(((f_["Actual"] - f_["Actual"].mean()) ** 2).sum())
            explain(
                "What is happening on this page",
                [
                    "Each row is one ARDL model. It tries to explain a bank's daily return from that bank's own past returns and from the returns of the other banks. "
                    "The app fits it once on 1 year and once on 5 years of data.",
                    "The bars show <b>R²</b>, the share of the daily ups and downs the model explains. Taller means the bank moves more closely with the others.",
                    f"<b>{low['Dependent']}</b> over {low['Window'].lower()} is the lowest at {low['R²']:.0%}, so {1 - low['R²']:.0%} of its moves come from something these banks do not explain.",
                    "<b>Significant terms</b> counts how many parts of the model have a p-value below 0.05, so are unlikely to be there by chance.",
                ],
                [
                    (f"Reading the order of {hi['Dependent']}, {hi['Window'].lower()}: {hi['ARDL order']}", decode),
                    (f"R² of {hi['Dependent']}, {hi['Window'].lower()}", f"1 − (squared misses ÷ total squared movement) = 1 − ({sse:,.1f} ÷ {sst:,.1f}) = <b>{1 - sse / sst:.2f}</b>")
                    if sst and abs(1 - sse / sst - hi["R²"]) < 0.01 else None,
                    ("How the order is chosen", "the app fits many lag combinations and keeps the one with the <b>lowest AIC</b>. AIC rewards a close fit and penalises extra terms"),
                ],
            )

    elif v == "trading":
        tables = {}
        for k, df in data_by_period.items():
            tables[k] = (
                c_scoreboard(df, 15.0, rf)
                .pivot(index="Strategy", columns="Bank", values="Total return")
                .reindex(["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
            )
        c1, c2 = st.columns(2)
        for col, (k, t) in zip((c1, c2), tables.items()):
            col.markdown(f"**{k}**")
            col.dataframe(pnl_table(t), width="stretch")
        beat = {k: int((t.drop(index="Buy & Hold").max() > t.loc["Buy & Hold"]).sum()) for k, t in tables.items()}
        insight(
            "Do the strategies hold up over time?",
            [
                "Banks where at least one strategy beat buy-and-hold: "
                + ", ".join(f"<b>{n} of {len(BANKS)}</b> over {k.lower()}" for k, n in beat.items()) + ".",
            ],
            "Total return over the whole window, after 15 bps cost per trade. The two tables cover different lengths of time, "
            "so compare each strategy with Buy & Hold in its own table.",
        )
        work, plus = [], {}
        for k, t in tables.items():
            hold, rules_ = t.loc["Buy & Hold"], t.drop(index="Buy & Hold")
            plus[k] = int((rules_.max() > 0).sum())
            b_ = (rules_.max() - hold).idxmax()
            p_a, p_b = float(data_by_period[k][b_].iloc[0]), float(data_by_period[k][b_].iloc[-1])
            if abs(p_b / p_a - 1 - hold[b_]) < 0.01:
                work.append((f"{k}: holding {b_}", f"₹{p_b:,.2f} ÷ ₹{p_a:,.2f} − 1 = <b>{p_b / p_a - 1:+.1%}</b>"))
            work.append((f"{k}: best rule on {b_}", f"{rules_[b_].idxmax()} {rules_[b_].max():+.1%} − holding ({hold[b_]:+.1%}) = <b>{(rules_[b_].max() - hold[b_]) * 100:+.1f} percentage points</b>"))
        explain(
            "What is happening on this page",
            [
                "Both tables show the same thing: the total return of each trading rule on each bank. The left one covers the last year, the right one the last five years.",
                "Green is a gain and red is a loss. A darker shade is a bigger move, measured within its own table, so do not compare shades between the two.",
                "Compare each number with the <b>Buy &amp; Hold</b> row above it. Beating that row does not always mean making money. "
                + " ".join(f"Over {k.lower()}, {beat[k]} of {len(BANKS)} banks had a rule that beat holding, and {n} had a rule with a gain." for k, n in plus.items()),
            ],
            work,
            note="Rules that can move to cash tend to look good when prices fall, because they skip part of the fall. When prices rise for years, the same habit makes them miss much of the gain.",
        )


# ===========================================================================
# MARKET & NIFTY
# ===========================================================================
def quote_card(lab: str, name: str, row, spark: pd.Series | None, money: bool = True) -> str:
    up = row["pct"] >= 0
    px_ = f"₹{row['last']:,.2f}" if money else f"{row['last']:,.2f}"
    rng = ""
    if np.isfinite(row.get("high", np.nan)) and np.isfinite(row.get("low", np.nan)) and row["high"] > row["low"]:
        pos = (row["last"] - row["low"]) / (row["high"] - row["low"]) * 100
        rng = (
            f'<div class="mk-range"><span>{row["low"]:,.1f}</span><div class="mk-rbar"><i style="left:{pos:.0f}%"></i>'
            f'</div><span>{row["high"]:,.1f}</span></div>'
        )
    col = color_map.get(lab, "#5b6b7a")
    sp = sparkline(spark.dropna(), up, color=col) if spark is not None and spark.dropna().shape[0] > 3 else ""
    return (
        f'<div class="tick" style="--c:{col}"><div class="tick-top"><div class="tick-sym">{lab}</div>'
        f'<span class="tick-pill {"up" if up else "down"}">{"▲" if up else "▼"} {row["pct"]:+.2%}</span></div><div class="tick-name">{name}</div>'
        f'<div class="tick-px">{px_}</div><div class="mk-chg {"pos" if up else "neg"}">{row["chg"]:+,.2f} today</div>'
        f'{sp}{rng}</div>'
    )


def page_market(v: str):
    if v == "value":
        page_value()
        return
    if v == "live":
        is_open, now = market_status()
        st.markdown(
            '<div class="sec-note">NSE trading hours: 9:15 am – 3:30 pm IST, Mon–Fri. Prices refresh every 60 seconds.</div>',
            unsafe_allow_html=True,
        )

        @st.fragment(run_every=60)
        def live_board():
            bank_syms = {b: ticker_of(b) for b in BANKS}
            iq, src = get_quotes(INDICES)
            bq, _ = get_quotes(bank_syms)
            try:
                intr = fetch_intraday(tuple(list(INDICES.values()) + list(bank_syms.values())))
                inv = {**{v_: k for k, v_ in INDICES.items()}, **{v_: k for k, v_ in bank_syms.items()}}
                intr = intr.rename(columns=inv)
            except Exception:
                intr = None

            def spark_for(lab):
                if intr is not None and lab in intr.columns and intr[lab].dropna().shape[0] > 3:
                    return intr[lab]
                if lab in prices_all.columns:
                    return prices_all[lab].iloc[-60:]
                if bench_all is not None and lab in bench_all.columns:
                    return bench_all[lab].iloc[-60:]
                return None

            if not iq.empty:
                st.markdown(sec_title("Indices", "activity"), unsafe_allow_html=True)
                cols = st.columns(len(iq), gap="medium")
                for c, (lab, row) in zip(cols, iq.iterrows()):
                    c.markdown(quote_card(lab, "NSE index", row, spark_for(lab), money=False), unsafe_allow_html=True)
            if not bq.empty:
                st.markdown(sec_title("Your banks today", "bank"), unsafe_allow_html=True)
                cols = card_columns(len(bq))
                for c, (lab, row) in zip(cols, bq.iterrows()):
                    c.markdown(quote_card(lab, BANK_NAMES.get(lab, ""), row, spark_for(lab)), unsafe_allow_html=True)

        live_board()

        st.markdown(sec_title("Bank sector heatmap", "grid", style_="margin-top:18px"), unsafe_allow_html=True)

        @st.fragment(run_every=120)
        def heatmap():
            uq, src = get_quotes(BANK_UNIVERSE)
            if src != "live" or len(uq) < 6:
                st.info("The sector heatmap needs live data from Yahoo Finance.")
                return
            df = uq.reset_index(names="Name")
            df["Bank"] = df["Name"].map(lambda n: BANK_UNIVERSE[n].replace(".NS", ""))
            df["Group"] = np.where(df["Bank"].isin(PSU_BANKS), "Public sector banks", "Private banks")
            df["pct100"] = df["pct"] * 100
            df["size"] = 1
            fig = px.treemap(
                df,
                path=[px.Constant("Indian banks"), "Group", "Bank"],
                values="size",
                color="pct100",
                color_continuous_scale=DIVERGING,
                color_continuous_midpoint=0,
                custom_data=["pct100", "Name"],
                title="Today's % change across Indian banks",
            )
            fig.update_traces(
                texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%",
                textfont_size=14,
                hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[0]:+.2f}%<extra></extra>",
            )
            chart(fig, 520)

        heatmap()

    elif v in ("vs_nifty", "beta"):
        if not BENCH_OPTS:
            st.warning("NIFTY data isn't available right now.")
            return
        bname = st.radio("Compare with", BENCH_OPTS, key="p_bench", horizontal=True)
        b = bench[bname].dropna()
        common = prices.index.intersection(b.index)
        P, B = prices.loc[common], b.loc[common]

        if v == "vs_nifty":
            rb, bb = P / P.iloc[0] * 100, B / B.iloc[0] * 100
            fig = go.Figure()
            for c in BANKS:
                fig.add_trace(go.Scatter(x=rb.index, y=rb[c], name=c, line=dict(color=color_map[c], width=2)))
            fig.add_trace(go.Scatter(x=bb.index, y=bb, name=bname, line=dict(color="#0b192c", width=3.5, dash="dash")))
            fig.update_layout(title=f"Your banks vs {bname} — {period_label} (start = 100)", hovermode="x unified")
            chart(fig, 460)
            end_b, end_i = rb.iloc[-1] / 100 - 1, bb.iloc[-1] / 100 - 1
            lead = (end_b - end_i).sort_values(ascending=False)
            insight(
                f"Did the banks beat {bname}?",
                [
                    f"<b>{int((lead > 0).sum())} of {len(BANKS)}</b> banks beat {bname}, which returned <b>{end_i:+.1%}</b>.",
                    f"Strongest: <b>{lead.index[0]}</b> ({lead.iloc[0] * 100:+.0f} points against the index). "
                    f"Weakest: <b>{lead.index[-1]}</b> ({lead.iloc[-1] * 100:+.0f} points).",
                ],
                "Every line starts at 100. The dashed line is the index, so anything above it did better than the market.",
            )
        else:
            bt = an.beta_table(P.pct_change().dropna(), B.pct_change().dropna(), rf)
            order = bt["Beta"].astype(float).sort_values()
            fig = go.Figure(go.Bar(x=order.values, y=order.index, orientation="h", text=[f"{x:.2f}" for x in order],
                                   textposition="outside", cliponaxis=False, width=0.55,
                                   marker_color=[color_map.get(b_, MUTED) for b_ in order.index]))
            fig.add_vline(x=1, line_dash="dash", line_color=INK, annotation_text=f"{bname} = 1", annotation_position="top")
            fig.update_layout(title=f"Beta against {bname}", xaxis_title="", yaxis_title="")
            chart(fig, 340)
            st.dataframe(
                bt.style.format(
                    {
                        "Beta": "{:.2f}",
                        "Alpha (ann.)": "{:+.1%}",
                        "Correlation": "{:.2f}",
                        "R²": "{:.2f}",
                        "Tracking error": "{:.1%}",
                        "Information ratio": "{:.2f}",
                        "Upside capture": "{:.0%}",
                        "Downside capture": "{:.0%}",
                    }
                ),
                width="stretch",
            )
            al = bt["Alpha (ann.)"].astype(float)
            insight(
                "How strongly do they follow the market?",
                [
                    f"<b>{order.index[-1]}</b> is the most sensitive: when {bname} moves 1%, it has moved about "
                    f"<b>{order.iloc[-1]:.2f}%</b> on average. <b>{order.index[0]}</b> is the least ({order.iloc[0]:.2f}%).",
                    f"Highest alpha: <b>{al.idxmax()}</b> at <b>{al.max():+.1%}</b> a year beyond what its beta explains.",
                ],
                "Beta above 1 means bigger swings than the index. Alpha is the return left over after allowing for beta.",
            )

    elif v == "returns":
        data = prices_all.copy()
        if "NIFTY 50" in BENCH_OPTS:
            data["NIFTY 50"] = bench_all["NIFTY 50"]
        cal = an.calendar_returns(data)
        yr_num = [int(str(i).rstrip("*")) for i in cal.index]
        st.select_slider("Years to show", options=_years, key="p_years")
        y0, y1 = st.session_state.p_years
        sel = cal[[y0 <= y <= y1 for y in yr_num]]
        first_d, last_d = prices_all.index[0], prices_all.index[-1]

        def head(i):
            y = int(str(i).rstrip("*"))
            part = (f"from {first_d:%d %b}" if y == first_d.year and first_d.dayofyear > 10
                    else f"to {last_d:%d %b}" if y == last_d.year and last_d.dayofyear < 360 else "full year")
            return f"<th>{y}<small>{part}</small></th>"

        def cell(x, best):
            if not np.isfinite(x):
                return "<td>–</td>"
            a = 0.10 + 0.75 * min(abs(x) / 0.6, 1)  # full colour from ±60%, so one huge year doesn't wash out the rest
            rgb = "21,128,61" if x >= 0 else "185,28,28"
            return (f'<td class="cell{" best" if best else ""}" style="background:rgba({rgb},{a:.2f});'
                    f'color:{"#ffffff" if x < 0 and a > 0.7 else INK}">{x:+.1%}</td>')

        rows = ""
        for b in sel.columns:
            total = float((1 + sel[b].dropna()).prod() - 1)
            rows += (f'<tr><th><i class="dot" style="background:{color_map.get(b, INK)}"></i>{b}</th>'
                     + "".join(cell(float(sel.loc[y, b]), b in BANKS and sel.loc[y, b] == sel.loc[y, BANKS].max()) for y in sel.index)
                     + f'<td class="sum">{total:+.0%}</td></tr>')
        st.markdown(
            f'<div class="yr-wrap"><table class="yr"><thead><tr><th></th>{"".join(head(i) for i in sel.index)}'
            f"<th>All together</th></tr></thead><tbody>{rows}</tbody></table></div>"
            '<div class="sec-note">Green means the share gained that year, red means it lost. Stronger colour means a bigger move. '
            "The outlined box is the best bank of that year.</div>",
            unsafe_allow_html=True,
        )
        cells = sel[BANKS].stack().dropna()
        if len(cells):
            hi, lo = cells.idxmax(), cells.idxmin()
            clean = lambda y: str(y).rstrip("*")
            bullets = [f"Best: <b>{hi[1]}</b> in {clean(hi[0])} (<b>{cells.max():+.1%}</b>). "
                       f"Worst: <b>{lo[1]}</b> in {clean(lo[0])} (<b>{cells.min():+.1%}</b>)."]
            if "NIFTY 50" in sel:
                won = sel[BANKS].gt(sel["NIFTY 50"], axis=0).sum()
                bullets.append("Years ahead of NIFTY 50: " + ", ".join(f"<b>{b}</b> {n} of {len(sel)}" for b, n in won.items()) + ".")
            insight("Best and worst years", bullets)

        st.markdown('<div class="sec-title2">Pick your own dates</div>'
                    '<div class="sec-note">See what each share returned between any two days.</div>', unsafe_allow_html=True)
        st.date_input("From and to", key="p_dates", min_value=_d0, max_value=_d1, format="DD/MM/YYYY")
        pick = st.session_state.p_dates
        if len(pick) == 2:
            win_ = data.loc[str(pick[0]):str(pick[1])].dropna(how="all")
            if len(win_) > 1:
                ret = (win_.ffill().iloc[-1] / win_.bfill().iloc[0] - 1).sort_values()
                fig = go.Figure(go.Bar(x=ret.values, y=ret.index, orientation="h", width=0.6, text=[f"{x:+.1%}" for x in ret],
                                       textposition="outside", cliponaxis=False,
                                       marker_color=[color_map.get(b, INK) for b in ret.index]))
                fig.update_layout(title=f"Return from {win_.index[0]:%d %b %Y} to {win_.index[-1]:%d %b %Y}", xaxis_tickformat=".0%")
                chart(fig, 120 + 48 * len(ret))
            else:
                st.info("Those dates have fewer than two trading days. Pick a longer period.")
        else:
            st.info("Now pick the end date.")

        ROLL = {"6 months": 126, "1 year": 252, "2 years": 504, "3 years": 756}
        st.markdown('<div class="sec-title2">Rolling returns</div><div class="sec-note">If you had bought on any day and held for this long, '
                    "what would you have earned? This shows whether good results were steady or just lucky timing.</div>", unsafe_allow_html=True)
        st.radio("Holding period", list(ROLL), key="p_roll", horizontal=True)
        roll = data.ffill().pct_change(ROLL[st.session_state.p_roll]).dropna(how="all")
        if len(roll) > 30:
            fig = go.Figure()
            for b in roll.columns:
                fig.add_trace(go.Scatter(x=roll.index, y=roll[b], name=b, mode="lines",
                                         line=dict(color=color_map.get(b, INK), width=2, dash=None if b in color_map else "dash")))
            fig.add_hline(y=0, line_color="#94a3b8")
            fig.update_layout(title=f"Return after holding for {st.session_state.p_roll}", yaxis_tickformat=".0%", hovermode="x unified")
            chart(fig, 440)
            good = (roll[BANKS] > 0).sum() / roll[BANKS].notna().sum()
            insight(
                "How often did holding pay off?",
                ["Share of start dates that ended in profit: " + ", ".join(f"<b>{b}</b> {x:.0%}" for b, x in good.sort_values(ascending=False).items()) + "."],
                "Each point is the return for someone who sold on that date after holding for the chosen period. Below 0% means they lost money.",
            )
        else:
            st.info("There isn't enough price history for that holding period. Pick a shorter one.")

    elif v == "explorer":
        PER = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}
        groups = {
            "My banks": [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"],
            "Largest private": ["HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank"],
            "Largest PSU": ["State Bank of India", "Bank of Baroda", "Punjab National Bank", "Canara Bank"],
            "PSU vs private": ["State Bank of India", "Bank of Baroda", "HDFC Bank", "ICICI Bank"],
        }
        for c, (lab, picks) in zip(st.columns(4), groups.items()):
            c.button(lab, key=f"exp_g_{lab}", on_click=st.session_state.update, args=({"p_exp_banks": picks},), width="stretch")
        c1, c2, c3 = st.columns([3, 1, 1])
        c1.multiselect("Banks to compare", list(BANK_UNIVERSE), key="p_exp_banks", max_selections=8)
        c2.selectbox("Benchmark", list(INDICES), key="p_exp_bench")
        c3.selectbox("Period", list(PER), key="p_exp_per")
        names = st.session_state.p_exp_banks
        if not names:
            st.info("Pick at least one bank.")
            return
        bsym = INDICES[st.session_state.p_exp_bench]
        syms = tuple(BANK_UNIVERSE[n] for n in names) + (bsym,)
        try:
            cl = fetch_closes(syms, PER[st.session_state.p_exp_per])
            src = "live"
        except Exception:
            cl = pd.DataFrame({n.replace(".NS", ""): prices_all[n.replace(".NS", "")] for n in syms if n.replace(".NS", "") in prices_all.columns})
            src = "offline"
        cl = cl.rename(columns=lambda c: c.replace(".NS", "") if c != bsym else st.session_state.p_exp_bench)
        bench_n = st.session_state.p_exp_bench
        # The chosen banks keep their usual colours; other banks take the unused ones
        spare = [c for c in COLORS if c not in color_map.values()] + ["#0369a1", "#a16207", "#be185d", "#334155"]
        extra = [c for c in cl.columns if c not in color_map and c != bench_n]
        cols_ = {**color_map, **{c: spare[i % len(spare)] for i, c in enumerate(extra)}, bench_n: INK}
        cl = cl.ffill().dropna()
        if len(cl) < 30:
            st.info("These banks don't share enough price history for this period. Choose a longer period or fewer banks.")
            return
        rets, yrs = cl.pct_change().dropna(), (cl.index[-1] - cl.index[0]).days / 365.25
        has_b = bench_n in cl.columns
        tb = pd.DataFrame({"Total return": cl.iloc[-1] / cl.iloc[0] - 1})
        tb["Return per year"] = (1 + tb["Total return"]) ** (1 / yrs) - 1
        tb["Volatility"] = rets.std() * np.sqrt(252)
        tb["Sharpe"] = (rets.mean() * 252 - rf) / tb["Volatility"]
        tb["Worst fall"] = cl.apply(an.drawdown_series).min()
        if has_b:
            tb["Beta"] = rets.cov()[bench_n] / rets[bench_n].var()
        bk = tb.drop(index=[bench_n], errors="ignore").sort_values("Total return", ascending=False)
        if bk.empty:
            st.info("No prices are available for these banks right now.")
            return
        name_of = lambda b: SYM_TO_NAME.get(b, b)
        win3 = [("Best return", bk["Total return"].idxmax(), "Total return", "{:+.1%}"),
                ("Best for the risk taken", bk["Sharpe"].idxmax(), "Sharpe", "Sharpe {:.2f}"),
                ("Calmest ride", bk["Volatility"].idxmin(), "Volatility", "{:.1%} volatility"),
                ("Smallest fall", bk["Worst fall"].idxmax(), "Worst fall", "{:.1%} at worst")]
        st.markdown('<div class="kpis">' + "".join(kpi(t, b, f_.format(bk.loc[b, col])) for t, b, col, f_ in win3) + "</div>",
                    unsafe_allow_html=True)

        VIEW = ["Growth", "Risk vs return", "Falls from peak", "Move together?", "Month by month"]
        init("p_exp_view", VIEW[0])
        st.radio("Look at", VIEW, key="p_exp_view", horizontal=True)
        look, per = st.session_state.p_exp_view, st.session_state.p_exp_per

        def lines(df, title, tick=None):
            fig = go.Figure()
            for c in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[c], name=c, mode="lines",
                                         line=dict(color=cols_[c], width=3 if c == bench_n else 2, dash="dash" if c == bench_n else None)))
            fig.update_layout(title=title, hovermode="x unified", yaxis_tickformat=tick)
            chart(fig, 470)

        if look == "Growth":
            lines(cl / cl.iloc[0] * 100, f"Growth of ₹100 over {per}")
            text = [f"<b>{name_of(bk.index[0])}</b> grew the most: ₹100 became <b>₹{100 * (1 + bk['Total return'].iloc[0]):,.0f}</b>.",
                    f"The {bench_n} index turned ₹100 into ₹{100 * (1 + tb.loc[bench_n, 'Total return']):,.0f}, and "
                    f"{int((bk['Total return'] > tb.loc[bench_n, 'Total return']).sum())} of {len(bk)} banks beat it." if has_b else ""]
            how = "Every line starts at 100. The dashed line is the index."
        elif look == "Risk vs return":
            fig = go.Figure()
            for b in tb.index:
                fig.add_trace(go.Scatter(x=[tb.loc[b, "Volatility"]], y=[tb.loc[b, "Return per year"]], mode="markers+text", text=[b],
                                         textposition="top center", name=b, showlegend=False,
                                         marker=dict(size=18, color=cols_[b], symbol="diamond" if b == bench_n else "circle",
                                                     line=dict(color="#ffffff", width=2))))
            fig.update_layout(title=f"Risk against return over {per}", xaxis_title="Volatility per year (risk)", yaxis_title="Return per year",
                              xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            chart(fig, 480)
            text = [f"<b>{name_of(bk['Sharpe'].idxmax())}</b> gave the most return for each unit of risk (Sharpe {bk['Sharpe'].max():.2f})."]
            how = "Up is more return and right is more risk, so the top left is the best place to be."
        elif look == "Falls from peak":
            lines(cl.apply(an.drawdown_series), f"How far below its previous high, over {per}", ".0%")
            text = [f"<b>{name_of(bk['Worst fall'].idxmin())}</b> had the deepest fall ({bk['Worst fall'].min():.0%}); "
                    f"<b>{name_of(bk['Worst fall'].idxmax())}</b> held up best ({bk['Worst fall'].max():.0%})."]
            how = "0% means the share is at its highest price so far. −30% means it is 30% below that high."
        elif look == "Move together?":
            corr = rets.corr()
            chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Teal", zmin=0, zmax=1, aspect="auto",
                            title="Correlation of daily moves"), 460)
            pr = corr.loc[bk.index, bk.index].where(np.triu(np.ones((len(bk), len(bk)), dtype=bool), 1)).stack().dropna()
            text = [f"Least alike: <b>{pr.idxmin()[0]} and {pr.idxmin()[1]}</b> ({pr.min():.2f}). Holding both spreads risk best." if len(pr)
                    else "Add a second bank to see how closely they move together."]
            how = "1 means they always move together. Lower numbers mean better diversification."
        else:
            mo = cl.resample("ME").last().pct_change().dropna().tail(12)
            fig = px.imshow(mo.T * 100, text_auto=".1f", aspect="auto", color_continuous_scale=DIVERGING, color_continuous_midpoint=0,
                            title="Return in each of the last 12 months (%)")
            fig.update_xaxes(tickvals=list(mo.index), ticktext=[f"{d:%b %y}" for d in mo.index], title="")
            fig.update_yaxes(title="")
            fig.update_layout(coloraxis_showscale=False)
            fig.update_traces(xgap=4, ygap=4)
            chart(fig, 130 + 46 * len(cl.columns))
            up = (mo[bk.index] > 0).sum()
            text = [f"<b>{name_of(up.idxmax())}</b> rose in <b>{up.max()} of the last {len(mo)}</b> months, more than any other bank here."
                    if (up == up.max()).sum() == 1 else f"The most consistent banks rose in <b>{up.max()} of the last {len(mo)}</b> months."]
            how = "Green months gained and red months lost. The latest month may be incomplete."
        insight("What this shows", text, how)

        st.markdown('<div class="sec-title2">All the numbers side by side</div>', unsafe_allow_html=True)
        show = tb.loc[list(bk.index) + ([bench_n] if has_b else [])]
        pct = [c for c in show.columns if c not in ("Sharpe", "Beta")]
        st.dataframe(show.style.format({**{c: "{:.1%}" for c in pct}, "Sharpe": "{:.2f}", "Beta": "{:.2f}"}), width="stretch")
        st.download_button("Download these prices", cl.to_csv().encode(), "bank_comparison.csv", "text/csv", icon=":material/download:")

    elif v == "chart":
        PER = {"6 months": "6mo", "1 year": "1y", "2 years": "2y", "5 years": "5y"}
        opts = list(INDICES) + list(BANK_UNIVERSE)
        if st.session_state.p_cs_sym not in opts:
            st.session_state.p_cs_sym = opts[0]
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.selectbox("Stock or index", opts, key="p_cs_sym")
        c2.selectbox("Period", list(PER), key="p_cs_per")
        c3.radio("Candles", ["Daily", "Weekly"], key="p_cs_int", horizontal=True)
        name = st.session_state.p_cs_sym
        sym = INDICES.get(name, BANK_UNIVERSE.get(name))
        weekly = st.session_state.p_cs_int == "Weekly"
        try:
            df = fetch_ohlc(sym, PER[st.session_state.p_cs_per], "1wk" if weekly else "1d")
        except Exception:
            df = None
        if df is None or len(df) < 5:
            st.warning("Live candlestick data isn't available right now.")
            return
        unit = "week" if weekly else "day"
        cndl = lambda c: (f'<svg viewBox="0 0 26 30" width="26" height="30"><line x1="13" y1="1" x2="13" y2="29" stroke="{c}" stroke-width="2"/>'
                          f'<rect x="7" y="8" width="12" height="14" rx="2" fill="{c}"/></svg>')
        wave = lambda c: (f'<svg viewBox="0 0 26 30" width="26" height="30"><path d="M1 21 C8 4, 15 27, 25 10" fill="none" stroke="{c}" '
                          'stroke-width="3" stroke-linecap="round"/></svg>')
        st.markdown(
            '<div class="ckey">'
            f'<div>{cndl(GAIN)}<span><b>Green candle</b>The price closed higher than it opened that {unit}.</span></div>'
            f'<div>{cndl(LOSS)}<span><b>Red candle</b>The price closed lower than it opened that {unit}.</span></div>'
            f'<div>{wave(TEAL)}<span><b>Teal line: 20-{unit} average</b>The average price of the last 20 {unit}s. Shows the recent trend.</span></div>'
            f'<div>{wave(AMBER)}<span><b>Orange line: 50-{unit} average</b>The average of the last 50 {unit}s. Slower, so it shows the bigger trend.</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        has_vol = float(df["Volume"].fillna(0).sum()) > 0
        fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[0.76, 0.24] if has_vol else [1.0])
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=name,
                increasing=dict(line_color=GAIN, fillcolor=GAIN),
                decreasing=dict(line_color=LOSS, fillcolor=LOSS),
                showlegend=False,
            ), 1, 1,
        )
        for n, c in ((20, TEAL), (50, AMBER)):
            if len(df) > n:
                fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(n).mean(), name=f"{n}-{unit} avg", mode="lines",
                                         line=dict(color=c, width=2)), 1, 1)
        if has_vol:
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", showlegend=False, marker_line_width=0,
                                 marker_color=np.where(df["Close"] >= df["Open"], "#a5d6bb", "#f0b4ae")), 2, 1)
            fig.update_yaxes(title_text="Volume", nticks=3, row=2, col=1)
        fig.update_xaxes(rangeslider_visible=False)
        fig.update_layout(title=f"{name}, {st.session_state.p_cs_int.lower()} candles", bargap=0.2)
        chart(fig, 600)
        last_, first_ = float(df["Close"].iloc[-1]), float(df["Close"].iloc[0])
        ma20 = float(df["Close"].rolling(20).mean().iloc[-1]) if len(df) > 20 else np.nan
        ma50 = float(df["Close"].rolling(50).mean().iloc[-1]) if len(df) > 50 else np.nan
        insight(
            "What the candles show",
            [
                f"<b>{name}</b> closed at <b>{last_:,.2f}</b>, {last_ / first_ - 1:+.1%} over {st.session_state.p_cs_per}.",
                (f"That is {abs(last_ / ma50 - 1):.1%} {'above' if last_ >= ma50 else 'below'} its 50-{unit} average."
                 if np.isfinite(ma50) else ""),
                (f"The teal line is {'above' if ma20 >= ma50 else 'below'} the orange one, so the recent trend is "
                 f"<b>{'stronger' if ma20 >= ma50 else 'weaker'}</b> than the longer one. Traders watch for the moment the two cross."
                 if np.isfinite(ma50) else ""),
                f"Highest price in this period: {df['High'].max():,.2f}. Lowest: {df['Low'].min():,.2f}.",
            ],
            "The thick part of a candle runs from the opening to the closing price. The thin line reaches that period's high and low. "
            "The bars underneath show how many shares were traded.",
        )


# ===========================================================================
# RESEARCH & ALERTS
# ===========================================================================
POS_WORDS = {
    "surge", "surges", "jump", "jumps", "rise", "rises", "rising", "gain", "gains", "rally", "rallies",
    "beat", "beats", "upgrade", "upgrades", "upgraded", "record", "strong", "stronger", "growth", "grows",
    "higher", "outperform", "outperforms", "bullish", "soar", "soars", "climb", "climbs", "boost", "boosts",
    "approval", "approves", "robust", "improve", "improves", "improved", "recovery", "recovers", "profit",
    "profits", "buy", "dividend", "expands", "expansion", "upside", "positive", "top", "best", "high",
}
NEG_WORDS = {
    "fall", "falls", "falling", "drop", "drops", "slump", "slumps", "decline", "declines", "loss",
    "losses", "plunge", "plunges", "downgrade", "downgrades", "downgraded", "weak", "weaker", "miss",
    "misses", "fraud", "penalty", "penalised", "penalized", "fine", "fined", "slip", "slips", "tumble",
    "tumbles", "bearish", "sell", "lower", "concern", "concerns", "probe", "cut", "cuts", "crash", "slide",
    "slides", "warning", "default", "defaults", "npa", "npas", "stress", "risk", "risks", "worst", "low",
    "pressure", "lawsuit", "scam", "negative", "downside",
}


def sentiment(text: str):
    words = _re.findall(r"[a-z]+", (text or "").lower())
    score = sum(w in POS_WORDS for w in words) - sum(w in NEG_WORDS for w in words)
    return ("Positive" if score > 0 else "Negative" if score < 0 else "Neutral"), score


def _statements(sym: str):
    import yfinance as yf
    t, out = yf.Ticker(sym), []
    for get in (lambda: t.income_stmt, lambda: t.balance_sheet):
        try:
            x = get()
            out.append(x if x is not None and len(x) else None)
        except Exception:
            out.append(None)
    return tuple(out)


@st.cache_data(ttl=12 * 3600, show_spinner="Loading each bank's accounts from Yahoo Finance. The first time takes about half a minute…")
def fetch_statements(syms: tuple) -> dict:
    """{symbol: (income statement, balance sheet)}. Raises if nothing loads, so a failure is never remembered."""
    with ThreadPoolExecutor(max_workers=4) as ex:
        got = dict(zip(syms, ex.map(_statements, syms)))
    if not any(a is not None or b is not None for a, b in got.values()):
        raise ValueError("no statements")
    return got


@st.cache_data(ttl=1800, show_spinner="Loading prices…")
def fetch_year(syms: tuple) -> dict:
    """Two years of unadjusted prices with dividends and splits, plus NIFTY 50 for beta."""
    import yfinance as yf
    every = syms + ("^NSEI",)
    raw = yf.download(list(every), period="2y", interval="1d", auto_adjust=False, actions=True, progress=False, threads=False, timeout=20)
    if raw is None or raw.empty:
        raise ValueError("no prices")
    out = {}
    for f in ("Close", "High", "Low", "Volume", "Dividends", "Stock Splits"):
        try:
            out[f] = _field(raw, f, every)
        except Exception:
            out[f] = pd.DataFrame(np.nan, index=out["Close"].index, columns=list(every))
    return out


def _line(df, *names) -> pd.Series:
    """First of these statement rows that exists, oldest year first."""
    for n in names:
        if df is not None and n in df.index:
            row = df.loc[n]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            row = pd.to_numeric(row, errors="coerce").dropna().sort_index()
            if len(row):
                return row
    return pd.Series(dtype=float)


def bank_ratios(sym: str, px_: dict, inc, bal) -> dict:
    """Ratios worked out from prices and the latest annual accounts, the same way for every bank.

    Yahoo's ready-made ratios are often blank on hosted apps, so nothing here depends on them."""
    last = lambda s_: float(s_.iloc[-1]) if len(s_) else np.nan
    div_ = lambda a, b: a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan
    close = px_["Close"][sym].dropna()
    price = last(close)
    yr = close.index[-1] - pd.DateOffset(years=1) if len(close) else None
    within = lambda f: px_[f][sym].loc[yr:].dropna() if yr is not None else pd.Series(dtype=float)
    ni = _line(inc, "Net Income Common Stockholders", "Net Income")
    eq = _line(bal, "Common Stock Equity", "Stockholders Equity")
    ta = _line(bal, "Total Assets")
    sh = _line(bal, "Ordinary Shares Number", "Share Issued")
    if not len(sh):
        sh = _line(inc, "Basic Average Shares", "Diluted Average Shares")
    shares = last(sh)
    if len(sh):
        sp = px_["Stock Splits"][sym].dropna()
        sp = sp[(sp > 0) & (sp.index > pd.Timestamp(sh.index[-1]))]
        shares *= float(sp.prod()) if len(sp) else 1.0
    eps, bv = div_(last(ni), shares), div_(last(eq), shares)
    ret = pd.concat([close, px_["Close"]["^NSEI"]], axis=1, keys=["b", "m"]).dropna().loc[yr:].pct_change().dropna() if len(close) else pd.DataFrame()
    return {
        "Price": price,
        "Mkt cap (₹ cr)": price * shares / 1e7,
        "P/E": div_(price, eps) if eps > 0 else np.nan,
        "P/B": div_(price, bv) if bv > 0 else np.nan,
        "EPS": eps,
        "Book value": bv,
        "Div. yield": div_(float(within("Dividends").sum()), price),
        "ROE": div_(last(ni), last(eq)),
        "ROA": div_(last(ni), last(ta)),
        "Beta": ret["b"].cov(ret["m"]) / ret["m"].var() if len(ret) > 60 else np.nan,
        "Volatility": ret["b"].std() * np.sqrt(252) if len(ret) > 60 else np.nan,
        "1Y return": div_(price, float(close.loc[yr:].iloc[0])) - 1 if len(close) > 200 else np.nan,
        "52W high": float(within("High").max()) if len(within("High")) else np.nan,
        "52W low": float(within("Low").min()) if len(within("Low")) else np.nan,
        "Day change": div_(price, float(close.iloc[-2])) - 1 if len(close) > 1 else np.nan,
        "FY": f"FY{pd.Timestamp(ni.index[-1]):%y}" if len(ni) else "",
    }


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def fetch_dividends(sym: str) -> pd.Series:
    import yfinance as yf
    d = yf.Ticker(sym).dividends
    if d is None:
        raise ValueError("no dividends")
    return d


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news(sym: str) -> list:
    import yfinance as yf
    out = []
    for it in (yf.Ticker(sym).news or []):
        c = it.get("content", it) if isinstance(it, dict) else {}
        title = c.get("title") or it.get("title")
        if not title:
            continue
        link = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or it.get("link") or ""
        src = (c.get("provider") or {}).get("displayName") or it.get("publisher") or "Yahoo Finance"
        out.append({"title": title, "link": link, "source": src, "time": None, "summary": c.get("summary") or ""})
    return out


def _universe_quotes():
    uq, src = get_quotes(BANK_UNIVERSE)
    if uq.empty:
        return uq, src
    uq = uq.copy()
    uq["Bank"] = [BANK_UNIVERSE[n].replace(".NS", "") for n in uq.index]
    uq["Sector"] = np.where(uq["Bank"].isin(PSU_BANKS), "PSU", "Private")
    if "volume" not in uq.columns:
        uq["volume"] = np.nan
    uq["Value (₹ cr)"] = uq["volume"] * uq["last"] / 1e7
    return uq, src


def _mv_rows(df: pd.DataFrame, kind: str, top: float) -> str:
    """Rows for a movers card. The bar compares each bank with the biggest value in the same list."""
    html = ""
    for _, r in df.iterrows():
        x = r["Value (₹ cr)"] if kind == "active" else r["pct"]
        col = INDIGO if kind == "active" else GAIN if x >= 0 else LOSS
        val = f'<span style="color:{INK}">₹{x:,.0f} cr</span>' if kind == "active" else f'<span style="color:{col}">{x:+.2%}</span>'
        html += (
            f'<div class="mv-line"><div class="mv-l1"><b>{r["Bank"]}</b><small>₹{r["last"]:,.2f}, {r["Sector"]}</small>{val}</div>'
            f'<div class="mv-track"><i style="width:{abs(x) / (top or 1) * 100:.0f}%;background:{col}"></i></div></div>'
        )
    return html


def page_research(v: str):
    if v == "movers":
        uq, src = _universe_quotes()
        if uq.empty:
            st.warning("Market movers need live data from Yahoo Finance.")
            return
        if src != "live":
            st.warning("Yahoo Finance isn't responding, so these are the last saved prices for only some banks.")
        g = uq.sort_values("pct", ascending=False)
        act = uq.dropna(subset=["Value (₹ cr)"]).sort_values("Value (₹ cr)", ascending=False)
        ups, downs = g[g["pct"] > 0], g[g["pct"] < 0].iloc[::-1]
        n_up, n_dn, n = len(ups), len(downs), len(uq)
        flat = n - n_up - n_dn
        day = pd.Timestamp(uq["date"].max())
        title = (f"All {n} banks fell" if n_dn == n else f"All {n} banks rose" if n_up == n
                 else f"More banks rose than fell" if n_up > n_dn else "More banks fell than rose" if n_dn > n_up else "An even split")
        sec_avg = uq.groupby("Sector")["pct"].mean()
        tile = lambda lab, x: f'<div>{lab}<b class="{"g" if x >= 0 else "l"}">{x:+.2%}</b></div>'
        st.markdown(
            f'<div class="mood"><div><h3>{title}</h3><p>{day:%A, %d %B %Y}. The average bank moved {uq["pct"].mean():+.2%}.</p>'
            '<div class="mood-bar">'
            + "".join(f'<div style="flex:{k};background:{c}"></div>' for k, c in ((n_up, "#4ade80"), (flat, "#94a3b8"), (n_dn, "#f87171")) if k)
            + f'</div><div class="mood-key"><span class="g">▲ {n_up} up</span>' + (f"<span>{flat} unchanged</span>" if flat else "")
            + f'<span class="l">▼ {n_dn} down</span></div></div><div class="mood-side">'
            + "".join(tile(f"{k} banks, average", x) for k, x in sec_avg.items())
            + tile(f"Best: {g['Bank'].iloc[0]}", g["pct"].iloc[0]) + tile(f"Worst: {g['Bank'].iloc[-1]}", g["pct"].iloc[-1])
            + "</div></div>",
            unsafe_allow_html=True,
        )
        best, best_t, best_s = ((ups.head(5), "Top gainers", "Biggest rises today") if n_up
                                else (g.head(5), "Held up best", "No bank rose today, so these fell the least"))
        worst, worst_t, worst_s = ((downs.head(5), "Top losers", "Biggest falls today") if n_dn
                                   else (g.tail(5).iloc[::-1], "Rose the least", "No bank fell today"))
        top = float(uq["pct"].abs().max())
        c1, c2, c3 = st.columns(3, gap="medium")
        card = lambda t, sub, cls, body: (f'<div class="mv-card"><div class="mv-h {cls}">{t}</div><div class="mv-sub">{sub}</div>{body}</div>')
        c1.markdown(card(best_t, best_s, "up" if n_up else "", _mv_rows(best, "g", top)), unsafe_allow_html=True)
        c2.markdown(card(worst_t, worst_s, "dn" if n_dn else "", _mv_rows(worst, "l", top)), unsafe_allow_html=True)
        if len(act):
            c3.markdown(card("Most traded", "Highest value of shares bought and sold", "",
                             _mv_rows(act.head(5), "active", float(act["Value (₹ cr)"].max()))), unsafe_allow_html=True)
        st.markdown('<div class="sec-title2">Every bank, best to worst</div>'
                    '<div class="sec-note">Bars to the right rose today and bars to the left fell.</div>', unsafe_allow_html=True)

        def rung(r_):
            x = float(r_["pct"])
            w, col = abs(x) / (top or 1) * 50, GAIN if x >= 0 else LOSS
            side = f"left:50%;width:{w:.1f}%" if x >= 0 else f"right:50%;width:{w:.1f}%"
            return (f'<div class="ld"><b>{r_["Bank"]}</b><div class="ld-ax"><i style="{side};background:{col}"></i></div>'
                    f'<em style="color:{col}">{x:+.2%}</em></div>')

        st.markdown('<div class="ladder">' + "".join(rung(r_) for _, r_ in g.iterrows()) + "</div>", unsafe_allow_html=True)

    elif v == "screener":
        st.markdown(
            '<div class="guide"><div class="gt">What is this for?</div>'
            '<div class="guide-row"><span>A screener narrows 23 banks down to the few that fit what you care about. '
            "Pick a goal below and the app does the filtering. It gives you a shortlist to research, not advice on what to buy.</span></div></div>",
            unsafe_allow_html=True,
        )
        syms = tuple(BANK_UNIVERSE.values())
        try:
            px_, accounts = fetch_year(syms), fetch_statements(syms)
        except Exception:
            st.warning("Yahoo Finance didn't send the banks' accounts. This usually clears up within a few minutes.")
            st.button("Try again", key="scr_retry", icon=":material/refresh:")
            return
        df = pd.DataFrame({BANK_UNIVERSE_SYM[s_]: bank_ratios(s_, px_, *accounts[s_]) for s_ in syms}).T
        num = [c for c in df.columns if c != "FY"]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        df["Type"] = ["PSU" if b in PSU_BANKS else "Private" for b in df.index]
        df["Name"] = [SYM_TO_NAME[b] for b in df.index]
        known = df.dropna(subset=["P/E", "P/B", "ROE"], how="all")
        if known.empty:
            st.warning("Prices loaded, but the accounts came back empty. Try again in a few minutes.")
            return

        GOALS = {
            "Show me all": "Every bank, largest first.",
            "Cheaper shares": "P/E and P/B both below the middle bank. You pay less for each rupee of profit and net assets.",
            "Regular income": "Dividend yield above the middle bank. More cash paid out for each rupee invested.",
            "Most profitable": "Return on equity (ROE) above the middle bank. The bank earns more on its owners' money.",
            "Large and steady": "Bigger than the middle bank, with smaller price swings than the middle bank.",
        }
        for k, val in {"p_scr_goal": "Show me all", "p_scr_sec": "All", "p_scr_pe": 0.0, "p_scr_dy": 0.0, "p_scr_roe": 0.0}.items():
            init(k, val)
        ss = st.session_state
        st.radio("What are you looking for?", list(GOALS), key="p_scr_goal", horizontal=True)
        st.markdown(f'<div class="sec-note">{GOALS[ss.p_scr_goal]}</div>', unsafe_allow_html=True)
        with st.expander("Set my own limits"):
            f = st.columns(4)
            f[0].selectbox("Type of bank", ["All", "PSU", "Private"], key="p_scr_sec")
            f[1].number_input("P/E no higher than", 0.0, 200.0, step=1.0, key="p_scr_pe", help="0 means no limit")
            f[2].number_input("Dividend yield at least (%)", 0.0, 20.0, step=0.5, key="p_scr_dy", help="0 means no limit")
            f[3].number_input("ROE at least (%)", 0.0, 50.0, step=1.0, key="p_scr_roe", help="0 means no limit")
        mid = known.median(numeric_only=True)
        goal, keep = ss.p_scr_goal, pd.Series(True, index=known.index)
        order, asc = "Mkt cap (₹ cr)", False
        if goal == "Cheaper shares":
            keep, order, asc = (known["P/E"] <= mid["P/E"]) & (known["P/B"] <= mid["P/B"]), "P/E", True
        elif goal == "Regular income":
            keep, order = (known["Div. yield"] >= mid["Div. yield"]) & (known["Div. yield"] > 0), "Div. yield"
        elif goal == "Most profitable":
            keep, order = known["ROE"] >= mid["ROE"], "ROE"
        elif goal == "Large and steady":
            keep, order, asc = (known["Mkt cap (₹ cr)"] >= mid["Mkt cap (₹ cr)"]) & (known["Volatility"] <= mid["Volatility"]), "Volatility", True
        if ss.p_scr_sec != "All":
            keep &= known["Type"] == ss.p_scr_sec
        if ss.p_scr_pe > 0:
            keep &= known["P/E"] <= ss.p_scr_pe
        if ss.p_scr_dy > 0:
            keep &= known["Div. yield"] * 100 >= ss.p_scr_dy
        if ss.p_scr_roe > 0:
            keep &= known["ROE"] * 100 >= ss.p_scr_roe
        hit = known[keep].sort_values(order, ascending=asc)
        if hit.empty:
            st.info("No bank fits all of this. Loosen a limit, or pick another goal.")
            return

        def why(r_):
            n_ = lambda x, f_: format(x, f_) if np.isfinite(x) else "not available"
            if goal == "Cheaper shares":
                return n_(r_["P/E"], ".1f") + " P/E", f"You pay ₹{n_(r_['P/E'], '.1f')} for each ₹1 of yearly profit. The middle bank costs ₹{mid['P/E']:.1f}."
            if goal == "Regular income":
                return n_(r_["Div. yield"], ".1%") + " yield", f"₹1 lakh of shares paid about {inr(1e5 * r_['Div. yield'])} in dividends over the last year."
            if goal == "Most profitable":
                return n_(r_["ROE"], ".1%") + " ROE", f"It earned ₹{100 * r_['ROE']:.1f} on every ₹100 of owners' money. The middle bank earned ₹{100 * mid['ROE']:.1f}."
            if goal == "Large and steady":
                return n_(r_["Volatility"], ".0%") + " volatility", f"Its price swings less than the middle bank's {mid['Volatility']:.0%}, and it is worth {inr(r_['Mkt cap (₹ cr)'])} crore."
            size = f"{inr(r_['Mkt cap (₹ cr)'])} cr" if np.isfinite(r_["Mkt cap (₹ cr)"]) else "–"
            return size, f"P/E {n_(r_['P/E'], '.1f')}, dividend yield {n_(r_['Div. yield'], '.1%')}, ROE {n_(r_['ROE'], '.1%')}."

        st.markdown(f'<div class="sec-title2">{len(hit)} of {len(known)} banks fit. The top {min(3, len(hit))}:</div><div class="picks">'
                    + "".join('<div class="pick"><h4>{}</h4><small>{} bank</small><div class="pick-n">{}</div><p>{}</p></div>'.format(
                        r_["Name"], r_["Type"], *why(r_)) for _, r_ in hit.head(3).iterrows())
                    + "</div>", unsafe_allow_html=True)
        tbl = hit[["Name", "Type", "Price", "P/E", "P/B", "Div. yield", "ROE", "Mkt cap (₹ cr)", "1Y return"]].copy()
        for c in ("Div. yield", "ROE", "1Y return"):
            tbl[c] = tbl[c] * 100
        tbl["Mkt cap (₹ cr)"] = tbl["Mkt cap (₹ cr)"].round(0)
        nc = st.column_config.NumberColumn
        st.dataframe(
            tbl, width="stretch", hide_index=True, height=min(620, 38 + 35 * len(tbl)),
            column_config={
                "Price": nc("Price (₹)", format="%.2f"),
                "P/E": nc(format="%.1f", help="Price for each ₹1 of yearly profit. Lower is cheaper."),
                "P/B": nc(format="%.2f", help="Price for each ₹1 of net assets. Lower is cheaper."),
                "Div. yield": nc("Dividend yield", format="%.1f%%", help="Dividends paid in the last year, as a share of the price."),
                "ROE": nc(format="%.1f%%", help="Yearly profit as a share of the owners' money. Higher is better."),
                "Mkt cap (₹ cr)": nc(format="localized", help="Total value of the company's shares, in crore."),
                "1Y return": nc("Last year", format="%.1f%%", help="Change in share price over the last year."),
            },
        )
        pts = known.dropna(subset=["P/B", "ROE"])
        if len(pts) > 2:
            fig = go.Figure()
            for lab, grp, c in (("Doesn't fit", pts[~pts.index.isin(hit.index)], "#cbd5e1"), ("Fits your choice", pts[pts.index.isin(hit.index)], TEAL)):
                if len(grp):
                    fig.add_trace(go.Scatter(x=grp["ROE"], y=grp["P/B"], mode="markers+text", text=list(grp.index), name=lab,
                                             textposition="top center", textfont=dict(size=11, color=INK if c == TEAL else MUTED),
                                             marker=dict(size=13, color=c, line=dict(color="#ffffff", width=2))))
            fig.update_layout(title="Are you paying for quality?", xaxis_title="Profitability (ROE)", yaxis_title="Price (P/B)",
                              xaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.16))
            chart(fig, 500)
            insight(
                "How to use the map",
                ["<b>Bottom right is the interesting corner</b>: banks that earn a lot on their money but still have a low price.",
                 "Top right banks are profitable, and the market already charges more for them."],
                "A low price can also be a warning, for example about bad loans. Check the bank's news and accounts before drawing conclusions.",
            )
        gone = [SYM_TO_NAME[b] for b in df.index if b not in known.index]
        st.caption("Ratios are calculated from the latest price and each bank's latest annual accounts."
                   + (f" No accounts were available for {', '.join(gone)}." if gone else ""))

    elif v == "fundamentals":
        opts = list(BANK_UNIVERSE)
        init("p_fund_bank", SYM_TO_NAME.get(BANKS[0], opts[0]))
        st.selectbox("Company", opts, key="p_fund_bank")
        name = st.session_state.p_fund_bank
        sym = BANK_UNIVERSE[name]
        short = sym.replace(".NS", "")
        try:
            px_ = fetch_year((sym,))
        except Exception:
            st.warning("Yahoo Finance isn't responding right now. Try again in a few minutes.")
            st.button("Try again", key="fund_retry", icon=":material/refresh:")
            return
        try:
            inc, bal = fetch_statements((sym,))[sym]
        except Exception:
            inc = bal = None
        try:
            divs = fetch_dividends(sym)
        except Exception:
            divs = None
        r = bank_ratios(sym, px_, inc, bal)
        ok = np.isfinite
        num = lambda x, f_, pre="": pre + format(x, f_) if ok(x) else "–"
        move = r["Day change"]
        st.markdown(
            f'<div class="co-head"><div><div class="co-name">{name}</div>'
            f'<div class="co-sub">NSE: {short}, {"public sector" if short in PSU_BANKS else "private"} bank</div></div>'
            f'<div style="text-align:right"><div class="co-px">{num(r["Price"], ",.2f", "₹")}</div>'
            + (f'<b class="{"pos" if move >= 0 else "neg"}">{"▲" if move >= 0 else "▼"} {abs(move):.2%} on the day</b>' if ok(move) else "")
            + "</div></div>",
            unsafe_allow_html=True,
        )
        lo52, hi52 = r["52W low"], r["52W high"]
        if ok(lo52) and ok(hi52) and hi52 > lo52 and ok(r["Price"]):
            at = min(max((r["Price"] - lo52) / (hi52 - lo52), 0), 1)
            st.markdown(
                f'<div class="range52"><div class="fc-lbl">52-week range: now {at:.0%} of the way from low to high</div>'
                f'<div class="mk-range"><span>₹{lo52:,.2f}</span><div class="mk-rbar"><i style="left:{at * 100:.0f}%"></i></div>'
                f'<span>₹{hi52:,.2f}</span></div></div>',
                unsafe_allow_html=True,
            )
        if not ok(r["ROE"]):
            st.warning("The price loaded, but Yahoo Finance didn't send this bank's accounts, so some boxes show a dash. Try again later.")
        st.markdown(
            '<div class="kpis">'
            + kpi("Market cap", f'{inr(r["Mkt cap (₹ cr)"])} cr' if ok(r["Mkt cap (₹ cr)"]) else "–", "value of all its shares")
            + kpi("P/E", num(r["P/E"], ".1f"), "price ÷ yearly profit per share")
            + kpi("P/B", num(r["P/B"], ".2f"), "price ÷ net assets per share")
            + kpi("EPS", num(r["EPS"], ",.2f", "₹"), "yearly profit per share")
            + kpi("Dividend yield", num(r["Div. yield"], ".2%"), "paid over the last year")
            + kpi("ROE", num(r["ROE"], ".1%"), "profit on owners' money")
            + kpi("ROA", num(r["ROA"], ".2%"), "profit on everything it holds")
            + kpi("Beta", num(r["Beta"], ".2f"), "swings against NIFTY 50, 1 year")
            + "</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="medium")
        ni = _line(inc, "Net Income Common Stockholders", "Net Income") / 1e7
        if len(ni):
            fig = go.Figure(go.Bar(x=[f"FY{pd.Timestamp(d):%y}" for d in ni.index], y=ni.values, width=0.5,
                                   marker_color=[TEAL if x >= 0 else LOSS for x in ni], text=[f"{x:,.0f}" for x in ni],
                                   textposition="outside", cliponaxis=False))
            fig.update_layout(title="Net profit (₹ crore)")
            with c1:
                chart(fig, 360)
        if divs is not None and len(divs):
            dy_ = divs.groupby(pd.DatetimeIndex(divs.index).year).sum().tail(8)
            fig = go.Figure(go.Bar(x=[str(y) for y in dy_.index], y=dy_.values, width=0.5, marker_color=INDIGO,
                                   text=[f"{x:.2f}" for x in dy_], textposition="outside", cliponaxis=False))
            fig.update_xaxes(type="category")
            fig.update_layout(title="Dividend per share by year (₹)")
            with c2:
                chart(fig, 360)
        grew = ni.iloc[-1] / ni.iloc[-2] - 1 if len(ni) > 1 and ni.iloc[-2] > 0 else np.nan
        points = [
            f"At today's price you pay <b>₹{r['P/E']:.1f}</b> for each ₹1 the bank earned in {r['FY']}." if ok(r["P/E"]) else "",
            f"It earned <b>₹{100 * r['ROE']:.1f}</b> on every ₹100 of its owners' money." if ok(r["ROE"]) else "",
            f"Profit {'grew' if grew >= 0 else 'fell'} <b>{abs(grew):.0%}</b> in the latest year." if ok(grew) else "",
            f"₹1 lakh of shares paid about <b>{inr(1e5 * r['Div. yield'])}</b> in dividends over the last year." if ok(r["Div. yield"]) and r["Div. yield"] > 0 else "",
        ]
        if any(points):
            insight("In plain words", points,
                    f"Worked out from the latest price and the bank's {r['FY'] or 'latest'} annual accounts, so figures can differ a little from sites that use quarterly results.")

    elif v == "news":
        init("p_news_banks", [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME][:4] or ["State Bank of India"])
        st.multiselect("Banks", list(BANK_UNIVERSE), key="p_news_banks", max_selections=6)
        items = []
        for n in st.session_state.p_news_banks:
            sym = BANK_UNIVERSE[n]
            try:
                news_items = fetch_news(sym)
            except Exception:
                news_items = []
            for it in news_items:
                tag, sc = sentiment(it["title"] + " " + it["summary"])
                items.append({**it, "who": sym.replace(".NS", ""), "tag": tag})
        if not items:
            st.info("No recent headlines available.")
            return
        for n in items[:25]:
            link = f'<a href="{n["link"]}" target="_blank">{n["title"]}</a>' if n["link"] else n["title"]
            st.markdown(
                f'<div class="nw"><div class="nw-top"><span class="nw-tag {n["tag"].lower()}">{n["tag"]}</span>'
                f'<span class="nw-who">{n["who"]}</span><span class="nw-meta">{n["source"]}</span></div>'
                f'<div class="nw-title">{link}</div></div>',
                unsafe_allow_html=True,
            )

    elif v == "alerts":
        init("alerts", [])
        init("p_watch", [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"])
        st.multiselect("Watchlist", list(BANK_UNIVERSE), key="p_watch")
        CONDS = ["Price rises above (₹)", "Price falls below (₹)", "Day move up by at least (%)", "Day move down by at least (%)"]
        with st.form("add_alert", clear_on_submit=True, border=False):
            c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1])
            a_name = c1.selectbox("Bank", list(BANK_UNIVERSE))
            a_cond = c2.selectbox("Condition", CONDS)
            a_val = c3.number_input("Value", min_value=0.0, value=100.0, step=0.5)
            c4.write("")
            if c4.form_submit_button("Add alert", type="primary", width="stretch"):
                st.session_state.alerts.append(
                    {
                        "id": f"{len(st.session_state.alerts)}-{_dt.now().timestamp():.0f}",
                        "name": a_name,
                        "cond": a_cond,
                        "value": float(a_val),
                        "triggered": None,
                    }
                )
                st.toast("Alert added", icon="✅")

        def drop_alert(aid):
            st.session_state.alerts = [a for a in st.session_state.alerts if a["id"] != aid]

        @st.fragment(run_every=60)
        def alert_board():
            watch, alerts = list(st.session_state.p_watch), st.session_state.alerts
            names = dict.fromkeys(watch + [a["name"] for a in alerts])
            q, src = get_quotes({n: BANK_UNIVERSE[n] for n in names}) if names else (pd.DataFrame(), "live")
            st.markdown(
                f'<div class="al-status"><span class="mk-dot" style="background:{"#15803d" if src == "live" else "#94a3b8"}"></span>'
                f'{"Checking prices every 60 seconds" if src == "live" else "Offline: checking against the last saved prices"}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(sec_title("Your alerts", "bell"), unsafe_allow_html=True)
            if not alerts:
                st.info("No alerts yet. Pick a bank, a condition and a value above, then choose Add alert.")
            for a in alerts:
                row = q.loc[a["name"]] if a["name"] in q.index else None
                hit, dist = False, "No price available"
                if row is not None:
                    move, val = float(row["pct"]) * 100, a["value"]
                    hit = {CONDS[0]: row["last"] >= val, CONDS[1]: row["last"] <= val,
                           CONDS[2]: move >= val, CONDS[3]: move <= -val}[a["cond"]]
                    dist = f"Now ₹{row['last']:,.2f}, {move:+.2f}% today"
                    if hit and not a["triggered"]:
                        a["triggered"] = f"{_dt.now():%H:%M}"
                        st.toast(f"{a['name']}: {a['cond'].split(' (')[0].lower()} {val:g}", icon="🔔")
                on = hit or bool(a["triggered"])
                unit = f"₹{a['value']:,.2f}" if "₹" in a["cond"] else f"{a['value']:g}%"
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                c1.markdown(
                    f'<div class="al-row {"hit" if on else ""}"><b>{a["name"]}</b><span>{a["cond"].split(" (")[0]} {unit}</span>'
                    f'<span class="al-dist">{dist}</span><span class="al-chip {"hit" if on else "wait"}">'
                    f'{"Triggered" if on else "Waiting"}</span></div>',
                    unsafe_allow_html=True,
                )
                c2.button("Remove", key=f"al_rm_{a['id']}", on_click=drop_alert, args=(a["id"],), width="stretch")
            st.markdown(sec_title("Watchlist", "search", style_="margin-top:18px"), unsafe_allow_html=True)
            shown = [n for n in watch if n in q.index]
            if not shown:
                st.info("Add banks to the watchlist above to see their prices here.")
            for i in range(0, len(shown), 4):
                for c, n in zip(st.columns(4, gap="medium"), shown[i : i + 4]):
                    sym_ = BANK_UNIVERSE[n].replace(".NS", "")
                    c.markdown(quote_card(sym_, n, q.loc[n], prices_all[sym_].iloc[-60:] if sym_ in prices_all else None),
                               unsafe_allow_html=True)

        alert_board()
        st.caption("Alerts last only while this page is open in your browser. Refreshing it clears them.")


# ===========================================================================
# LIVE VALUATION — P/E and P/B from the live price and the latest accounts
# ===========================================================================
def value_now(names: list) -> tuple:
    """({bank: live ratios}, "live" or "offline").

    The four banks with uploaded accounts: take the P/B and P/E on 31 March and move them by how far the price has
    moved since. This needs only prices, so it keeps working when Yahoo doesn't send accounts. Other banks use Yahoo."""
    f = fundamentals()
    q, src = get_quotes({b: ticker_of(b) for b in names})
    try:
        yr = fetch_year(tuple(ticker_of(b) for b in names))
    except Exception:
        yr = None
    others, accounts = [b for b in names if b not in set(f["bank"])], {}
    if others and yr is not None:
        try:
            accounts = fetch_statements(tuple(ticker_of(b) for b in others))
        except Exception:
            pass
    out = {}
    for b in names:
        s = yr["Close"][ticker_of(b)].dropna() if yr is not None else pd.Series(dtype=float)
        if not len(s):
            s = prices_all[b].dropna()
        price = float(q.loc[b, "last"]) if b in q.index else float(s.iloc[-1])
        r = {"price": price, "day": float(q.loc[b, "pct"]) if b in q.index else np.nan, "pb": np.nan, "pe": np.nan,
             "mcap": np.nan, "roe": np.nan, "gnpa": np.nan, "crar": np.nan, "dy": np.nan, "hist": None, "fy": ""}
        if yr is not None:
            r["dy"] = float(yr["Dividends"][ticker_of(b)].loc[s.index[-1] - pd.DateOffset(years=1):].fillna(0).sum()) / price
        if b in others:
            if ticker_of(b) in accounts:
                x = bank_ratios(ticker_of(b), yr, *accounts[ticker_of(b)])
                r.update(pb=x["P/B"], pe=x["P/E"], mcap=x["Mkt cap (₹ cr)"], roe=x["ROE"] * 100, fy=x["FY"])
        else:
            h = f[f["bank"] == b]
            a, day0 = h.iloc[-1], pd.Timestamp(int(h["fy"].iloc[-1]), 3, 31)
            then = s.loc[:day0]
            r.update(hist=h, roe=a["roe"], gnpa=a["gnpa"], crar=a["crar"], fy=f"FY{int(a['fy']) % 100}")
            if len(then) and (day0 - then.index[-1]).days < 10:
                k = price / float(then.iloc[-1])
                r.update(pb=a["pb"] * k, mcap=a["mcap"] * k, pe=a["mcap"] * k / a["net_profit"] if a["net_profit"] > 0 else np.nan)
        out[b] = r
    return out, src


def page_value():
    @st.fragment(run_every=60 if market_status()[0] else None)
    def board():
        val, src = value_now(BANKS)
        ok = np.isfinite
        n_ = lambda x, f_: format(x, f_) if ok(x) else "–"
        cards = ""
        for b, r in val.items():
            rank = ml.price_rank(r["pb"], r["hist"]["pb"]) if r["hist"] is not None else np.nan
            track = ""
            if ok(rank):
                past = r["hist"]["pb"].dropna()
                at = min(max((r["pb"] - past.min()) / (past.max() - past.min()), 0), 1) * 100
                word = "low" if rank < 1 / 3 else "high" if rank > 2 / 3 else "in the middle"
                track = (f'<small>P/B now against its last {len(past)} year-ends</small><div class="vl-t"><i style="left:{at:.0f}%"></i></div>'
                         f'<div class="vl-e"><span>Lowest {past.min():.2f}</span><span>Highest {past.max():.2f}</span></div>'
                         f"<p>That is <b>{word}</b> for this bank. It was cheaper than this at {round(rank * len(past))} of {len(past)} year-ends.</p>")
            earn = f"<p>Every ₹100 of shares earns the bank about <b>₹{100 / r['pe']:.1f}</b> of profit a year.</p>" if ok(r["pe"]) else ""
            day = f' {"▲" if r["day"] >= 0 else "▼"} {abs(r["day"]):.2%}' if ok(r["day"]) else ""
            cards += (f'<div class="vl-c" style="--c:{color_map[b]}"><h4>{SYM_TO_NAME.get(b, b)}</h4><small>₹{r["price"]:,.2f}{day}</small>'
                      f'<div class="vl-n"><div>P/E<b>{n_(r["pe"], ".1f")}</b></div><div>P/B<b>{n_(r["pb"], ".2f")}</b></div></div>{track}{earn}</div>')
        st.markdown(f'<div class="vl">{cards}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="fine" style="margin-top:12px">{"Prices update every minute while NSE is open." if src == "live" else "Yahoo Finance is not responding, so these use the last saved prices."} '
                    "P/E uses the latest full year's profit, so it can differ from sites that use the last four quarters.</div>", unsafe_allow_html=True)

    board()
    val, _ = value_now(BANKS)
    known = {b: r for b, r in val.items() if r["hist"] is not None and r["hist"]["pb"].notna().any()}
    if known:
        fig = go.Figure()
        for b, r in known.items():
            h = r["hist"].dropna(subset=["pb"])
            x, y = [f"FY{int(v) % 100}" for v in h["fy"]], list(h["pb"])
            if np.isfinite(r["pb"]):
                x, y = x + ["Now"], y + [r["pb"]]
            fig.add_trace(go.Scatter(x=x, y=y, name=b, mode="lines+markers", line=dict(color=color_map[b], width=2.6), marker=dict(size=8),
                                     hovertemplate=f"{b}, %{{x}}: P/B %{{y:.2f}}<extra></extra>"))
        fig.add_hline(y=1, line=dict(color=MUTED, dash="dot"), annotation_text="Price = net assets", annotation_position="top left")
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=[f"FY{y % 100}" for y in sorted(fundamentals()["fy"].unique())] + ["Now"])
        fig.update_layout(title="How the price tag changed: P/B at each year-end", yaxis_title="P/B", legend=dict(orientation="h", y=-0.14))
        chart(fig, 470)
        dear = max(known, key=lambda b: known[b]["hist"]["pb"].max())
        top = known[dear]["hist"].set_index("fy")["pb"]
        insight("What the ratios tell you", [
            "<b>P/B</b> is the price for each ₹1 the bank owns after paying its debts. For banks it is usually more useful than P/E, because a bank's assets are mostly money.",
            "<b>P/E</b> is the price for each ₹1 of yearly profit. It stops working in years when the bank makes a loss.",
            f"The highest point here is <b>{dear}</b> at {top.max():.2f} in FY{int(top.idxmax()) % 100}.",
        ], "a line far above its own past means buyers are paying more than usual. A low line can be a bargain or a warning, so check bad loans too.")
    tbl = pd.DataFrame({b: {"P/E": r["pe"], "P/B": r["pb"], "Dividend yield": r["dy"] * 100, "ROE": r["roe"], "Bad loans": r["gnpa"],
                            "CRAR": r["crar"], "Market cap": round(r["mcap"]) if np.isfinite(r["mcap"]) else np.nan} for b, r in val.items()}).T.astype(float)
    tbl.insert(0, "Bank", [SYM_TO_NAME.get(b, b) for b in tbl.index])
    nc = st.column_config.NumberColumn
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "P/E": nc(format="%.1f", help="Price for each ₹1 of yearly profit. Lower is cheaper."),
        "P/B": nc(format="%.2f", help="Price for each ₹1 of net assets. Lower is cheaper."),
        "Dividend yield": nc(format="%.1f%%", help="Dividends paid in the last year, as a share of the price."),
        "ROE": nc(format="%.1f%%", help="Yearly profit as a share of the owners' money. Higher is better."),
        "Bad loans": nc("Bad loans (GNPA)", format="%.1f%%", help="Share of all loans that borrowers have stopped repaying. Lower is better."),
        "CRAR": nc("Safety capital (CRAR)", format="%.1f%%", help="Money kept aside to absorb losses. Higher is safer."),
        "Market cap": nc("Market cap (₹ cr)", format="localized"),
    })


# ===========================================================================
# SMART SUGGESTIONS — machine learning and advice
# ===========================================================================
@st.cache_data(show_spinner="Training and testing three models…", max_entries=24)
def c_ml(q: str, px_: pd.DataFrame | None):
    return ml.answer(q, ml.load_fundamentals(), px_)


def ml_result(q: str):
    return c_ml(q, prices_all if ml.QUESTIONS[q]["kind"] == "daily" else None)


def fy_span(res) -> str:
    y = int(res["latest"]["when"].max())
    return f"1 April {y} to 31 March {y + 1}"


def ml_question():
    """The question picker shared by the four model pages. Stops the page politely if the models can't run."""
    init("p_ml_q", "year_up")
    st.radio("What do you want to predict?", list(ml.QUESTIONS), key="p_ml_q", format_func=lambda k: ml.QUESTIONS[k]["ask"], horizontal=True)
    q = st.session_state.p_ml_q
    res = ml_result(q)
    if res is None:
        st.info("There isn't enough price history for these banks to train the models. Choose another question, or other banks in Settings.")
    return q, ml.QUESTIONS[q], res


def page_advice():
    for k, v in {"p_ad_bank": BANKS[0], "p_ad_own": "No, I'm thinking of buying", "p_ad_style": list(ml.STYLES)[0],
                 "p_ad_time": "1 to 3 years", "p_ad_amt": 100000, "p_ad_loss": 20000}.items():
        init(k, v)
    ss = st.session_state
    if ss.p_ad_bank not in BANKS:
        ss.p_ad_bank = BANKS[0]
    c = st.columns(3, gap="medium")
    c[0].selectbox("Which bank?", BANKS, key="p_ad_bank", format_func=lambda b: SYM_TO_NAME.get(b, b))
    c[1].selectbox("Do you own it already?", ["No, I'm thinking of buying", "Yes, I own it"], key="p_ad_own")
    c[2].selectbox("What matters most to you?", list(ml.STYLES), key="p_ad_style", help="This makes one of the signals count double.")
    owns = ss.p_ad_own.startswith("Yes")
    c = st.columns(3, gap="medium")
    c[0].number_input("Worth of shares you own (₹)" if owns else "Amount you want to invest (₹)", 1000, 100000000, step=5000, key="p_ad_amt")
    c[1].number_input("Most you could bear to lose (₹)", 500, 100000000, step=1000, key="p_ad_loss",
                      help="If the share falls badly, how much could you lose without it hurting your plans?")
    c[2].selectbox("When will you need this money?", ["Under 1 year", "1 to 3 years", "After 3 years"], key="p_ad_time")

    year, month, wild = ml_result("year_up"), ml_result("month_up"), ml_result("month_wild")
    val, src = value_now(BANKS)
    f = fundamentals()

    def judge(b):
        h = f[f["bank"] == b]
        s_ = ml.signals(prices_all[b], h if len(h) else None, val[b]["pb"], year, month, b)
        return s_, ml.verdict(s_, owns, ss.p_ad_style, ss.p_ad_time)

    b = ss.p_ad_bank
    name, now = SYM_TO_NAME.get(b, b), val[b]["price"]
    sig, vd = judge(b)
    rk = ml.risk_facts(prices_all[b])
    amt, bear = float(ss.p_ad_amt), float(ss.p_ad_loss)
    cap = min(amt, bear / abs(rk["worst"]))
    cap = cap if cap < 1000 else float(int(cap // 500) * 500)
    at = (np.clip(vd["score"], -1, 1) + 1) / 2 * 100
    zones = [("bad", "#f87171"), ("mid", "#94a3b8"), ("good", "#4ade80")]
    st.markdown(
        f'<div class="vd"><div><small>{name}, ₹{now:,.2f}{"" if src == "live" else " (last saved price)"}</small><h2>{vd["title"]}</h2><p>{vd["line"]}'
        + (" You may need this money within a year, so the app is stricter." if vd["soon"] else "")
        + '</p><div class="vd-bar">' + "".join(f'<div class="{"on" if z == vd["call"] else ""}" style="background:{c_}"></div>' for z, c_ in zones)
        + f'<i style="left:{at:.1f}%"></i></div><div class="vd-key"><span>Against</span><span>Mixed</span><span>For</span></div></div>'
        f'<div class="vd-m"><div><b>{inr(amt * abs(rk["worst"]))}</b>what {inr(amt)} would have lost in its worst fall of the last {rk["years"]:.0f} years ({rk["worst"]:.0%})</div>'
        f'<div><b>{inr(amt * abs(rk["bad_month"]))}</b>lost in a bad month. About 1 month in 20 was this bad or worse</div>'
        f'<div><b>{inr(cap)}</b>is the most to keep in this one share, if you can only bear to lose {inr(bear)}</div></div></div>',
        unsafe_allow_html=True,
    )

    rows = ""
    for s_ in sig:
        x, w = s_["score"], vd["weights"][s_["name"]]
        bar = "" if x is None else (f'<i style="{"left" if x >= 0 else "right"}:50%;width:{abs(x) * 50:.0f}%;background:{GAIN if x >= 0 else LOSS}"></i>')
        tag = "no data" if x is None else "not counted" if w == 0 else f"counts {w:g}×" if w != 1 else "counts once"
        rows += (f'<div class="sg-r {"off" if w == 0 else ""}"><b>{s_["name"]}<small>{tag}</small></b><div class="sg-ax">{bar}</div><p>{s_["why"]}</p></div>')
    st.markdown(sec_title("Why the app says this", "bulb") + '<div class="sec-note">Green bars are for owning the share and red bars are against it.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sg">{rows}</div>', unsafe_allow_html=True)

    bumpy = float(wild["probs"].loc[b].mean()) if wild and wild["trusted"] and b in wild["probs"].index else None
    parts = 4 if bumpy is not None and bumpy > 0.6 else 3
    if owns:
        extra = amt - cap
        steps = {
            "good": [f"Keep your shares. Nothing here says you need to act.",
                     f"Your holding is {inr(extra)} above the most you should risk here, so don't add more." if extra > 500 else "If you want to add, do it in small parts over a few months."],
            "mid": ["Keep what you have, and don't add more for now.",
                    f"Moving {inr(extra)} elsewhere would keep your worst-case loss near {inr(bear)}." if extra > 500 else "Your holding is already within the loss you said you can bear."],
            "bad": [f"Consider selling about {inr(extra)}. What's left could then fall as badly as before without costing you more than about {inr(bear)}." if extra > 500
                    else "Consider selling a third first, rather than everything at once. You can always sell more later.",
                    "Check how long you've held the shares. Gains on shares held over 12 months are usually taxed less."],
        }[vd["call"]]
    else:
        steps = {
            "good": [f"Put in no more than {inr(cap)}." + (f" Keep the other {inr(amt - cap)} somewhere safer." if amt - cap > 500 else ""),
                     f"Split it into {parts} equal parts of about {inr(cap / parts)} and buy one each month, so one bad day doesn't decide your price."],
            "mid": ["Don't buy yet. A fixed deposit or liquid fund can hold the money while you wait.",
                    f"If you still want to start, keep it small: about {inr(cap / parts)}."],
            "bad": ["Leave this one for now and compare the other banks below.", "Look again after the next yearly results or a clear change in price."],
        }[vd["call"]]
    steps.append("Don't put everything in banks. They tend to fall together, so spread your money across other kinds of companies too.")
    watch, pbh = [], val[b]["hist"]["pb"].dropna() if val[b]["hist"] is not None else pd.Series(dtype=float)
    if len(pbh) >= 4 and np.isfinite(val[b]["pb"]) and val[b]["pb"] > 0:
        fair = now * pbh.median() / val[b]["pb"]
        watch.append(f"<b>Price tag:</b> at ₹{fair:,.2f} its P/B would be {pbh.median():.2f}, its usual level. "
                     + (f"That is {1 - fair / now:.0%} below today's price." if fair < now else f"Today's price is already {1 - now / fair:.0%} below that."))
    avg200 = prices_all[b].rolling(200, min_periods=120).mean().iloc[-1]
    if np.isfinite(avg200):
        watch.append(f"<b>Trend:</b> the 200-day average is ₹{avg200:,.2f}. {'Falling below' if now > avg200 else 'Rising above'} it would {'weaken' if now > avg200 else 'improve'} the trend signal.")
    if val[b]["hist"] is not None and val[b]["gnpa"] < 3:
        watch.append(f"<b>Bank health:</b> bad loans are {val[b]['gnpa']:.1f}% now. A rise above 3% would weaken this signal.")
    c1, c2 = st.columns(2, gap="medium")
    c1.markdown('<div class="todo"><h3>What you can do next</h3><ol>' + "".join(f"<li>{x}</li>" for x in steps) + "</ol></div>", unsafe_allow_html=True)
    c2.markdown('<div class="todo"><h3>What would change this</h3><ul>' + ("".join(f"<li>{x}</li>" for x in watch) or "<li>A clear move in the share price.</li>") + "</ul></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    c1.button("Set a price alert", key="ad_alert", icon=":material/notifications:", on_click=nav, args=("research", "alerts"), width="stretch")
    c2.button("See the best split between banks", key="ad_split", icon=":material/donut_large:", on_click=nav, args=("portfolio", "weights"), width="stretch")

    ranked = sorted(((judge(x)[1], x) for x in BANKS), key=lambda t: -t[0]["score"])
    line = lambda v_, x: (f'<div class="sg-r"><b>{x}<small>{SYM_TO_NAME.get(x, "")}</small></b><div class="sg-ax"><i style="{"left" if v_["score"] >= 0 else "right"}:50%;'
                          f'width:{min(abs(v_["score"]), 1) * 50:.0f}%;background:{GAIN if v_["score"] >= 0 else LOSS}"></i></div><p><b>{v_["title"]}</b> (score {v_["score"]:+.2f})</p></div>')
    st.markdown(sec_title("All your banks, by the same rules", "compare"), unsafe_allow_html=True)
    st.markdown('<div class="sg">' + "".join(line(*t) for t in ranked) + "</div>", unsafe_allow_html=True)

    used = [(s_["name"], s_["score"], vd["weights"][s_["name"]]) for s_ in sig if s_["score"] is not None and vd["weights"][s_["name"]] > 0]
    explain(
        "How the score is worked out",
        ["Each signal gets a score from −1 (against) to +1 (for). The app takes their average, and a signal that counts double is included twice.",
         f"Above {ml.BUY_AT:+.2f} is <b>for</b>, below {ml.SELL_AT:+.2f} is <b>against</b>, and anything between is <b>mixed</b>.",
         "A machine learning signal counts only if at least two of the three models beat plain guessing in testing. The yearly models get half a vote, because ten years is little to learn from."],
        [("Weighted scores", " + ".join(f"{n} {x:+.2f} × {w:g}" for n, x, w in used)),
         ("Average", f"{sum(x * w for _, x, w in used):+.2f} ÷ {vd['total']:g} = <b>{vd['raw']:+.2f}</b>") if used else None,
         ("Money needed within a year", f"{vd['raw']:+.2f} − 0.25 = <b>{vd['score']:+.2f}</b>") if vd["soon"] else None,
         ("Most to keep in this share", f"{inr(bear)} ÷ {abs(rk['worst']):.1%} = {inr(bear / abs(rk['worst']))}, rounded down and never more than your {inr(amt)}: <b>{inr(cap)}</b>")],
        note="The cut-offs and weights are our own judgement. They have not been tested as a trading strategy.",
    )
    st.markdown('<div class="fine">This is a learning tool, not SEBI-registered investment advice. Past falls are not a limit: a share can fall further than it ever has. '
                "Please speak to a registered adviser before making a big decision.</div>", unsafe_allow_html=True)


def bank_figures() -> pd.DataFrame:
    """Latest figure of every clue (rows) for every chosen bank (columns). Price figures are live, the rest are from the last accounts."""
    f, (val, _), out = fundamentals(), value_now(BANKS), {}
    for b in BANKS:
        p, h = prices_all[b].dropna(), f[f["bank"] == b]
        yr = p[p.index >= p.index[-1] - pd.DateOffset(years=1)]
        r = {"pb": val[b]["pb"], "roe": val[b]["roe"], "ret": (yr.iloc[-1] / yr.iloc[0] - 1) * 100,
             "vol": float(yr.pct_change().std() * np.sqrt(252)) * 100}
        if len(h) > 1:
            r.update({c: float(h[c].iloc[-1]) for c in ("gnpa", "nnpa", "crar", "roa", "nim", "cost_income", "ldr", "lcr")})
            r["growth"] = (h["advances"].iloc[-1] / h["advances"].iloc[-2] - 1) * 100
        out[b] = r
    return pd.DataFrame(out).reindex(list(ml.CLUES)).astype(float)


def page_clues():
    init("p_cl_goal", "Safety first")
    st.radio("What do you want most?", list(ml.GOALS), key="p_cl_goal", horizontal=True)
    goal = st.session_state.p_cl_goal
    _, up, down = ml.GOALS[goal]
    k = ml.clue_strength(fundamentals(), goal)
    name = lambda c: ml.CLUES[c][0]
    strong, some = k[k["tier"] == 0], k[k["tier"] <= 1]
    top = k["size"].astype(float).idxmax()

    head = {
        "Higher returns": "No single number is a strong clue to next year's share return",
        "Safety first": "Bad loans and safety capital tell you the most",
        "A smoother ride": "How the bank handles its loans and cash tells you the most",
    }[goal] if (goal == "Higher returns") == (len(strong) == 0) else f"{name(top)} tells you the most"
    insight(head, [
        f"The closest link is with <b>{name(top)}</b>, at {k.loc[top, 'size']:.2f} out of 1.",
        "So don't pick a share for one good ratio. Use several together, and pay attention to the price." if not len(strong) else
        f"<b>{len(strong)} of {len(k)}</b> numbers are strong clues here. The others matter less for this goal.",
    ], "a longer bar means that number in one year said more about the next year. The app measured this on the four uploaded banks, FY2016 to FY2026.")

    st.markdown(sec_title("What to look at, most useful first", "target"), unsafe_allow_html=True)
    rows = ""
    for t, tier in enumerate(ml.TIERS):
        part = k[k["tier"] == t]
        if part.empty:
            continue
        rows += f'<div class="tier">{tier}</div>'
        for c, r in part.iterrows():
            said = f"When it was higher, the next year {"usually" if t == 0 else "sometimes"} brought {up if r['link'] > 0 else down}." if t < 2 else "It said little about the next year."
            rows += (f'<div class="sg-r"><b>{name(c)}<small>{r["size"]:.2f} out of 1</small></b><div class="cl-ax"><i style="width:{r["size"] * 100:.0f}%;'
                     f'background:{(TEAL, INDIGO, "#94a3b8")[t]}"></i></div><p>{ml.CLUES[c][3]} {said}</p></div>')
    st.markdown(f'<div class="sg">{rows}</div>', unsafe_allow_html=True)

    now = bank_figures()
    st.markdown(sec_title("How every bank scores", "compare") + '<div class="sec-note">Green is the best bank on that number and red is the weakest. '
                "Rows without colour have no simple better or worse.</div>", unsafe_allow_html=True)
    body, last = "", None
    for c in k.index:
        t = int(k.loc[c, "tier"])
        if t != last:
            body += f'<tr><td class="t" colspan="{len(BANKS) + 1}">{ml.TIERS[t]}</td></tr>'
            last = t
        x, good = now.loc[c], ml.CLUES[c][2]
        ok_ = x.dropna()
        best = worst = None
        if good and len(ok_) > 1 and ok_.nunique() > 1:
            best, worst = (ok_ * good).max(), (ok_ * good).min()
        cell = lambda v_: (f'<td class="{"" if best is None or not np.isfinite(v_) else "b" if v_ * good == best else "w" if v_ * good == worst else ""}">'
                           + (ml.CLUES[c][1].format(v_) if np.isfinite(v_) else "–") + "</td>")
        body += f"<tr><td>{name(c)}</td>" + "".join(cell(float(x[b])) for b in BANKS) + "</tr>"
    st.markdown('<div class="cl-w"><table class="cl-t"><tr><th>Number</th>' + "".join(f"<th>{b}</th>" for b in BANKS) + f"</tr>{body}</table></div>", unsafe_allow_html=True)
    absent = [SYM_TO_NAME.get(b, b) for b in BANKS if b not in set(fundamentals()["bank"])]
    if absent:
        st.markdown(f'<div class="fine">Only price figures and what Yahoo Finance provides are shown for {", ".join(absent)}, because their accounts were not uploaded.</div>', unsafe_allow_html=True)

    # Overall order: average place on the useful numbers that have a clear better direction, for banks that have all of them
    # Skip a number when the uploaded data points the opposite way to common sense, such as a low P/B for safety
    want = -1 if goal == "A smoother ride" else 1
    use = [c for c in some.index if ml.CLUES[c][2] * some.loc[c, "link"] * want > 0]
    full = [b for b in BANKS if now.loc[use, b].notna().all()] if use else []
    if len(use) >= 3 and len(full) > 1:
        place = pd.DataFrame({c: (now.loc[c, full] * ml.CLUES[c][2]).rank(ascending=False) for c in use})
        w = k.loc[use, "size"].astype(float)
        avg = (place * w).sum(axis=1) / w.sum()
        order = avg.sort_values()
        explain(
            f"Strongest for this goal: {SYM_TO_NAME.get(order.index[0], order.index[0])}",
            [f"This ranks the banks on the {len(use)} numbers that were useful clues and where common sense and the data agree on what is better. Stronger clues count for more.",
             "A good place means better than the other banks here. It doesn't mean the share is cheap or will rise."],
            [(f"{i}. {SYM_TO_NAME.get(b, b)}", f"average place <b>{x:.1f}</b> of {len(full)}, best on {int((place.loc[b] == 1).sum())} of {len(use)} numbers") for i, (b, x) in enumerate(order.items(), 1)],
        )
    else:
        st.info("The app doesn't name a winner for this goal, because too few numbers were useful clues.")

    st.markdown(sec_title("How each number changed over the years", "line"), unsafe_allow_html=True)
    init("p_cl_item", "gnpa")
    st.selectbox("Choose a number", list(ml.CLUES), key="p_cl_item", format_func=name)
    c = st.session_state.p_cl_item
    f = fundamentals().copy()
    f["growth"] = (f["advances"] / f.groupby("bank")["advances"].shift(1) - 1) * 100
    fig, ends = go.Figure(), {}
    for b in [b for b in BANKS if b in set(f["bank"])]:
        h = f[f["bank"] == b].dropna(subset=[c])
        if len(h):
            ends[b] = (float(h[c].iloc[0]), float(h[c].iloc[-1]), int(h["fy"].iloc[0]), int(h["fy"].iloc[-1]))
            fig.add_trace(go.Scatter(x=[f"FY{y % 100}" for y in h["fy"]], y=h[c], name=b, mode="lines+markers", line=dict(color=color_map[b], width=2.6), marker=dict(size=8)))
    if ends:
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=[f"FY{y % 100}" for y in sorted(f["fy"].unique())])
        fig.update_yaxes(ticksuffix="" if c == "pb" else "%")
        fig.update_layout(title=name(c), hovermode="x unified", legend=dict(orientation="h", y=-0.14))
        chart(fig, 440)
        fm = ml.CLUES[c][1]
        insight("From first year to latest", [f"<b>{b}:</b> {fm.format(a)} in FY{y0 % 100}, {fm.format(z)} in FY{y1 % 100}." for b, (a, z, y0, y1) in ends.items()], ml.CLUES[c][3])
    else:
        st.info("None of the banks you've chosen have uploaded accounts, so there is no history to show.")

    r = k.loc[top]
    explain(
        "How this was measured",
        ["For each number, the app lines up every bank in every year with what happened the year after, and checks how closely the two orders match. This is called a Spearman rank correlation.",
         "0.50 or more is <b>look here first</b>, 0.30 to 0.49 is <b>check these too</b>, and anything lower is <b>less important</b>."],
        [(name(top), f"link of <b>{r['link']:+.2f}</b> across {int(r['n'])} bank-years"),
         ("Leaving out any one year", f"the link stays between {r['low']:+.2f} and {r['high']:+.2f}"),
         ("What was predicted", {"ret": "next year's share return", "roa": "next year's profit on assets (ROA)", "vol": "next year's price swings"}[ml.GOALS[goal][0]])],
        note="These are only four banks over about ten years, and they all recovered at the same time, which makes some links look stronger than they are. A link also doesn't prove that one thing causes the other.",
    )


def ml_tree_fig(res, spec, b):
    nodes, on = {n["id"]: n for n in res["tree"]}, set(res["path"][b])
    deep = max(n["depth"] for n in nodes.values())
    fig = go.Figure()
    for lit in (False, True):  # the bank's own path is drawn last, on top
        for n in nodes.values():
            up = nodes.get(n["parent"])
            if up is None or (n["id"] in on) != lit:
                continue
            fig.add_trace(go.Scatter(x=[up["x"], n["x"]], y=[-up["depth"], -n["depth"]], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=TEAL if lit else "#cbd5e1", width=5 if lit else 2)))
            fig.add_annotation(x=(up["x"] + n["x"]) / 2, y=-(up["depth"] + n["depth"]) / 2, text="Yes" if n["side"] == "yes" else "No", showarrow=False,
                               bgcolor="#ffffff", font=dict(size=12, color=TEAL if lit else MUTED))
    small = deep >= 3
    for n in nodes.values():
        lit = n["id"] in on
        if n["leaf"]:
            txt = f"<b>{n['yes']:.0%}</b>{'<br>' if small else ' '}{spec['yes']}<br>{n['n']} cases"
            bg = "#dcfce7" if n["yes"] >= 0.5 else "#fee2e2"
        else:
            nm, fm = ml.FEATURES[n["feat"]]
            txt = (nm.replace(" ", "<br>", 1) if small and n["depth"] > 1 else nm) + f"<br><b>{fm.format(n['cut'])} or less?</b>"
            bg = "#ffffff"
        fig.add_annotation(x=n["x"], y=-n["depth"], text=txt, showarrow=False, bgcolor=bg, bordercolor=TEAL if lit else "#cbd5e1",
                           borderwidth=3 if lit else 1, borderpad=7, font=dict(size=11 if small else 13, color=INK))
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False, range=[-deep - 0.35, 0.3])
    return fig


def page_ml(v: str):
    if v == "advice":
        page_advice()
        return
    if v == "clues":
        page_clues()
        return
    q, spec, res = ml_question()
    if res is None:
        return
    tests, probs, yearly = res["tests"], res["probs"], spec["kind"] == "yearly"
    names = lambda b: SYM_TO_NAME.get(b, b)
    span = fy_span(res) if yearly else "the next 21 trading days"
    source_ = (f"{res['n_learn']} bank-years of accounts from the four uploaded files" if yearly
               else f"{res['n_learn']:,} days of prices from {', '.join(probs.index)}")
    n_pass = int(tests["passed"].sum())
    trust = (f"{n_pass} of 3 models beat plain guessing in testing" + (", so these are worth a look." if res["trusted"] else ". Don't act on these predictions."))

    if v == "predict":
        cards = ""
        for b in sorted(probs.index, key=lambda x: -probs.loc[x].mean()):
            p = float(probs.loc[b].mean())
            votes = int((probs.loc[b] >= 0.5).sum())
            lines = "".join(f'<div class="vl-e" style="font-size:.9rem;margin-top:7px"><span>{m}</span><b style="color:{INK}">{x:.0%}</b></div>' for m, x in probs.loc[b].items())
            cards += (f'<div class="vl-c" style="--c:{color_map.get(b, TEAL)}"><h4>{names(b)}</h4><small>Average chance it will {spec["yes"]}</small>'
                      f'<div class="pick-n" style="font-size:2.3rem;color:{GAIN if (p >= .5) == (q != "month_wild") else LOSS}">{p:.0%}</div>{lines}'
                      f'<p>{votes} of 3 models say it will {spec["yes"]}.</p></div>')
        st.markdown(f'<div class="sec-note"><b>Period: {span}.</b> {trust}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="vl">{cards}</div>', unsafe_allow_html=True)
        long_ = probs.reset_index(names="Bank").melt("Bank", var_name="Model", value_name="p")
        fig = go.Figure()
        for m, c_ in zip(ml.MODELS, (TEAL, AMBER, INDIGO)):
            d = long_[long_["Model"] == m]
            fig.add_trace(go.Bar(x=d["Bank"], y=d["p"], name=m, marker_color=c_, text=[f"{x:.0%}" for x in d["p"]], textposition="outside", cliponaxis=False))
        fig.add_hline(y=0.5, line=dict(color=MUTED, dash="dot"), annotation_text="50%: a coin toss", annotation_position="top right")
        fig.update_layout(title=spec["ask"], barmode="group", legend=dict(orientation="h", y=-0.14))
        fig.update_yaxes(tickformat=".0%", range=[0, 1.08])
        chart(fig, 430)
        gap = probs.max(axis=1) - probs.min(axis=1)
        insight("In plain words", [
            f"The models learned from {source_}.",
            f"They disagree most on <b>{names(gap.idxmax())}</b>, where their answers are {gap.max() * 100:.0f} points apart. The wider the gap, the less sure anyone should be." if len(probs) > 1 else "",
            "This financial year is already under way, and the models only know the accounts up to 31 March." if yearly else "",
        ], "a bar above the dotted line means the model thinks yes is more likely than no.")
        explain("The three models, simply", [
            "<b>Logistic regression</b> gives each clue some points for or against, adds them up and turns the total into a chance.",
            "<b>Decision tree</b> asks a few yes/no questions, one after another, like a doctor narrowing down an illness.",
            "<b>Random forest</b> grows hundreds of different trees and averages their answers, so one odd tree can't mislead you.",
        ])

    elif v == "tree":
        init("p_ml_bank", probs.index[0])
        if st.session_state.p_ml_bank not in probs.index:
            st.session_state.p_ml_bank = probs.index[0]
        st.selectbox("Follow the path for", list(probs.index), key="p_ml_bank", format_func=names)
        b = st.session_state.p_ml_bank
        fig = ml_tree_fig(res, spec, b)
        fig.update_layout(title=f"The path {b} takes")
        chart(fig, 560)
        by_id, steps = {n["id"]: n for n in res["tree"]}, []
        for i in res["path"][b]:
            n = by_id[i]
            if n["leaf"]:
                steps.append(f"So the tree gives a <b>{n['yes']:.0%}</b> chance it will {spec['yes']}. In {n['n']} similar past cases, that is how often it did.")
            else:
                nm, fm = ml.FEATURES[n["feat"]]
                x = float(res["latest"].loc[b, n["feat"]])
                steps.append(f"{nm} is <b>{fm.format(x)}</b>, and the question is whether it is {fm.format(n['cut'])} or less: <b>{'yes' if x <= n['cut'] else 'no'}</b>.")
        insight(f"{names(b)}, step by step", steps, "start at the top and follow the teal line. Green boxes lean towards yes and red boxes lean towards no.")

    elif v == "drivers":
        lab = lambda s_: [ml.FEATURES[k][0] for k in s_.index]
        imp, coef = res["importance"].sort_values(), res["coef"].reindex(res["coef"].abs().sort_values().index)
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            fig = go.Figure(go.Bar(x=imp.values, y=lab(imp), orientation="h", marker_color=INDIGO, text=[f"{x:.0%}" for x in imp], textposition="outside", cliponaxis=False))
            fig.update_layout(title="Random forest: share of attention")
            fig.update_xaxes(visible=False, range=[0, imp.max() * 1.18])
            fig.update_yaxes(automargin=True)
            chart(fig, 430)
        with c2:
            fig = go.Figure(go.Bar(x=coef.values, y=lab(coef), orientation="h", marker_color=[GAIN if x >= 0 else LOSS for x in coef],
                                   text=[f"{x:+.2f}" for x in coef], textposition="outside", cliponaxis=False))
            fig.update_layout(title="Logistic regression: pushes for and against")
            edge = coef.abs().max() * 1.3
            fig.update_xaxes(visible=False, range=[-edge, edge])
            fig.update_yaxes(automargin=True)
            chart(fig, 430)
        top, push = ml.FEATURES[imp.index[-1]][0], coef.index[-1]
        insight("What stands out", [
            f"The random forest relies most on <b>{top}</b>.",
            f"In the logistic regression, a higher <b>{ml.FEATURES[push][0]}</b> pushes the answer most strongly towards {'yes' if coef.iloc[-1] > 0 else 'no'}.",
            "These are patterns in past data. They don't prove that one thing causes the other.",
        ], "on the left, longer bars were used more. On the right, green pushes towards yes and red towards no.")

    elif v == "score":
        base = float(tests["base"].iloc[0])
        fig = go.Figure(go.Bar(x=list(tests.index), y=tests["accuracy"].astype(float), width=0.5, marker_color=[TEAL if p else "#94a3b8" for p in tests["passed"]],
                               text=[f"{x:.0%}" for x in tests["accuracy"]], textposition="outside", cliponaxis=False))
        fig.add_hline(y=base, line=dict(color=LOSS, dash="dash", width=2))
        fig.update_layout(title=f"How often each model was right (dashed line: plain guessing, {base:.0%})")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        chart(fig, 430)
        best = tests["accuracy"].astype(float).idxmax()
        when = f"FY{int(res['test_from']) + 1} to FY{int(res['test_to']) + 1}" if yearly else f"{res['test_from']:%b %Y} to {res['test_to']:%b %Y}"
        insight("The result", [
            f"<b>{n_pass} of 3 models passed.</b> " + ("They count towards the suggestion." if res["trusted"] and q in ("year_up", "month_up") else "They look useful, with care." if res["trusted"] else "The app doesn't use them in its suggestions."),
            f"The most accurate was <b>{best}</b>, right {tests.loc[best, 'accuracy']:.0%} of the time over {when}.",
            (f"There were only {res['n_test']} test cases, and the banks often move together. One or two different results would change these scores a lot." if yearly
             else "Days next to each other share most of the same month, so there is much less evidence here than the number of days suggests."),
        ], "a teal bar passed the test and a grey bar did not. The red line is what you'd score by always giving the same answer.")
        t = tests.astype({"tp": int, "fp": int, "fn": int, "tn": int})
        show = pd.DataFrame({
            "Right": [f"{r.tp + r.tn:,} of {res['n_test']:,}" for r in t.itertuples()],
            f"Said it would {spec['yes']}, and was right": [f"{r.tp:,} of {r.tp + r.fp:,}" for r in t.itertuples()],
            f"Said it would {spec['no']}, and was right": [f"{r.tn:,} of {r.tn + r.fn:,}" for r in t.itertuples()],
            "AUC": [f"{x:.2f}" for x in tests["auc"].astype(float)],
            "Passed": ["Yes" if p else "No" for p in tests["passed"]],
        }, index=tests.index)
        st.dataframe(show, width="stretch")
        r = t.loc[best]
        explain("How the test works", [
            "The models learn only from the past and then predict a period they have never seen. The app moves forward in time and repeats this, the way you would have used them in real life.",
            "To pass, a model must beat plain guessing by at least 3 points and have an AUC of 0.55 or more. AUC measures how well it ranks likely cases above unlikely ones: 0.50 is a coin toss and 1.00 is perfect.",
        ], [("Accuracy of the best model", f"({r['tp']:,} + {r['tn']:,}) ÷ {res['n_test']:,} = <b>{r['accuracy']:.1%}</b>"),
            ("Plain guessing", f"always giving the more common answer = <b>{base:.1%}</b>"),
            ("Edge over guessing", f"{r['accuracy']:.1%} − {base:.1%} = <b>{(r['accuracy'] - base) * 100:+.1f} points</b>")],
            note="Share prices are very hard to predict. If a website shows you 95% accuracy, it has usually tested its model on data it had already seen.")


# ===========================================================================
# ROUTER
# ===========================================================================
sec, view = st.session_state.section, st.session_state.view
_turn = st.session_state.get("turn_n", 0) % 2
if _turn:
    st.empty()  # shifts the page's slot, so the browser builds a fresh page and plays the animation
with st.container(key=f"pg_{st.session_state.get('turn_dir', 'fwd')}{_turn}"):
    if sec not in SECTIONS:
        page_home()
    elif view is None:
        page_folder(sec)
    else:
        view_header(sec, view)
        {
            "ml": page_ml,
            "market": page_market,
            "research": page_research,
            "data": page_data,
            "portfolio": page_portfolio,
            "ardl": page_ardl,
            "algo": page_algo,
            "compare": page_compare,
        }[sec](view)
        prev_next(sec, view)
