"""
PSU Bank Stocks – Financial Analytics App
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

st.set_page_config(
    page_title="PSU Bank Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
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
APP_TITLE = "PSU Bank Analytics"
APP_SUBTITLE = "Financial Analytics Project · NMIMS Bengaluru"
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
    "market": ("", "Market & NIFTY", "Live prices, comparison with NIFTY, beta, returns by year and a bank explorer."),
    "research": ("", "Research & Alerts", "Market movers, a screener, company fundamentals, news sentiment and price alerts."),
    "data": ("", "Data & EDA", "Prices, returns, risk, correlation and drawdowns for your chosen banks."),
    "portfolio": ("", "Portfolio Optimisation", "Markowitz mean-variance: Max Sharpe, Min Variance, efficient frontier."),
    "ardl": ("", "ARDL Model", "How one bank's returns depend on its own past and on the other banks."),
    "algo": ("", "Algorithmic Trading", "Rule-based strategies backtested against buy-and-hold."),
    "compare": ("", "1Y vs 5Y", "Every analysis side by side for both time windows."),
}

VIEWS = {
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
        ("growth", "Growth of ₹1", "How each portfolio would have grown"),
        ("forecast", "Forecast", "Simulated future value of each portfolio"),
        ("inputs", "Model inputs", "Expected returns and covariance matrix"),
    ],
    "ardl": [
        ("adf", "Stationarity test", "ADF unit-root test on prices and returns"),
        ("model", "Model & coefficients", "Selected lags and what is significant"),
        ("fit", "Actual vs fitted", "How well the model tracks the data"),
        ("diag", "Diagnostics", "Residual checks for a valid model"),
        ("bounds", "Bounds test", "Is there a long-run relationship?"),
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
        ("live", "Live market", "Today's prices, moves and the bank sector heatmap"),
        ("vs_nifty", "Banks vs NIFTY", "Performance against NIFTY 50, BANK or PSU BANK"),
        ("beta", "Beta & alpha", "How strongly each bank moves with the market"),
        ("returns", "Returns by year", "Calendar-year, custom-period and rolling returns"),
        ("explorer", "Bank explorer", "Compare any of 23 NSE banks with an index"),
        ("chart", "Candlestick chart", "Price candles, volume and moving averages"),
    ],
    "research": [
        ("movers", "Market movers", "Top gainers, losers and most active banks today"),
        ("screener", "Stock screener", "Filter banks by P/E, P/B, market cap, yield and ROE"),
        ("fundamentals", "Company fundamentals", "Ratios, dividends, earnings dates and financials"),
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
  padding-top: 1.25rem;
  padding-bottom: 3rem;
  max-width: 1320px;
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
  font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.12rem;
  color: #ffffff !important; letter-spacing: -0.02em; line-height: 1.2;
}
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
.hero .crumb { color: #0b7a7a !important; font-size: 0.86rem; font-weight: 600; margin-bottom: 8px; }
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
  background: #ffffff !important; border: 1px solid #d5dee6 !important; border-radius: 18px !important;
  padding: 24px 24px 20px !important; transition: border-color 0.15s ease !important;
}
[class*="st-key-tile_"]:hover { border-color: #0b7a7a !important; }
.tile-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.45rem; color: #0b192c; margin: 2px 0 8px; }
.tile-desc { color: #475569; font-size: 0.98rem; line-height: 1.55; min-height: 3.2rem; }
.tile-stat {
  display: inline-block; background: #e6f5f5; color: #0f5f5f; border-radius: 999px;
  padding: 5px 12px; font-size: 0.85rem; font-weight: 700; margin: 12px 0 10px;
}
[class*="st-key-tile_"] .stButton button {
  background: #0b7a7a !important;
  border: none !important; min-height: 46px;
}
[class*="st-key-tile_"] .stButton button p { color: #ffffff !important; }

[class*="st-key-sub_"] {
  background: #ffffff; border: 1px solid #d5dee6; border-radius: 16px; padding: 20px 20px 18px;
  transition: border-color 0.15s ease;
}
[class*="st-key-sub_"]:hover { border-color: #0b7a7a; }
.sub-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
.sub-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.25rem; color: #0b192c; margin-bottom: 6px; }
.sub-desc { color: #475569; font-size: 0.94rem; line-height: 1.5; min-height: 2.9rem; margin-bottom: 8px; }
[class*="st-key-sub_"] .stButton button {
  min-height: 42px; border: 1.5px solid #0b7a7a !important; background: #ffffff !important;
}
[class*="st-key-sub_"] .stButton button p { color: #0b7a7a !important; }
[class*="st-key-sub_"]:hover .stButton button {
  background: #0b7a7a !important;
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
  background: #ffffff; border-radius: 16px; padding: 12px;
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
.pos { color: #16a34a; } .neg { color: #dc2626; } .navy { color: #0b192c; } .indigo { color: #3C488F; }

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
.sub-ic { width:42px; height:42px; border-radius:12px; display:inline-flex; align-items:center; justify-content:center; background:#e6f3f3; color:#0b7a7a; }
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
</style>
""", unsafe_allow_html=True)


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


def chart(fig, height=440):
    t = fig.layout.title.text
    if t and not str(t).startswith("<b>"):
        fig.update_layout(title=dict(text=f"<b>{t}</b>", font=dict(size=18, family="Plus Jakarta Sans, sans-serif"), x=0.01, xanchor="left"))
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=12, r=12, t=64, b=12),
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
    fig.update_layout(margin_r=24 + int(7.6 * max(len(t.name) for t, _, _ in named)))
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
        return (-1, -1)
    keys = [k for k, _, _ in VIEWS[section]]
    return (list(SECTIONS).index(section), keys.index(view) if view in keys else -1)


def nav(section: str, view: str | None = None):
    here, there = _depth(st.session_state.section, st.session_state.view), _depth(section, view)
    if there != here:
        page_turn("fwd" if there > here else "back")
    st.session_state.section, st.session_state.view = section, view
    if section in SECTIONS and section not in st.session_state.open_folders:
        st.session_state.open_folders = st.session_state.open_folders + [section]


def toggle_folder(section: str):
    """Sidebar folder click: open (and go to its page) if closed, close if open."""
    opened = list(st.session_state.open_folders)
    if section in opened:
        opened.remove(section)
        st.session_state.open_folders = opened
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

init("section", "home")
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


@st.cache_data(show_spinner="Running bounds test…")
def c_bounds(df, dep, exogs, order):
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


SECTION_ICONS = {"market": "candle", "research": "search", "data": "table", "portfolio": "pie", "ardl": "activity",
                 "algo": "cpu", "compare": "compare"}
VIEW_ICONS = {
    "data": {"prices": "line", "stats": "table", "corr": "link", "dist": "bars", "dd": "down", "download": "download"},
    "portfolio": {"frontier": "target", "weights": "pie", "scorecard": "award", "growth": "line",
                  "forecast": "sparkle", "inputs": "sliders"},
    "ardl": {"adf": "flask", "model": "layers", "fit": "activity", "diag": "shield", "bounds": "anchor", "output": "file"},
    "algo": {"signals": "pin", "equity": "wallet", "drawdown": "down", "metrics": "table", "trades": "list",
             "scoreboard": "trophy", "heatmap": "flame"},
    "market": {"live": "radio", "vs_nifty": "compare", "beta": "sigma", "returns": "calendar", "explorer": "search",
               "chart": "candle"},
    "research": {"movers": "zap", "screener": "filter", "fundamentals": "building", "news": "news", "alerts": "bell"},
    "compare": {"risk": "scale", "weights": "pie", "ardl": "layers", "trading": "candle"},
}


def sec_title(text: str, ic: str, extra: str = "", style_: str = "") -> str:
    st_ = f' style="{style_}"' if style_ else ""
    return f'<div class="sec-title"{st_}><span class="sec-ic">{ico(ic, 18)}</span>{text}{extra}</div>'


TILE_ART = {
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
NAV_GROUPS = [("Markets", ["market", "research"]), ("Analysis", ["data", "portfolio", "ardl", "algo", "compare"])]
NAV_ICONS = {
    "home": ":material/space_dashboard:",
    "market": ":material/candlestick_chart:",
    "research": ":material/travel_explore:",
    "data": ":material/table_chart:",
    "portfolio": ":material/donut_large:",
    "ardl": ":material/insights:",
    "algo": ":material/smart_toy:",
    "compare": ":material/compare_arrows:",
}
LOGO_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#ffffff" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M3 10l9-6 9 6"/><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8"/>'
    '<path d="M3 20h18"/></svg>'
)

with st.sidebar:
    st.markdown(
        f'<div class="sb-brand"><div class="sb-logo">{LOGO_SVG}</div><div><div class="sb-name">{APP_TITLE}</div>'
        f'<div class="sb-sub">{APP_SUBTITLE}</div></div></div>',
        unsafe_allow_html=True,
    )
    sb_market = st.container()
    st.markdown('<div class="sb-label">Analysis window</div>', unsafe_allow_html=True)
    st.radio("Analysis window", list(PERIODS), key="p_period", horizontal=True, label_visibility="collapsed",
             on_change=page_turn, args=("fwd",))
    st.markdown('<div class="sb-label">Overview</div>', unsafe_allow_html=True)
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
def hero(title: str, subtitle: str, crumb: str | None = None, meta: bool = True):
    dots = "".join(f'<span><i class="dot" style="background:{color_map[b]}"></i><b>{b}</b></span>' for b in BANKS)
    c = f'<div class="crumb">{crumb}</div>' if crumb else ""
    st.markdown(
        f'<div class="hero">{c}<h1>{title}</h1><p>{subtitle}</p>'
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


def view_header(sec: str, vk: str):
    icon, title, _ = SECTIONS[sec]
    vlabel, vdesc = next((l, d) for k, l, d in VIEWS[sec] if k == vk)
    hero(vlabel, vdesc, crumb=f"Home  ›  {title}  ›  {vlabel}", meta=sec != "research")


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
    st.markdown(
        f"""<div class="home-head"><div><h1>PSU Bank Analytics</h1>
    <p>Portfolio optimisation · ARDL econometric modelling · Algorithmic trading</p></div>
    <span class="home-pill">{period_label} · {prices.index.min():%d %b %Y} → {prices.index.max():%d %b %Y}</span></div>""",
        unsafe_allow_html=True,
    )

    st.fragment(live_market_bar, run_every=LIVE_EVERY if market_status()[0] else 300)()
    bq, _ = get_quotes({b: ticker_of(b) for b in BANKS})

    st.markdown(
        sec_title(f"Your {len(BANKS)} banks", "bank", f'<span class="sec-count">{period_label} return</span>'),
        unsafe_allow_html=True,
    )
    cols = card_columns(len(BANKS))
    for col, b in zip(cols, BANKS):
        r = float(stats.loc[b, "Total return"])
        up = r >= 0
        col.markdown(
            f'<div class="tick" style="--c:{color_map[b]}"><div class="tick-top"><div class="tick-sym">{b}</div>'
            f'<span class="tick-pill {"up" if up else "down"}">{"▲" if up else "▼"} {r:+.1%}</span></div><div class="tick-name">{BANK_NAMES.get(b, "")}</div>'
            f'<div class="tick-px">₹{prices[b].iloc[-1]:,.2f}</div>'
            + (
                f'<div class="mk-chg {"pos" if bq.loc[b, "pct"] >= 0 else "neg"}">Today {"▲" if bq.loc[b, "pct"] >= 0 else "▼"} '
                f'{bq.loc[b, "pct"]:+.2%}</div>'
                if b in bq.index
                else ""
            )
            + f'{sparkline(prices[b], up, color=color_map[b])}'
            f'<div class="tick-meta"><span>Volatility <b>{stats.loc[b, "Ann. volatility"]:.0%}</b></span>'
            f'<span>Max DD <b>{stats.loc[b, "Max drawdown"]:.0%}</b></span></div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(sec_title("Explore the analysis", "grid"), unsafe_allow_html=True)
    po = c_portfolio(prices, rf, 1.0, 2000)
    ms = po["perf"].loc["Max Sharpe"]
    top_w = po["weights"]["Max Sharpe"].idxmax()
    corr = an.daily_returns(prices).corr().values[np.triu_indices(len(BANKS), 1)].mean()
    tiles = [
        (
            "portfolio",
            "Portfolio Optimisation",
            "Optimal allocations, the efficient frontier and risk–return trade-offs.",
            f"Max Sharpe {ms['Sharpe']:.2f} · top: {top_w}",
        ),
        (
            "ardl",
            "ARDL Model",
            "Lag effects between the banks, model fit and diagnostic tests.",
            f"Avg. correlation {corr:.2f}",
        ),
        (
            "algo",
            "Algorithmic Trading",
            "Trading signals, strategy backtests and performance vs buy-and-hold.",
            f"{len(an.STRATEGY_DEFAULTS)} strategies × {len(BANKS)} banks",
        ),
    ]
    cols = st.columns(3, gap="large")
    for col, (sec, title, desc, stat) in zip(cols, tiles):
        with col:
            with st.container(key=f"tile_{sec}"):
                st.markdown(
                    TILE_ART.get(sec, "") + f'<div class="tile-title">{title}</div><div class="tile-desc">{desc}</div>'
                    f'<span class="tile-stat">{stat}</span>',
                    unsafe_allow_html=True,
                )
                st.button("Explore", key=f"home_{sec}", icon=":material/arrow_forward:", on_click=nav, args=(sec,), width="stretch")

    st.write("")
    st.markdown('<div style="height:10px"></div>' + sec_title("Quick navigation", "compare"), unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4, gap="medium")
    with q1.container(key="quick_data"):
        st.button("Data & EDA", key="home_data", icon=":material/table_chart:", on_click=nav, args=("data",), width="stretch")
    with q2.container(key="quick_compare"):
        st.button("1Y vs 5Y comparison", key="home_compare", icon=":material/compare_arrows:", on_click=nav, args=("compare",), width="stretch")
    with q3.container(key="quick_market"):
        st.button("Market & NIFTY", key="home_market", icon=":material/candlestick_chart:", on_click=nav, args=("market",), width="stretch")
    with q4.container(key="quick_research"):
        st.button("Research & alerts", key="home_research", icon=":material/travel_explore:", on_click=nav, args=("research",), width="stretch")


# ===========================================================================
# FOLDER LANDING PAGE
# ===========================================================================
def page_folder(sec: str):
    icon, title, desc = SECTIONS[sec]
    items = VIEWS[sec]
    st.markdown(
        sec_title(f"{title}", SECTION_ICONS.get(sec, "grid"), f'<span class="sec-count">{len(items)} views</span>') + f'<div class="sec-note">{desc}</div>',
        unsafe_allow_html=True,
    )
    for row in range(0, len(items), 3):
        cols = st.columns(3, gap="large")
        for col, (k, l, d) in zip(cols, items[row : row + 3]):
            with col:
                with st.container(key=f"sub_{sec}_{k}"):
                    st.markdown(
                        f'<div class="sub-top"><span class="sub-ic">{ico(VIEW_ICONS.get(sec, {}).get(k, "grid"), 22)}</span>'
                        f'</div>'
                        f'<div class="sub-title">{l}</div><div class="sub-desc">{d}</div>',
                        unsafe_allow_html=True,
                    )
                    st.button("Open", key=f"card_{sec}_{k}", icon=":material/arrow_forward:", on_click=nav, args=(sec, k), width="stretch")
        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)


# ===========================================================================
# DATA & EDA
# ===========================================================================
def page_data(v: str):
    stats = c_stats(prices, rf)
    rets = an.daily_returns(prices)

    if v == "prices":
        mode = st.radio("Show as", ["Rebased to 100", "Actual price (₹)"], key="p_price_mode", horizontal=True)
        df = prices / prices.iloc[0] * 100 if mode.startswith("Rebased") else prices
        fig = px.line(
            df,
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
        fig = px.line(dd, color_discrete_map=color_map, title="Drawdown from previous peak", labels={"value": "Drawdown", "variable": ""})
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
        fig = px.line(
            g,
            title="Growth of ₹1 (in-sample)",
            labels={"value": "₹", "variable": ""},
            color_discrete_sequence=[TEAL, INDIGO, AMBER, "#0b192c"],
        )
        fig.update_layout(hovermode="x unified")
        chart(fig, 440)
        fin = g.iloc[-1].sort_values(ascending=False)
        start = prices.index[0]
        insight(
            "How each portfolio grew",
            [
                f"If you had invested <b>₹1 lakh on {start:%d %b %Y}</b>: "
                + ", ".join(f"<b>{k}</b> {inr(1e5 * v)} ({v:.1f}×, {v - 1:+.0%})" for k, v in fin.items())
                + ".",
                f"Best performer here: <b>{fin.index[0]}</b>.",
            ],
            "Every line starts at ₹1.",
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
def page_ardl(v: str):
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
                        f"Ljung-Box (10) p = <b>{lb:.3f}</b> · Jarque-Bera p = <b>{jb:.3f}</b>.",
                    ],
                    "Good residuals look like white noise without serial correlation.",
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

    elif v == "equity":
        eq = pd.DataFrame({"Strategy": capital * bt["equity"], "Buy & Hold": capital * bt["bh"]})
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(eq.index).ffill()
            eq["NIFTY 50"] = capital * n50 / n50.dropna().iloc[0]
        fig = px.line(eq, title=f"Growth of {inr(capital)}", labels={"value": "₹", "variable": ""}, color_discrete_sequence=[TEAL, INDIGO, "#0b192c"])
        fig.update_layout(hovermode="x unified")
        chart(fig, 460)
        insight(
            "Money made",
            [
                f"{inr(capital)} with {tag} → <b>{inr(capital * bt['equity'].iloc[-1])}</b> ({s_tr:+.1%}).",
                f"Buy-and-hold → <b>{inr(capital * bt['bh'].iloc[-1])}</b> ({b_tr:+.1%}).",
            ],
        )

    elif v == "drawdown":
        ddf = pd.DataFrame({"Strategy": an.drawdown_series(bt["equity"]), "Buy & Hold": an.drawdown_series(bt["bh"])})
        fig = px.line(ddf, title="Drawdown", labels={"value": "Drawdown", "variable": ""}, color_discrete_sequence=[TEAL, INDIGO])
        fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 440)
        sd, bd = mt.loc["Max drawdown", "Strategy"], mt.loc["Max drawdown", "Buy & Hold"]
        insight("Downside protection", [f"Worst fall — strategy: <b>{sd:.1%}</b>, buy-and-hold: <b>{bd:.1%}</b>."])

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

    elif v == "heatmap":
        grid = c_grid(price, cost, rf, years)
        fig = px.imshow(
            grid.astype(float),
            text_auto=".2f",
            color_continuous_scale="Teal",
            aspect="auto",
            title=f"{bank}: Sharpe ratio for each SMA pair",
            labels=dict(color="Sharpe"),
        )
        chart(fig, 500)
        cells = grid.astype(float).stack().dropna()
        if len(cells):
            bs, bl = sorted(cells.idxmax())
            insight(
                "Which settings worked best?",
                [
                    f"The best pair was a <b>{bs}-day</b> and <b>{bl}-day</b> average, with a Sharpe of <b>{cells.max():.2f}</b>.",
                    f"Across all pairs the Sharpe ran from {cells.min():.2f} to {cells.max():.2f}, "
                    f"and <b>{(cells > 0).mean():.0%}</b> of pairs were above zero.",
                ],
                "Look for a broad dark patch. A single dark cell surrounded by pale ones is probably a fluke.",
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

    elif v == "ardl":
        rows = []
        with st.spinner("Fitting ARDL for every bank in both windows…"):
            for dep_b in BANKS:
                ex = tuple(b for b in BANKS if b != dep_b)[:MAX_ARDL_X]
                for k, df in data_by_period.items():
                    try:
                        o = c_ardl(an.log_returns(df) * 100, dep_b, ex, 3, 3, "aic")
                        nsig = int(((o["coefs"]["p-value"] < 0.05) & (o["coefs"].index != "const")).sum())
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": str(o["order"]), "R²": o["r2"], "AIC": o["aic"], "Significant terms": nsig})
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
        fig = px.imshow(
            sel.T * 100,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=DIVERGING,
            color_continuous_midpoint=0,
            title="Calendar-year returns (%)",
        )
        fig.update_xaxes(type="category")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        fig.update_traces(xgap=3, ygap=3)
        chart(fig, 380)
        cells = sel[BANKS].stack().dropna()
        if len(cells):
            hi, lo = cells.idxmax(), cells.idxmin()
            insight(
                "Best and worst years",
                [
                    f"Best: <b>{hi[1]}</b> in {hi[0]} (<b>{cells.max():+.1%}</b>). "
                    f"Worst: <b>{lo[1]}</b> in {lo[0]} (<b>{cells.min():+.1%}</b>).",
                ],
                "Green years made money and red years lost it. The first and last years may cover only part of the year.",
            )

    elif v == "explorer":
        PER = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}
        c1, c2, c3 = st.columns([3, 1, 1])
        c1.multiselect("Banks to compare", list(BANK_UNIVERSE), key="p_exp_banks")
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
        reb = cl.apply(lambda s: s / s.dropna().iloc[0] * 100)
        bench_n = st.session_state.p_exp_bench
        fig = go.Figure()
        # The chosen banks keep their usual colours; other banks take the unused ones
        spare = [c for c in COLORS if c not in color_map.values()] + ["#0369a1", "#a16207", "#be185d", "#334155"]
        extra = [c for c in reb.columns if c not in color_map and c != bench_n]
        cols_ = {**color_map, **{c: spare[i % len(spare)] for i, c in enumerate(extra)}, bench_n: INK}
        for c in reb.columns:
            fig.add_trace(go.Scatter(x=reb.index, y=reb[c], name=c, mode="lines",
                                     line=dict(color=cols_[c], width=3 if c == bench_n else 2,
                                               dash="dash" if c == bench_n else None)))
        fig.update_layout(title=f"Growth of 100 — last {st.session_state.p_exp_per}", hovermode="x unified")
        chart(fig, 470)
        fin = (reb.ffill().iloc[-1] / 100 - 1).drop(labels=[bench_n], errors="ignore").dropna().sort_values(ascending=False)
        if len(fin):
            insight(
                "Who grew the most?",
                [
                    f"<b>{fin.index[0]}</b> led with <b>{fin.iloc[0]:+.1%}</b>."
                    + (f" <b>{fin.index[-1]}</b> came last at {fin.iloc[-1]:+.1%}." if len(fin) > 1 else ""),
                    (f"{bench_n} returned <b>{reb[bench_n].ffill().iloc[-1] / 100 - 1:+.1%}</b> over the same period."
                     if bench_n in reb.columns else ""),
                ],
                "Every line starts at 100, so 150 means up 50%.",
            )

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
        unit = "week" if weekly else "day"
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
        ma50 = float(df["Close"].rolling(50).mean().iloc[-1]) if len(df) > 50 else np.nan
        insight(
            "What the candles show",
            [
                f"<b>{name}</b> closed at <b>{last_:,.2f}</b>, {last_ / first_ - 1:+.1%} over {st.session_state.p_cs_per}.",
                (f"That is {abs(last_ / ma50 - 1):.1%} {'above' if last_ >= ma50 else 'below'} its 50-{unit} average."
                 if np.isfinite(ma50) else ""),
                f"Highest price in this period: {df['High'].max():,.2f}. Lowest: {df['Low'].min():,.2f}.",
            ],
            "A green candle closed higher than it opened, a red one lower. The thin lines reach that period's high and low.",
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


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching fundamentals from Yahoo Finance…")
def fetch_info_many(syms: tuple) -> dict:
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor

    def one(s):
        try:
            return s, dict(yf.Ticker(s).info or {})
        except Exception:
            return s, {}

    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(ex.map(one, syms))


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching company data…")
def fetch_company(sym: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(sym)
    out = {"info": {}, "divs": None, "income": None, "balance": None, "calendar": {}}
    for k, fn in [
        ("info", lambda: dict(t.info or {})),
        ("divs", lambda: t.dividends),
        ("income", lambda: t.income_stmt),
        ("balance", lambda: t.balance_sheet),
        ("calendar", lambda: t.calendar),
    ]:
        try:
            out[k] = fn()
        except Exception:
            pass
    return out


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


def ratios(info: dict) -> dict:
    g = lambda *ks: next((info[k] for k in ks if info.get(k) not in (None, "", "Infinity")), np.nan)
    dy = info.get("trailingAnnualDividendYield")
    if dy in (None, 0) and info.get("dividendYield") not in (None, ""):
        dy = float(info["dividendYield"]) / 100
    to_f = lambda x: float(x) if isinstance(x, (int, float, np.floating)) else np.nan
    return {
        "Name": info.get("longName") or info.get("shortName") or "",
        "Price": to_f(g("currentPrice", "regularMarketPrice")),
        "Mkt cap (₹ cr)": to_f(g("marketCap")) / 1e7,
        "P/E": to_f(g("trailingPE")),
        "Fwd P/E": to_f(g("forwardPE")),
        "P/B": to_f(g("priceToBook")),
        "EPS": to_f(g("trailingEps")),
        "Book value": to_f(g("bookValue")),
        "Div. yield": to_f(dy if dy is not None else np.nan),
        "ROE": to_f(g("returnOnEquity")),
        "ROA": to_f(g("returnOnAssets")),
        "Beta": to_f(g("beta")),
        "52W high": to_f(g("fiftyTwoWeekHigh")),
        "52W low": to_f(g("fiftyTwoWeekLow")),
        "Avg volume": to_f(g("averageVolume")),
    }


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


def _mv_rows(df: pd.DataFrame, kind: str) -> str:
    html = ""
    for i, (n, r) in enumerate(df.iterrows(), start=1):
        up = r["pct"] >= 0
        right = (
            f'<span class="{"mk-up" if up else "mk-dn"}">{"▲" if up else "▼"} {abs(r["pct"]):.2%}</span>'
            if kind != "active"
            else f'<b>₹{r["Value (₹ cr)"]:,.0f} cr</b>'
        )
        html += (
            f'<div class="mv-row"><span class="mv-rank">{i}</span><div class="mv-name"><b>{r["Bank"]}</b>'
            f'<span>₹{r["last"]:,.2f} · {r["Sector"]}</span></div>{right}</div>'
        )
    return html


def page_research(v: str):
    if v == "movers":
        uq, src = _universe_quotes()
        if uq.empty:
            st.warning("Market movers need live data from Yahoo Finance.")
            return
        g = uq.sort_values("pct", ascending=False)
        act = uq.dropna(subset=["Value (₹ cr)"]).sort_values("Value (₹ cr)", ascending=False)
        n_up, n_dn = int((uq["pct"] > 0).sum()), int((uq["pct"] < 0).sum())
        n_flat = len(uq) - n_up - n_dn
        st.markdown(
            f'<div class="breadth"><div class="breadth-txt"><span><b class="pos">{n_up} up</b></span>'
            + (f"<span>{n_flat} unchanged</span>" if n_flat else "")
            + f'<span><b class="neg">{n_dn} down</b></span></div><div class="breadth-bar">'
            f'<div style="flex:{n_up};background:{GAIN}"></div><div style="flex:{n_flat};background:#cbd5e1"></div>'
            f'<div style="flex:{n_dn};background:{LOSS}"></div></div></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3, gap="large")
        c1.markdown(f'<div class="mv-card"><div class="mv-h up">Top gainers</div>{_mv_rows(g.head(5), "g")}</div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="mv-card"><div class="mv-h dn">Top losers</div>{_mv_rows(g.tail(5).iloc[::-1], "l")}</div>', unsafe_allow_html=True)
        if len(act):
            c3.markdown(f'<div class="mv-card"><div class="mv-h">Most active (value traded)</div>{_mv_rows(act.head(5), "active")}</div>', unsafe_allow_html=True)

    elif v == "screener":
        try:
            info = fetch_info_many(tuple(BANK_UNIVERSE.values()))
        except Exception:
            info = {}
        rows = {BANK_UNIVERSE_SYM[s]: ratios(i) for s, i in info.items() if i}
        if not rows:
            st.warning("The screener needs fundamentals from Yahoo Finance.")
            return
        df = pd.DataFrame(rows).T
        df.insert(0, "Sector", ["PSU" if b in PSU_BANKS else "Private" for b in df.index])
        num = [c for c in df.columns if c not in ("Sector", "Name")]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        for c in ("Div. yield", "ROE", "ROA"):
            df[c] = df[c] * 100
        for k, val in {"p_scr_sec": "All", "p_scr_pe": 0.0, "p_scr_pb": 0.0, "p_scr_cap": 0, "p_scr_dy": 0.0, "p_scr_roe": 0.0}.items():
            init(k, val)
        st.radio("Banks", ["All", "PSU", "Private"], key="p_scr_sec", horizontal=True)
        f = st.columns(5)
        f[0].number_input("Max P/E", 0.0, 200.0, step=1.0, key="p_scr_pe", help="0 means no limit")
        f[1].number_input("Max P/B", 0.0, 20.0, step=0.1, key="p_scr_pb", help="0 means no limit")
        f[2].number_input("Min market cap (₹ cr)", 0, 2_000_000, step=10_000, key="p_scr_cap")
        f[3].number_input("Min dividend yield (%)", 0.0, 20.0, step=0.5, key="p_scr_dy")
        f[4].number_input("Min ROE (%)", 0.0, 50.0, step=1.0, key="p_scr_roe")
        ss, keep = st.session_state, pd.Series(True, index=df.index)
        if ss.p_scr_sec != "All":
            keep &= df["Sector"] == ss.p_scr_sec
        for key, c, is_max in (("p_scr_pe", "P/E", True), ("p_scr_pb", "P/B", True), ("p_scr_cap", "Mkt cap (₹ cr)", False),
                               ("p_scr_dy", "Div. yield", False), ("p_scr_roe", "ROE", False)):
            if ss[key] > 0:
                keep &= (df[c] <= ss[key]) if is_max else (df[c] >= ss[key])
        hit = df[keep].sort_values("Mkt cap (₹ cr)", ascending=False)
        hit = hit.round({"Mkt cap (₹ cr)": 0, "Avg volume": 0})
        st.markdown(f'<div class="sec-note"><b>{len(hit)} of {len(df)}</b> banks match. Set a filter to 0 to switch it off.</div>',
                    unsafe_allow_html=True)
        if hit.empty:
            st.info("No bank meets all of these limits. Loosen one of the filters.")
            return
        two = st.column_config.NumberColumn(format="%.2f")
        pc = st.column_config.NumberColumn(format="%.1f%%")
        st.dataframe(
            hit,
            width="stretch",
            height=min(620, 38 + 35 * len(hit)),
            column_config={
                **{c: two for c in ("Price", "P/E", "Fwd P/E", "P/B", "EPS", "Book value", "Beta", "52W high", "52W low")},
                **{c: pc for c in ("Div. yield", "ROE", "ROA")},
                "Mkt cap (₹ cr)": st.column_config.NumberColumn(format="localized"),
                "Avg volume": st.column_config.NumberColumn(format="localized"),
            },
        )
        pts = hit.dropna(subset=["P/B", "ROE"])
        if len(pts) > 1:
            fig = px.scatter(pts, x="ROE", y="P/B", color="Sector", text=pts.index, title="Price against profitability",
                             color_discrete_map={"PSU": TEAL, "Private": INDIGO},
                             labels={"ROE": "Return on equity (%)", "P/B": "Price to book"})
            fig.update_traces(textposition="top center", textfont=dict(size=11, color=INK),
                              marker=dict(size=12, line=dict(color="#ffffff", width=2)))
            chart(fig, 460)
            insight(
                "Reading the map",
                ["Banks low and to the right earn more on their equity for each rupee you pay."],
                "Price to book compares the share price with the bank's net assets. A low P/B can also signal bad-loan worries, "
                "so treat it as a starting point for research.",
            )

    elif v == "fundamentals":
        opts = list(BANK_UNIVERSE)
        init("p_fund_bank", SYM_TO_NAME.get(BANKS[0], opts[0]))
        st.selectbox("Company", opts, key="p_fund_bank")
        name = st.session_state.p_fund_bank
        sym = BANK_UNIVERSE[name]
        short = sym.replace(".NS", "")
        try:
            co = fetch_company(sym)
        except Exception:
            co = {}
        info = co.get("info") or {}
        if not info:
            st.warning("Company fundamentals need Yahoo Finance, which isn't reachable right now.")
            return
        r = ratios(info)
        st.markdown(
            f'<div class="co-head"><div><div class="co-name">{r["Name"] or name}</div>'
            f'<div class="co-sub">NSE: {short}</div></div>'
            f'<div class="co-px">₹{r["Price"]:,.2f}</div></div>'
            if np.isfinite(r["Price"])
            else f'<div class="co-head"><div class="co-name">{name}</div></div>',
            unsafe_allow_html=True,
        )
        cal = co.get("calendar") if isinstance(co.get("calendar"), dict) else {}
        evs = []
        for lab, key in (("Next earnings", "Earnings Date"), ("Ex-dividend date", "Ex-Dividend Date")):
            d = cal.get(key)
            d = d[0] if isinstance(d, (list, tuple)) and d else d
            if d:
                try:
                    evs.append(f'<div class="ev"><span>{lab}</span><b>{pd.Timestamp(d):%d %b %Y}</b></div>')
                except Exception:
                    pass
        if evs:
            st.markdown('<div class="ev-row">' + "".join(evs) + "</div>", unsafe_allow_html=True)

        lo52, hi52 = r["52W low"], r["52W high"]
        if np.isfinite(lo52) and np.isfinite(hi52) and hi52 > lo52 and np.isfinite(r["Price"]):
            at = min(max((r["Price"] - lo52) / (hi52 - lo52), 0), 1)
            st.markdown(
                f'<div class="range52"><div class="fc-lbl">52-week range: now {at:.0%} of the way from low to high</div>'
                f'<div class="mk-range"><span>₹{lo52:,.2f}</span><div class="mk-rbar"><i style="left:{at * 100:.0f}%"></i></div>'
                f'<span>₹{hi52:,.2f}</span></div></div>',
                unsafe_allow_html=True,
            )
        num = lambda x, f_: format(x, f_) if np.isfinite(x) else "–"
        st.markdown(
            '<div class="kpis">'
            + kpi("Market cap", f'{inr(r["Mkt cap (₹ cr)"])} cr' if np.isfinite(r["Mkt cap (₹ cr)"]) else "–")
            + kpi("P/E", num(r["P/E"], ".1f"), "price ÷ yearly earnings")
            + kpi("P/B", num(r["P/B"], ".2f"), "price ÷ net assets")
            + kpi("EPS", f'₹{num(r["EPS"], ".2f")}', "earnings per share")
            + kpi("Dividend yield", num(r["Div. yield"], ".2%"))
            + kpi("ROE", num(r["ROE"], ".1%"), "profit on equity")
            + kpi("ROA", num(r["ROA"], ".2%"), "profit on assets")
            + kpi("Beta", num(r["Beta"], ".2f"), "Yahoo Finance figure")
            + "</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="large")
        inc, divs = co.get("income"), co.get("divs")
        if inc is not None and len(inc) and "Net Income" in inc.index:
            ni = pd.to_numeric(inc.loc["Net Income"], errors="coerce").dropna().sort_index() / 1e7
            if len(ni):
                fig = go.Figure(go.Bar(x=[f"FY{pd.Timestamp(d):%y}" for d in ni.index], y=ni.values, width=0.5,
                                       marker_color=[TEAL if x >= 0 else LOSS for x in ni], text=[f"{x:,.0f}" for x in ni],
                                       textposition="outside", cliponaxis=False))
                fig.update_layout(title="Net profit (₹ crore)")
                with c1:
                    chart(fig, 340)
        if divs is not None and len(divs):
            dy_ = divs.groupby(pd.DatetimeIndex(divs.index).year).sum().tail(8)
            fig = go.Figure(go.Bar(x=[str(y) for y in dy_.index], y=dy_.values, width=0.5, marker_color=INDIGO,
                                   text=[f"{x:.2f}" for x in dy_], textposition="outside", cliponaxis=False))
            fig.update_xaxes(type="category")
            fig.update_layout(title="Dividend per share by year (₹)")
            with c2:
                chart(fig, 340)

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
# ROUTER
# ===========================================================================
sec, view = st.session_state.section, st.session_state.view
_turn = st.session_state.get("turn_n", 0) % 2
if _turn:
    st.empty()  # shifts the page's slot, so the browser builds a fresh page and plays the animation
with st.container(key=f"pg_{st.session_state.get('turn_dir', 'fwd')}{_turn}"):
    if sec == "home" or sec not in SECTIONS:
        page_home()
    elif view is None:
        page_folder(sec)
    else:
        view_header(sec, view)
        {
            "market": page_market,
            "research": page_research,
            "data": page_data,
            "portfolio": page_portfolio,
            "ardl": page_ardl,
            "algo": page_algo,
            "compare": page_compare,
        }[sec](view)
        prev_next(sec, view)
