"""
PSU Bank Stocks – Financial Analytics App
Portfolio Optimisation · ARDL · Algorithmic Trading  (1-Year & 5-Year)

Navigation works like a folder explorer: open a folder in the sidebar, then
click an item to see one chart at a time with an auto-generated summary.
Run locally:   streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics as an

st.set_page_config(page_title="PSU Bank Analytics", page_icon="🏦", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DEFAULT_TICKERS = ["CENTRALBK.NS", "IOB.NS", "CANBK.NS", "UCOBANK.NS"]
APP_TITLE = "PSU Bank Analytics"
APP_SUBTITLE = "Financial Analytics Project · NMIMS Bengaluru"
PERIODS = {"1 Year": 1, "5 Years": 5}
BUNDLED = Path(__file__).parent / "data" / "prices_5y.csv"
COLORS = ["#167d8d", "#d49a35", "#5276b8", "#c65d65", "#8064a2", "#64748b"]
ARDL_FORMS = ["Log returns (stationary)", "Log prices (levels)"]

# Folder structure: section -> (icon, title, short description)
SECTIONS = {
    "market": ("", "Market & NIFTY", "Live prices, comparison with NIFTY, beta, returns by year and a bank explorer."),
    "research": ("", "Research & Alerts", "Market movers, a screener, company fundamentals, news sentiment and price alerts."),
    "data": ("", "Data & EDA", "Prices, returns, risk, correlation and drawdowns for the four banks."),
    "portfolio": ("", "Portfolio Optimisation", "Markowitz mean-variance: Max Sharpe, Min Variance, efficient frontier."),
    "ardl": ("", "ARDL Model", "How one bank's returns depend on its own past and on the other banks."),
    "algo": ("", "Algorithmic Trading", "Rule-based strategies backtested against buy-and-hold."),
    "compare": ("", "1Y vs 5Y", "Every analysis side by side for both time windows."),
}
# Items inside each folder: (key, label, description)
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
        ("scoreboard", "Strategy scoreboard", "All strategies on all four banks"),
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
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, button { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; letter-spacing: -0.01em; }
.stApp { background: #f4f6fb; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1f4b 0%, #10296a 60%, #163a8c 100%); }
[data-testid="stSidebar"] * { color: #e7edff; }
[data-testid="stSidebar"] .stButton button {
  width: 100%; justify-content: flex-start; text-align: left; background: transparent;
  border: 1px solid rgba(255,255,255,0.10); border-radius: 12px; padding: 0.55rem 0.9rem;
  font-weight: 500; transition: all .15s ease; }
[data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,0.10); border-color: rgba(255,255,255,0.35); }
[data-testid="stSidebar"] .stButton button p { color: #e7edff; }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #fbbf24, #f97316) !important; border: none !important; }
[data-testid="stSidebar"] button[kind="primary"] p, [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
  color: #0b1f4b !important; font-weight: 700; }
[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button,
[data-testid="stSidebar"] [data-testid="column"] .stButton button { border: none; padding: 0.35rem 0.75rem; font-size: 0.86rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: #ffffff; border-radius: 12px; border: none; }
[data-testid="stSidebar"] [data-testid="stExpander"] * { color: #0b1f4b !important; }
.brand { padding: 6px 4px 14px; border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 12px; }
.brand .logo { font-size: 2rem; }
.brand .name { font-family: 'Poppins', sans-serif; font-size: 1.35rem; font-weight: 700; color: #fff; }
.brand .sub { font-size: 0.78rem; color: #a9b8e8 !important; }
.nav-label { font-size: 0.72rem; letter-spacing: .12em; color: #8fa3dd !important; margin: 14px 0 6px 4px; font-weight: 600; }

/* ---------- Hero ---------- */
.hero { background: linear-gradient(120deg, #0b1f4b 0%, #1e40af 55%, #0ea5e9 100%); border-radius: 22px;
  padding: 26px 32px; color: #fff; box-shadow: 0 12px 32px rgba(30,64,175,.25); margin-bottom: 20px; }
.hero h1 { color: #fff !important; margin: 0; font-size: 2rem; line-height: 1.2; }
.hero p { color: #dbeafe; margin: 6px 0 0; font-size: 1rem; }
.badge { display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.30);
  padding: 4px 12px; border-radius: 999px; font-size: .78rem; margin: 14px 6px 0 0; color: #fff; }
.crumb { font-size: .85rem; color: #bfdbfe; margin-bottom: 6px; }

/* ---------- Cards ---------- */
.card { background: #fff; border-radius: 18px; padding: 20px 20px 14px; border: 1px solid #e5e9f2;
  box-shadow: 0 4px 16px rgba(15,23,42,.05); min-height: 205px; position: relative; overflow: hidden; }
.card:before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 5px;
  background: linear-gradient(90deg, #2563eb, #0ea5e9); }
.card .icon { font-size: 2rem; }
.card .title { font-family: 'Poppins', sans-serif; font-weight: 600; font-size: 1.1rem; color: #0f172a; margin: 6px 0 4px; }
.card .desc { color: #475569; font-size: .9rem; margin-bottom: 10px; }
.chip { display: inline-block; background: #eef2ff; color: #3730a3; border-radius: 999px; padding: 2px 10px;
  font-size: .72rem; margin: 0 4px 4px 0; }
.mini { background: #fff; border: 1px solid #e5e9f2; border-radius: 14px; padding: 14px 16px; min-height: 92px; }
.mini .t { font-weight: 600; color: #0f172a; } .mini .d { color: #64748b; font-size: .85rem; }

/* ---------- Insight box ---------- */
.insight { background: linear-gradient(135deg, #f0f9ff 0%, #eef2ff 100%); border-left: 5px solid #2563eb;
  border-radius: 16px; padding: 16px 22px; margin: 10px 0 18px; }
.insight .ttl { font-family: 'Poppins', sans-serif; font-weight: 600; color: #1e3a8a; margin-bottom: 6px; font-size: 1.02rem; }
.insight ul { margin: 0; padding-left: 1.1rem; } .insight li { margin: 4px 0; color: #1e293b; }
.insight .how { margin-top: 10px; padding-top: 10px; border-top: 1px dashed #c7d2fe; color: #475569; font-size: .9rem; }

/* ---------- Metrics, buttons, tables ---------- */
[data-testid="stMetric"] { background: #fff; border: 1px solid #e5e9f2; border-radius: 16px; padding: 14px 18px;
  box-shadow: 0 3px 12px rgba(15,23,42,.05); }
[data-testid="stMetricLabel"] p { color: #64748b !important; font-weight: 500; }
[data-testid="stMetricValue"] { color: #0f172a !important; font-family: 'Poppins', sans-serif; }
[data-testid="stMain"] .stButton button, section.main .stButton button, [data-testid="stMain"] .stDownloadButton button {
  border-radius: 12px; border: 1px solid #c7d2fe; background: #fff; color: #1e3a8a; font-weight: 600; }
[data-testid="stMain"] .stButton button:hover { background: #eef2ff; border-color: #6366f1; }
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #2563eb, #0ea5e9) !important; color: #fff !important; border: none !important; }
[data-testid="stMain"] button[kind="primary"] p, [data-testid="stMain"] button[data-testid="stBaseButton-primary"] p { color: #fff !important; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: #fff; border-radius: 16px; padding: 8px;
  border: 1px solid #e5e9f2; box-shadow: 0 3px 12px rgba(15,23,42,.04); }
[data-testid="stMain"] [data-testid="stExpander"] { background: #fff; border-radius: 14px; border: 1px solid #e5e9f2; }

/* Refined editorial finance theme */
.stApp { background: #f3f6fa; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#10243a 0%,#18344d 100%); }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
 background: #c6e9e3 !important; border: 1px solid #c6e9e3 !important; }
[data-testid="stSidebar"] button[kind="primary"] p, [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p { color:#123c3a !important; }
.brand .name { font-size:1.4rem; letter-spacing:-.035em; }
.brand .sub { color:#b5cbd8 !important; }
.hero { background:linear-gradient(115deg,#10243a 0%,#194b60 58%,#197d79 100%); box-shadow:0 12px 30px rgba(16,36,58,.16); padding:32px; border-radius:20px; }
.hero h1 { letter-spacing:-.045em; font-size:2.15rem; }
.hero p,.crumb { color:#d2e8ed; }
.badge { background:rgba(255,255,255,.10); border-color:rgba(255,255,255,.22); }
.card { min-height:155px; padding:22px; border-radius:16px; border:1px solid #dce5ed; box-shadow:0 5px 18px rgba(16,36,58,.06); }
.card:before { height:4px; background:linear-gradient(90deg,#147d80,#4ba99c); }
.card .title { color:#15354a; font-size:1.15rem; margin:4px 0 8px; }
.card .desc { color:#52677a; }
.chip { background:#e8f3f1; color:#245c5a; }
.insight { background:#eaf5f3; border-left-color:#16827b; }
.insight .ttl { color:#155e59; }
[data-testid="stMetric"] { border:1px solid #dce5ed; border-radius:16px; }
[data-testid="stMetricValue"] { color:#15354a !important; }
[data-testid="stMain"] .stButton button, section.main .stButton button { border-color:#c6d9df; color:#17495a; }
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] button[data-testid="stBaseButton-primary"] { background:linear-gradient(90deg,#176b76,#16877f) !important; }
[data-testid="stMain"] .stButton button:hover { border-color:#16827b; background:#e8f3f1; }

/* Light, high-contrast navigation and equal-sized clickable home tiles. */
[data-testid="stSidebar"] { background:#f3f7f8; border-right:1px solid #dce5e8; }
[data-testid="stSidebar"] *, [data-testid="stSidebar"] .brand .name,
[data-testid="stSidebar"] .brand .sub, [data-testid="stSidebar"] .nav-label { color:#000 !important; }
[data-testid="stSidebar"] .stButton button { background:#fff; border:1px solid #d6e2e4; }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] { background:#dcefeb !important; }
.home-intro { padding: 30px 0 24px; border-bottom: 1px solid #cbdcde; margin-bottom: 24px; }
.home-intro h1 { color:#000 !important; font-size:2.25rem; letter-spacing:-.04em; margin:0; }
.home-intro p { color:#000 !important; font-size:1rem; margin:8px 0 0; }
[data-testid="stMain"] .st-key-home_analysis .stButton button {
  height:220px; min-height:220px; width:100%; display:flex; align-items:flex-start;
  justify-content:flex-start; text-align:left; padding:26px 22px; border-radius:18px;
  border:1px solid #c7dadd; border-top:5px solid #16827b; background:#fff;
  box-shadow:0 6px 18px rgba(16,36,58,.09); white-space:normal;
}
[data-testid="stMain"] .st-key-home_analysis .stButton button:hover {
  background:#e8f4f2; border-color:#16827b; box-shadow:0 8px 22px rgba(16,36,58,.14);
}
[data-testid="stMain"] .st-key-home_analysis .stButton button p { color:#000 !important; font-size:1rem; }
[data-testid="stMain"] .st-key-home_analysis .stButton button strong { color:#000 !important; font-size:1.35rem; }

/* Consistent light-mode contrast and restrained financial dashboard styling. */
.stApp { background:#f2f5f8 !important; color:#000 !important; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stMain"] p, [data-testid="stMain"] label,
[data-testid="stMain"] li, [data-testid="stMain"] [data-testid="stMetricLabel"] *,
[data-testid="stMain"] [data-testid="stMetricValue"], .insight *, .crumb { color:#000 !important; }
.hero { background:#e5edf3; border:1px solid #cbd7e2; box-shadow:none; }
.hero h1, .hero p, .hero .crumb { color:#000 !important; }
[data-testid="stSidebar"] { background:#edf2f5 !important; }
[data-testid="stSidebar"] .stButton button { background:transparent; border:1px solid transparent; }
[data-testid="stSidebar"] .stButton button p { font-size:1rem; color:#000 !important; }
[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button,
[data-testid="stSidebar"] [data-testid="column"] .stButton button { background:transparent; border:0; border-left:2px solid #bdcbd5; border-radius:0; padding:0.35rem 0.65rem; }
[data-testid="stSidebar"] .stButton button:hover { background:#dce6ed; }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] { background:#d8e7e8 !important; }
[data-testid="stMain"] .st-key-home_analysis [data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid #cbd7e2; border-radius:14px; }
[data-testid="stMain"] .st-key-home_analysis .stButton button { height:auto; min-height:0; padding:0.45rem 0.55rem; border:0; border-radius:5px; background:transparent; box-shadow:none; align-items:center; }
[data-testid="stMain"] .st-key-home_analysis .stButton button p { font-size:1rem; color:#000 !important; }
[data-testid="stMain"] .st-key-home_analysis .stButton button:hover { background:#e5edf3; }
[data-testid="stMain"] .st-key-home_analysis [class*="st-key-home_"] > div .stButton button { border-left:2px solid #cbd7e2; }
.home-desc { color:#000; font-size:.92rem; min-height:4.5rem; padding:0 .5rem; }
.sub-label { color:#000; font-size:.78rem; font-weight:600; letter-spacing:.08em; padding:.5rem; border-top:1px solid #dce3ea; }
[data-testid="stMetric"] { background:#fff; border:1px solid #cbd7e2; border-radius:10px; padding:14px 16px; }
[data-testid="stMetricLabel"] p { font-size:1rem !important; font-weight:600; }
[data-testid="stMetricValue"] { font-size:1.65rem !important; }
[data-testid="stMain"] [data-testid="stMetric"] { box-shadow:none; margin-bottom:0; }
[data-testid="stMain"] .st-key-home_analysis [data-testid="stVerticalBlockBorderWrapper"] { min-height:480px; }
[data-testid="stMain"] .st-key-home_analysis [data-testid="stVerticalBlockBorderWrapper"] > div { height:100%; }
[data-testid="stMain"] .st-key-home_analysis .stButton button p { font-weight:500; }
[data-testid="stMain"] .st-key-home_analysis [class*="st-key-homecard_"] > div > div > div > .stButton:first-child button p { font-weight:700; font-size:1.15rem; }
[data-testid="stMain"] .st-key-home_analysis .stButton button { cursor:pointer; }

[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #cbd7e2; border-radius:10px; }

/* Final light-theme refinements */
.hero .badge { color:#172b3b !important; background:#f7fafc !important; border:1px solid #b8c9d5; }
.hero .crumb, .hero p, .hero h1 { color:#111 !important; }
[data-testid="stMain"] .st-key-home_analysis [data-testid="stVerticalBlockBorderWrapper"] { min-height:170px; background:#fff; }
[data-testid="stMain"] .st-key-home_analysis .stButton button p { font-size:1.35rem !important; font-weight:700; }
[data-testid="stMain"] .st-key-home_analysis .home-desc { min-height:0; padding:0 .5rem .6rem; }
[data-testid="stMain"] .st-key-home_analysis .stButton button { justify-content:flex-start; }
.return-panel, .matrix-wrap { background:#fff; border:1px solid #c7d4df; border-radius:12px; padding:12px; color:#111; }
.return-row { display:flex; justify-content:space-between; align-items:center; padding:14px 8px; border-bottom:1px solid #dce5ec; gap:8px; }
.return-row:last-child { border-bottom:0; }
.return-row strong { font-size:1.3rem; color:#173e58; }
.matrix-wrap { overflow-x:auto; }
.matrix { width:100%; border-collapse:collapse; text-align:center; font-variant-numeric:tabular-nums; color:#172b3b; }
.matrix th, .matrix td { padding:12px 8px; border:1px solid #c9d6e0; }
.matrix th { background:#e1ebf2; font-weight:700; }
.matrix td { background:#f6f9fb; }
.matrix td.diag { background:#d6e9e8; font-weight:700; }
[data-testid="stDataFrame"] { background:#f5f8fb !important; }

/* Final home tiles and compact model input headings */
[data-testid="stMain"] .st-key-home_analysis [data-testid="stVerticalBlockBorderWrapper"] {
 min-height:210px; border:1px solid #cbd7e2 !important; border-top:4px solid #326c78 !important;
 border-radius:18px; box-shadow:0 6px 18px rgba(30,52,70,.08); background:#fff;
}
[data-testid="stMain"] .st-key-home_analysis .stButton button {width:fit-content; height:auto; padding:8px 10px;}
[data-testid="stMain"] .st-key-home_analysis .stButton button p {font-size:1.45rem !important; font-weight:700;}
.input-heading {font-size:1.4rem; font-weight:700; color:#111; margin:0 0 14px; line-height:1.3;}
/* ---------- Home: design B (bank ticker cards) ---------- */
.home-head { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap;
  padding: 8px 0 18px; border-bottom: 1px solid #cbdcde; margin-bottom: 22px; }
.home-head h1 { color:#0b1a26 !important; font-size:2.1rem; letter-spacing:-.04em; margin:0; }
.home-head p { color:#3d5163 !important; margin:6px 0 0; font-size:1rem; }
.home-pill { background:#fff; border:1px solid #cbd7e2; border-radius:999px; padding:6px 14px; font-size:.85rem; color:#17212b; }
.sec-title { font-family:'Poppins',sans-serif; font-weight:600; font-size:1.15rem; color:#0b1a26; margin: 4px 0 12px; }
.tick { background:#fff; border:1px solid #cbd7e2; border-radius:16px; padding:16px 16px 12px;
  box-shadow:0 4px 14px rgba(16,36,58,.06); transition: transform .15s ease, box-shadow .15s ease; }
.tick:hover { transform: translateY(-2px); box-shadow:0 10px 22px rgba(16,36,58,.10); }
.tick-top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.tick-sym { font-family:'Poppins',sans-serif; font-weight:700; font-size:1.05rem; color:#0b1a26; }
.tick-name { font-size:.78rem; color:#5b6b7a; margin-top:1px; }
.tick-px { font-family:'Poppins',sans-serif; font-weight:600; font-size:1.55rem; color:#0b1a26; margin:10px 0 2px; }
.tick-pill { font-size:.8rem; font-weight:600; padding:3px 9px; border-radius:999px; white-space:nowrap; }
.tick-pill.up { background:#E1F5EE; color:#085041; } .tick-pill.down { background:#FCEBEB; color:#791F1F; }
.tick svg { display:block; width:100%; height:52px; margin:4px 0 6px; }
.tick-meta { display:flex; justify-content:space-between; font-size:.78rem; color:#5b6b7a;
  border-top:1px solid #e3eaf0; padding-top:8px; }
.tick-meta b { color:#17212b; font-weight:600; }
[class*="st-key-tile_"] { background:#fff !important; border:1px solid #cbd7e2 !important;
  border-top:4px solid #16827b !important; border-radius:14px !important; padding:6px 6px 4px;
  box-shadow:0 4px 14px rgba(16,36,58,.06); }
.tile-title { font-family:'Poppins',sans-serif; font-weight:600; font-size:1.2rem; color:#0b1a26; margin:4px 0 6px; }
.tile-desc { color:#3d5163; font-size:.9rem; min-height:2.8rem; }
.tile-stat { display:inline-block; background:#e8f3f1; color:#155e59; border-radius:8px; padding:4px 10px;
  font-size:.82rem; font-weight:600; margin:8px 0 4px; }
[class*="st-key-tile_"] .stButton button { background:#16827b !important; border:none !important; border-radius:10px !important; }
[class*="st-key-tile_"] .stButton button p { color:#fff !important; font-weight:600; }
[class*="st-key-tile_"] .stButton button:hover { background:#0f6b65 !important; }
[class*="st-key-quick_"] .stButton button { background:#fff; border:1px solid #cbd7e2; border-radius:10px; }
/* ---------- Portfolio cards (scorecard) ---------- */
.pf-grid { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:22px; margin:6px 0 18px; }
.pfc { background:#eef2f6; border:1px solid #e1e7ee; border-radius:20px; padding:22px 18px 10px; }
.pfc-name { text-align:center; font-family:'Poppins',sans-serif; font-weight:700; font-size:1.4rem;
  color:#0f1b2d; letter-spacing:-.02em; margin-bottom:16px; }
.pfc-sub { text-align:center; font-size:.8rem; color:#6b7686; margin:-12px 0 14px; }
.pfc-box { background:#fff; border:1px solid #edf1f5; border-radius:14px; padding:14px 18px; margin-bottom:12px; }
.pfc-box.hl { border-color:#dde1f7; box-shadow:0 8px 22px rgba(59,63,158,.12); }
.pfc-lbl { text-transform:uppercase; letter-spacing:.07em; font-size:.76rem; font-weight:600; color:#6b7686; }
.pfc-val { font-family:'Poppins',sans-serif; font-weight:700; font-size:1.75rem; margin-top:4px;
  display:flex; align-items:center; gap:8px; line-height:1.2; }
.pfc-val svg { width:22px; height:22px; }
.pos { color:#1f9d6b; } .neg { color:#c2413b; } .navy { color:#1c2a4a; } .indigo { color:#3b3f9e; }
/* ---------- Weights page ---------- */
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; vertical-align:0; }
.sec-title2 { font-family:'Poppins',sans-serif; font-weight:600; font-size:1.25rem; color:#0b1a26; margin:22px 0 4px; }
.sec-note { color:#4b5d6e; font-size:.9rem; margin-bottom:10px; }
.alloc { background:#fff; border:1px solid #dce5ed; border-radius:14px; padding:14px 16px; margin:8px 0 16px; }
.alloc-bar { display:flex; height:14px; border-radius:999px; overflow:hidden; background:#eef2f6; }
.alloc-bar div { height:100%; }
.alloc-txt { display:flex; justify-content:space-between; margin-top:8px; font-size:.88rem; color:#3d5163; }
.alloc-ok { color:#1f9d6b; font-weight:600; } .alloc-bad { color:#b7791f; font-weight:600; }
/* ---------- Light input boxes in the main area ---------- */
[data-testid="stMain"] [data-testid="stNumberInputContainer"], [data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="select"] > div {
  background:#fff !important; border:1px solid #cbd7e2 !important; border-radius:10px !important; }
[data-testid="stMain"] [data-testid="stNumberInput"] input, [data-testid="stMain"] [data-baseweb="input"] input,
[data-testid="stMain"] [data-baseweb="select"] * { background:transparent !important; color:#0b1a26 !important;
  -webkit-text-fill-color:#0b1a26 !important; font-weight:600; }
[data-testid="stMain"] [data-testid="stNumberInput"] button { background:#e8f3f1 !important; color:#16827b !important;
  border:none !important; }
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover { background:#16827b !important; color:#fff !important; }
[data-testid="stMain"] [data-testid="stNumberInput"] button svg { fill:currentColor !important; }
/* ---------- Forecast ---------- */
.fc-grid { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:14px; margin:4px 0 16px; }
.fc-card { background:#fff; border:1px solid #dce5ed; border-radius:16px; padding:14px 16px; }
.fc-card.hl { border-color:#dde1f7; box-shadow:0 8px 22px rgba(59,63,158,.10); }
.fc-lbl { text-transform:uppercase; letter-spacing:.07em; font-size:.72rem; font-weight:600; color:#6b7686; }
.fc-val { font-family:'Poppins',sans-serif; font-weight:700; font-size:1.45rem; margin-top:4px; }
.fc-sub { font-size:.8rem; color:#6b7686; margin-top:2px; }
/* ---------- Plain-language guide box ---------- */
.guide { background:#fff; border:1px solid #dce5ed; border-radius:16px; padding:16px 22px; margin:6px 0 14px; }
.guide .gt { font-family:'Poppins',sans-serif; font-weight:600; font-size:1.02rem; color:#15354a; margin-bottom:8px; }
.guide-row { display:flex; gap:12px; align-items:flex-start; padding:7px 0; border-bottom:1px dashed #e3eaf0;
  color:#1e293b; font-size:.94rem; line-height:1.5; }
.guide-row:last-child { border-bottom:0; }
.guide-key { flex:0 0 150px; font-weight:600; color:#15354a; }
.formula { background:#f3f6fb; border:1px solid #dde1f7; border-radius:12px; padding:12px 16px; margin-top:10px;
  color:#1e293b; font-size:.94rem; }
.formula b.f { color:#3b3f9e; }
/* ---------- Light inputs everywhere (fallback if the light theme file is missing) ---------- */
[data-testid="stNumberInputContainer"], [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stTextInput"] [data-baseweb="input"] {
  background:#fff !important; border:1px solid #cbd7e2 !important; border-radius:10px !important; }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input, [data-baseweb="base-input"] input {
  background:#fff !important; color:#0b1a26 !important; -webkit-text-fill-color:#0b1a26 !important; caret-color:#0b1a26; }
[data-testid="stNumberInput"] button { background:#e8f3f1 !important; color:#16827b !important; border:none !important; }
[data-testid="stNumberInput"] button:hover { background:#16827b !important; color:#fff !important; }
[data-testid="stNumberInput"] button svg { fill:currentColor !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  background:#fff !important; border:1px solid #cbd7e2 !important; border-radius:10px !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] div, [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stMultiSelect"] [data-baseweb="select"] div { background-color:transparent !important; color:#0b1a26 !important;
  -webkit-text-fill-color:#0b1a26 !important; }
[data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg { fill:#16827b !important; color:#16827b !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
  background:#fff !important; border:1px solid #cbd7e2 !important; border-radius:10px !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { background:#fff !important; color:#0b1a26 !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background:#e8f3f1 !important; }
[data-baseweb="radio"] > div:first-child { background:#fff !important; border:2px solid #9fb3c3 !important; }
[data-baseweb="radio"]:has(input:checked) > div:first-child { background:#16827b !important; border-color:#16827b !important; }
[data-baseweb="radio"]:has(input:checked) > div:first-child > div { background:#fff !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { background:#fff !important; }
.pfc-sub { min-height:1.2em; }
/* ---------- Bold headings everywhere ---------- */
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4 {
  font-family:'Poppins',sans-serif !important; font-weight:800 !important; letter-spacing:-.03em; }
.hero h1 { font-weight:800 !important; font-size:2.3rem !important; }
.sec-title { font-weight:800 !important; font-size:1.4rem !important; letter-spacing:-.02em; margin:6px 0 16px !important;
  display:flex; align-items:center; gap:10px; }
.sec-count { font-family:'Inter',sans-serif; font-weight:600; font-size:.78rem; color:#155e59; background:#e8f3f1;
  border-radius:999px; padding:3px 10px; letter-spacing:0; }
.sec-title2, .tile-title, .tick-sym, .pfc-name, .insight .ttl, .guide .gt, .input-heading { font-weight:800 !important; }

/* ---------- Home tiles: bigger and roomier ---------- */
[class*="st-key-tile_"] { padding:28px 26px 22px !important; min-height:290px; border-radius:20px !important;
  transition:transform .18s ease, box-shadow .18s ease; gap:6px; }
[class*="st-key-tile_"]:hover { transform:translateY(-4px); box-shadow:0 16px 34px rgba(16,36,58,.13) !important; }
.tile-title { font-size:1.55rem !important; margin:2px 0 10px !important; letter-spacing:-.02em; }
.tile-desc { font-size:1rem !important; line-height:1.6; min-height:3.4rem !important; }
.tile-stat { font-size:.9rem !important; padding:6px 12px !important; margin:14px 0 10px !important; }
[class*="st-key-tile_"] .stButton button { min-height:50px; font-size:1rem; }
.tick { padding:20px 20px 14px !important; border-radius:18px !important; }
[class*="st-key-quick_"] .stButton button { min-height:58px; border-radius:14px !important; border:1px solid #cbd7e2 !important;
  background:#fff !important; box-shadow:0 4px 14px rgba(16,36,58,.05); transition:all .18s ease; }
[class*="st-key-quick_"] .stButton button p { font-weight:700 !important; font-size:1.02rem !important; color:#15354a !important; }
[class*="st-key-quick_"] .stButton button:hover { border-color:#16827b !important; background:#e8f3f1 !important;
  transform:translateY(-2px); }

/* ---------- Folder sub-cards (every folder) ---------- */
[class*="st-key-sub_"] { background:#fff; border:1px solid #dce5ed; border-radius:20px; padding:24px 24px 20px;
  min-height:250px; box-shadow:0 6px 18px rgba(16,36,58,.06); position:relative; overflow:hidden;
  transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease; gap:4px; }
[class*="st-key-sub_"]::before { content:""; position:absolute; left:0; top:0; bottom:0; width:5px;
  background:linear-gradient(180deg,#16827b,#4ba99c); }
[class*="st-key-sub_"]:hover { transform:translateY(-4px); border-color:#9fd0c8; box-shadow:0 16px 34px rgba(16,36,58,.12); }
.sub-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; }
.sub-num { width:40px; height:40px; border-radius:12px; background:#e8f3f1; color:#16827b; font-family:'Poppins',sans-serif;
  font-weight:800; display:flex; align-items:center; justify-content:center; font-size:.95rem; }
.sub-tag { font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:#7a8a99; font-weight:600; }
.sub-title { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.3rem; color:#0b1a26; letter-spacing:-.02em;
  margin-bottom:6px; }
.sub-desc { color:#4b5d6e; font-size:.95rem; line-height:1.55; min-height:3rem; margin-bottom:14px; }
[class*="st-key-sub_"] .stButton button { min-height:46px; border-radius:12px !important; background:#fff !important;
  border:1.5px solid #16827b !important; transition:all .18s ease; }
[class*="st-key-sub_"] .stButton button p { color:#16827b !important; font-weight:700 !important; }
[class*="st-key-sub_"]:hover .stButton button { background:#16827b !important; }
[class*="st-key-sub_"]:hover .stButton button p { color:#fff !important; }
/* ---------- Animated teal waves background ---------- */
.stApp { background:#eaf5f3 !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"], section.main,
[data-testid="stBottomBlockContainer"] { background:transparent !important; }
[data-testid="stAppViewContainer"] { position:relative; z-index:1; }
.stApp::before, .stApp::after { content:""; position:fixed; left:0; bottom:0; width:calc(100% + 1440px);
  pointer-events:none; z-index:0; background-repeat:repeat-x; background-position:0 100%; will-change:transform; }
.stApp::before { height:300px; background-size:1440px 300px; background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 300' preserveAspectRatio='none'%3E%3Cpath d='M0,170 C240,110 480,110 720,170 C960,230 1200,230 1440,170 L1440,300 L0,300 Z' fill='%2316827b' fill-opacity='0.12'/%3E%3C/svg%3E");
  animation:tealWaveA 34s linear infinite; }
.stApp::after { height:230px; background-size:1440px 230px; background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 240' preserveAspectRatio='none'%3E%3Cpath d='M0,130 C240,170 480,170 720,130 C960,90 1200,90 1440,130 L1440,240 L0,240 Z' fill='%2316827b' fill-opacity='0.18'/%3E%3C/svg%3E");
  animation:tealWaveB 22s linear infinite; }
@keyframes tealWaveA { from { transform:translateX(0); } to { transform:translateX(-1440px); } }
@keyframes tealWaveB { from { transform:translateX(-1440px); } to { transform:translateX(0); } }
@media (prefers-reduced-motion: reduce) { .stApp::before, .stApp::after { animation:none; } }
/* ---------- Market: ticker tape, status, quote cards ---------- */
.mk-bar { display:flex; align-items:center; gap:12px; background:#0b1a26; border-radius:14px; padding:6px 8px 6px 12px;
  margin-bottom:16px; box-shadow:0 6px 18px rgba(11,26,38,.18); overflow:hidden; }
.mk-status { flex:0 0 auto; display:flex; align-items:center; gap:8px; font-size:.8rem; font-weight:600; color:#e2e8f0;
  background:rgba(255,255,255,.07); border-radius:999px; padding:5px 12px; white-space:nowrap; }
.mk-bar .mk-status { color:#e2e8f0 !important; }
.mk-dot { width:9px; height:9px; border-radius:50%; background:#94a3b8; }
.mk-status.open .mk-dot { background:#22c55e; box-shadow:0 0 0 0 rgba(34,197,94,.7); animation:mkPulse 1.6s infinite; }
.mk-status.closed .mk-dot { background:#f87171; }
@keyframes mkPulse { 0% { box-shadow:0 0 0 0 rgba(34,197,94,.6); } 70% { box-shadow:0 0 0 9px rgba(34,197,94,0); }
  100% { box-shadow:0 0 0 0 rgba(34,197,94,0); } }
.mk-tape { flex:1; overflow:hidden; white-space:nowrap; mask-image:linear-gradient(90deg,transparent,#000 4%,#000 96%,transparent); }
.mk-track { display:inline-flex; gap:34px; padding:6px 0; animation:mkTape 45s linear infinite; }
.mk-tape:hover .mk-track { animation-play-state:paused; }
@keyframes mkTape { from { transform:translateX(0); } to { transform:translateX(-50%); } }
.mk-item { font-size:.88rem; color:#cbd5e1 !important; font-variant-numeric:tabular-nums; }
.mk-item b { color:#fff !important; font-weight:700; margin-right:8px; }
.mk-up { color:#16a34a !important; font-weight:700; } .mk-dn { color:#dc2626 !important; font-weight:700; }
.mk-bar .mk-up { color:#4ade80 !important; } .mk-bar .mk-dn { color:#f87171 !important; }
.mk-chg { font-size:.82rem; font-weight:600; margin:-2px 0 4px; }
.mk-chg.pos { color:#15803d; } .mk-chg.neg { color:#b91c1c; }
.mk-range { display:flex; align-items:center; gap:8px; font-size:.72rem; color:#5b6b7a; margin-top:4px; }
.mk-rbar { flex:1; height:5px; border-radius:999px; background:linear-gradient(90deg,#fecaca,#e2e8f0,#bbf7d0); position:relative; }
.mk-rbar i { position:absolute; top:-3px; width:3px; height:11px; border-radius:2px; background:#0b1a26; transform:translateX(-50%); }
.mk-idx { background:#0b1a26; border-radius:16px; padding:16px 18px; box-shadow:0 6px 18px rgba(11,26,38,.18); }
.mk-idx-n { font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:#94a3b8 !important; font-weight:600; }
.mk-idx-v { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.6rem; color:#fff !important; margin:4px 0 2px; }
.mk-idx .mk-up { color:#4ade80 !important; } .mk-idx .mk-dn { color:#f87171 !important; }
@media (prefers-reduced-motion: reduce) { .mk-track, .mk-status.open .mk-dot { animation:none; } }
/* ---------- Research & alerts ---------- */
.mv-card { background:#fff; border:1px solid #dce5ed; border-radius:18px; padding:16px 16px 8px; box-shadow:0 6px 18px rgba(16,36,58,.06); }
.mv-h { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.05rem; color:#0b1a26; margin-bottom:8px; }
.mv-h.up { color:#15803d; } .mv-h.dn { color:#b91c1c; }
.mv-row { display:flex; align-items:center; gap:12px; padding:9px 2px; border-top:1px solid #eef2f6; }
.mv-rank { width:24px; height:24px; border-radius:8px; background:#eef4f6; color:#15354a; font-size:.78rem; font-weight:700;
  display:flex; align-items:center; justify-content:center; }
.mv-name { flex:1; display:flex; flex-direction:column; } .mv-name b { color:#0b1a26; } .mv-name span { font-size:.76rem; color:#6b7686; }
.co-head { display:flex; justify-content:space-between; align-items:center; background:#fff; border:1px solid #dce5ed;
  border-radius:18px; padding:18px 22px; margin:6px 0 14px; }
.co-name { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.45rem; color:#0b1a26; }
.co-sub { color:#5b6b7a; font-size:.88rem; } .co-px { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.8rem; color:#15354a; }
.ev-row { display:flex; gap:12px; flex-wrap:wrap; margin:0 0 14px; }
.ev { background:#e8f3f1; border-radius:12px; padding:10px 16px; display:flex; flex-direction:column; }
.ev span { font-size:.74rem; text-transform:uppercase; letter-spacing:.07em; color:#155e59; font-weight:600; } .ev b { color:#0b1a26; }
.nw { background:#fff; border:1px solid #dce5ed; border-radius:14px; padding:12px 16px; margin-bottom:10px; }
.nw-top { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:4px; }
.nw-tag { font-size:.72rem; font-weight:700; border-radius:999px; padding:2px 10px; }
.nw-tag.positive { background:#dcfce7; color:#166534; } .nw-tag.negative { background:#fee2e2; color:#991b1b; }
.nw-tag.neutral { background:#eef2f6; color:#475569; }
.nw-who { font-size:.74rem; font-weight:700; color:#15354a; background:#e8f3f1; border-radius:6px; padding:2px 8px; }
.nw-meta { font-size:.76rem; color:#6b7686; margin-left:auto; }
.nw-title a, .nw-title { font-weight:600; color:#0b1a26 !important; text-decoration:none; font-size:.98rem; line-height:1.4; }
.nw-title a:hover { color:#16827b !important; text-decoration:underline; }
.nw-sum { color:#4b5d6e; font-size:.86rem; margin-top:4px; line-height:1.5; }
.al-status { display:flex; align-items:center; gap:8px; font-size:.86rem; color:#3d5163; background:#fff; border:1px solid #dce5ed;
  border-radius:999px; padding:6px 14px; width:fit-content; margin:6px 0 10px; }
.al-row { display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#fff; border:1px solid #dce5ed; border-radius:12px;
  padding:10px 14px; } .al-row b { color:#0b1a26; } .al-row span { color:#3d5163; font-size:.9rem; }
.al-dist { color:#6b7686 !important; font-size:.82rem !important; margin-left:auto; }
.al-chip { font-size:.74rem; font-weight:700; border-radius:999px; padding:3px 10px; }
.al-chip.hit { background:#dcfce7; color:#166534 !important; } .al-chip.wait { background:#eef2f6; color:#475569 !important; }
.st-key-scr_filters { background:#fff; border:1px solid #dce5ed; border-radius:16px; padding:14px 18px 6px; }

/* ---------- Sidebar: classy dark teal ---------- */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b2730 0%,#0e3640 48%,#0a222b 100%) !important;
  border-right:1px solid rgba(255,255,255,.06) !important; }
section[data-testid="stSidebar"] * { color:#cfe3e5 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:.6rem; }
.sb-brand { display:flex; align-items:center; gap:12px; padding:4px 2px 16px; border-bottom:1px solid rgba(255,255,255,.08);
  margin-bottom:12px; }
.sb-logo { width:44px; height:44px; flex:0 0 44px; border-radius:13px; background:linear-gradient(135deg,#2dd4bf,#0e7490);
  display:flex; align-items:center; justify-content:center; box-shadow:0 8px 20px rgba(45,212,191,.35); }
section[data-testid="stSidebar"] .sb-name { font-family:'Poppins',sans-serif; font-weight:800; font-size:1.12rem;
  color:#ffffff !important; letter-spacing:-.02em; line-height:1.2; }
section[data-testid="stSidebar"] .sb-sub { font-size:.72rem; color:#7fa8ad !important; margin-top:2px; }
section[data-testid="stSidebar"] .sb-label { font-size:.66rem; letter-spacing:.18em; font-weight:700; color:#5f9aa0 !important;
  margin:16px 0 6px 6px; }
.sb-mkt { background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.09); border-radius:14px; padding:10px 12px;
  margin-bottom:4px; }
.sb-mkt-top { display:flex; justify-content:space-between; align-items:center; font-size:.68rem; letter-spacing:.14em;
  text-transform:uppercase; font-weight:700; margin-bottom:4px; }
section[data-testid="stSidebar"] .sb-mkt-top > span:first-child { color:#5f9aa0 !important; }
.sb-live { display:flex; align-items:center; gap:6px; font-size:.64rem; letter-spacing:.1em; }
.sb-live i { width:7px; height:7px; border-radius:50%; background:#f87171; display:inline-block; }
.sb-live.on i { background:#22c55e; animation:mkPulse 1.6s infinite; }
.sb-mkt-row { display:flex; justify-content:space-between; align-items:center; padding:5px 0; font-size:.8rem;
  border-top:1px solid rgba(255,255,255,.06); }
section[data-testid="stSidebar"] .sb-mkt-row b { color:#ffffff !important; font-weight:700; margin-right:8px; font-variant-numeric:tabular-nums; }
section[data-testid="stSidebar"] .sb-mkt-row em { font-style:normal; font-weight:700; font-size:.76rem; }
section[data-testid="stSidebar"] .sb-mkt-row em.u { color:#4ade80 !important; }
section[data-testid="stSidebar"] .sb-mkt-row em.d { color:#f87171 !important; }
section[data-testid="stSidebar"] .stButton button { background:transparent !important; border:1px solid transparent !important;
  border-radius:12px !important; padding:.5rem .75rem !important; justify-content:flex-start !important; box-shadow:none !important;
  transition:background .15s ease, border-color .15s ease !important; min-height:40px; }
section[data-testid="stSidebar"] .stButton button:hover { background:rgba(255,255,255,.06) !important;
  border-color:rgba(255,255,255,.08) !important; }
section[data-testid="stSidebar"] .stButton button p { color:#cfe3e5 !important; font-weight:500 !important; font-size:.94rem !important; }
section[data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"],
section[data-testid="stSidebar"] .stButton button span[class*="material"] { color:#5eead4 !important; }
section[data-testid="stSidebar"] button[kind="primary"], section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background:linear-gradient(90deg,rgba(45,212,191,.24),rgba(45,212,191,.05)) !important;
  border:1px solid rgba(94,234,212,.35) !important; box-shadow:inset 3px 0 0 #2dd4bf !important; }
section[data-testid="stSidebar"] button[kind="primary"] p, section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
  color:#ffffff !important; font-weight:700 !important; }
section[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button,
section[data-testid="stSidebar"] [data-testid="column"] .stButton button { min-height:34px; padding:.3rem .7rem !important;
  border-radius:0 10px 10px 0 !important; border:0 !important; border-left:1px solid rgba(255,255,255,.14) !important; }
section[data-testid="stSidebar"] [data-testid="stColumn"] .stButton button p,
section[data-testid="stSidebar"] [data-testid="column"] .stButton button p { font-size:.84rem !important; color:#9fbfc3 !important; }
section[data-testid="stSidebar"] [data-testid="stColumn"] button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stColumn"] button[data-testid="stBaseButton-primary"] {
  background:rgba(45,212,191,.14) !important; border-left:2px solid #2dd4bf !important; box-shadow:none !important; }
section[data-testid="stSidebar"] [data-testid="stColumn"] button[kind="primary"] p,
section[data-testid="stSidebar"] [data-testid="stColumn"] button[data-testid="stBaseButton-primary"] p { color:#ffffff !important; }
section[data-testid="stSidebar"] [role="radiogroup"] { background:rgba(255,255,255,.06); border-radius:12px; padding:4px; gap:4px !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] { flex:1; justify-content:center; margin:0 !important;
  border-radius:9px; padding:6px 10px; transition:background .15s ease; cursor:pointer; }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] > div:first-child { display:none !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
  background:linear-gradient(135deg,#2dd4bf,#14b8a6); box-shadow:0 4px 12px rgba(45,212,191,.3); }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) * { color:#06252b !important; font-weight:700 !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] { background:rgba(255,255,255,.04) !important;
  border:1px solid rgba(255,255,255,.09) !important; border-radius:14px !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { background:transparent !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] * { color:#cfe3e5 !important; }
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] input { color:#0b1a26 !important; -webkit-text-fill-color:#0b1a26 !important; }
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button, section[data-testid="stSidebar"] [data-testid="stNumberInput"] button * {
  color:#16827b !important; }
section[data-testid="stSidebar"] .sb-foot { margin-top:18px; padding-top:12px; border-top:1px solid rgba(255,255,255,.08);
  font-size:.7rem; line-height:1.7; color:#5f9aa0 !important; }
section[data-testid="stSidebar"] .sb-foot div { color:#5f9aa0 !important; }
[data-testid="stSidebarCollapseButton"] * , [data-testid="stSidebarHeader"] * { color:#9fbfc3 !important; }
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
    html = f'<div class="insight"><div class="ttl">{title}</div><ul>'
    html += "".join(f"<li>{b}</li>" for b in bullets) + "</ul>"
    if how:
        html += f'<div class="how"><b>How to read it:</b> {how}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def chart(fig, height=440):
    t = fig.layout.title.text
    if t and not str(t).startswith("<b>"):
        fig.update_layout(title=dict(text=f"<b>{t}</b>", font=dict(size=17, family="Poppins, sans-serif")))
    fig.update_layout(height=height, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Inter, sans-serif", color="#17212b", size=13), legend_title=None,
                      paper_bgcolor="#ffffff", plot_bgcolor="#f5f7fa",
                      colorway=["#285780", "#36877f", "#ad783e", "#755a87", "#65788b"])
    fig.update_xaxes(gridcolor="#dce3ea", linecolor="#aab8c5", zerolinecolor="#aab8c5", title_font_color="#17212b", tickfont_color="#17212b")
    fig.update_yaxes(gridcolor="#dce3ea", linecolor="#aab8c5", zerolinecolor="#aab8c5", title_font_color="#17212b", tickfont_color="#17212b")
    fig.update_layout(legend=dict(font=dict(color="#17212b")), title_font_color="#17212b")
    st.plotly_chart(fig, width="stretch")


def nav(section: str, view: str | None = None):
    st.session_state.section, st.session_state.view = section, view
    if section in SECTIONS and section not in st.session_state.open_folders:
        st.session_state.open_folders = st.session_state.open_folders + [section]  # opening a page opens its folder


def toggle_folder(section: str):
    """Sidebar folder click: open (and go to its page) if closed, close if open."""
    opened = list(st.session_state.open_folders)
    if section in opened:
        opened.remove(section)
        st.session_state.open_folders = opened
    else:
        nav(section)


def init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


# Keep widget values when you move between folders (Streamlit otherwise forgets them)
for _k in [k for k in st.session_state.keys() if str(k).startswith("p_")]:
    st.session_state[_k] = st.session_state[_k]

init("section", "home")
init("open_folders", [])
init("view", None)
init("p_period", "1 Year")
init("p_rf", 6.5)
init("p_tickers", ", ".join(DEFAULT_TICKERS))
init("p_source", "Live – Yahoo Finance")


# ---------------------------------------------------------------------------
# CACHED DATA & ANALYTICS
# ---------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_yahoo(tickers: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(tickers), period="5y", interval="1d",
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else \
        raw[["Close"]].rename(columns={"Close": tickers[0]})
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


TREND_UP = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
            'stroke-linejoin="round"><polyline points="3 17 9 11 13 15 21 7"/><polyline points="15 7 21 7 21 13"/></svg>')
TREND_DOWN = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
              'stroke-linejoin="round"><polyline points="3 7 9 13 13 9 21 17"/><polyline points="15 17 21 17 21 11"/></svg>')


def pf_card(name: str, ret: float, vol: float, sharpe: float, sub: str = "") -> str:
    sub_html = f'<div class="pfc-sub">{sub}</div>' if sub else ""
    cls, icon = ("pos", TREND_UP) if ret >= 0 else ("neg", TREND_DOWN)
    sh = f"{sharpe:.2f}" if np.isfinite(sharpe) else "–"
    return (f'<div class="pfc"><div class="pfc-name">{name}</div>{sub_html}'
            f'<div class="pfc-box"><div class="pfc-lbl">Expected return</div><div class="pfc-val {cls}">{ret:.2%} {icon}</div></div>'
            f'<div class="pfc-box"><div class="pfc-lbl">Volatility</div><div class="pfc-val navy">{vol:.2%}</div></div>'
            f'<div class="pfc-box hl"><div class="pfc-lbl">Sharpe ratio</div><div class="pfc-val indigo">{sh}</div></div></div>')


@st.cache_data(show_spinner="Simulating 5,000 future paths…")
def c_forecast(prices, weights, horizon, method, drift, rf):
    return an.portfolio_forecast(prices, list(weights), horizon, 5000, method, drift, rf)


# ---------------------------------------------------------------------------
# SIDEBAR — brand, window, folder explorer, settings
# ---------------------------------------------------------------------------
NAV_GROUPS = [("MARKETS", ["market", "research"]), ("ANALYSIS", ["data", "portfolio", "ardl", "algo", "compare"])]
NAV_ICONS = {"home": ":material/space_dashboard:", "market": ":material/candlestick_chart:",
             "research": ":material/travel_explore:", "data": ":material/table_chart:",
             "portfolio": ":material/donut_large:", "ardl": ":material/insights:", "algo": ":material/smart_toy:",
             "compare": ":material/compare_arrows:"}
LOGO_SVG = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#ffffff" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M3 10l9-6 9 6"/><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8"/>'
            '<path d="M3 20h18"/></svg>')

with st.sidebar:
    st.markdown(f'<div class="sb-brand"><div class="sb-logo">{LOGO_SVG}</div><div><div class="sb-name">{APP_TITLE}</div>'
                f'<div class="sb-sub">{APP_SUBTITLE}</div></div></div>', unsafe_allow_html=True)
    sb_market = st.container()
    st.markdown('<div class="sb-label">ANALYSIS WINDOW</div>', unsafe_allow_html=True)
    st.radio("Analysis window", list(PERIODS), key="p_period", horizontal=True, label_visibility="collapsed")
    st.markdown('<div class="sb-label">OVERVIEW</div>', unsafe_allow_html=True)
    st.button("Home", key="nav_home", icon=NAV_ICONS["home"], on_click=nav, args=("home",), width="stretch",
              type="primary" if st.session_state.section == "home" else "secondary")
    for grp, secs in NAV_GROUPS:
        st.markdown(f'<div class="sb-label">{grp}</div>', unsafe_allow_html=True)
        for sec in secs:
            title = SECTIONS[sec][1]
            is_open = sec in st.session_state.open_folders
            here = st.session_state.section == sec and st.session_state.view is None
            st.button(f"{title}  {'▾' if is_open else '▸'}", key=f"nav_{sec}", icon=NAV_ICONS[sec],
                      on_click=toggle_folder, args=(sec,), width="stretch", type="primary" if here else "secondary",
                      help=("Click to close" if is_open else "Click to open"))
            if is_open:
                for vk, vlabel, _ in VIEWS[sec]:
                    _, col = st.columns([0.12, 0.88])
                    col.button(vlabel, key=f"nav_{sec}_{vk}", on_click=nav, args=(sec, vk), width="stretch",
                               type="primary" if st.session_state.section == sec and st.session_state.view == vk
                               else "secondary")

    st.markdown('<div class="sb-label">SETTINGS</div>', unsafe_allow_html=True)
    with st.expander("Data & assumptions", icon=":material/tune:"):
        st.text_input("Yahoo Finance tickers", key="p_tickers",
                      help="NSE tickers end in .NS, separated by commas.")
        st.radio("Data source", ["Live – Yahoo Finance", "Bundled CSV in repo", "Upload CSV"], key="p_source")
        upload = st.file_uploader("CSV: Date + one column per bank", type="csv") \
            if st.session_state.p_source == "Upload CSV" else None
        st.number_input("Risk-free rate (% p.a.)", 0.0, 15.0, step=0.25, key="p_rf",
                        help="Current 91-day T-bill or 10-yr G-sec yield.")
    sb_footer = st.container()

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
tickers = tuple(t.strip().upper() for t in st.session_state.p_tickers.split(",") if t.strip())
source = st.session_state.p_source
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
        st.toast("Live download failed — using the bundled CSV.", icon="⚠️")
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
color_map = {b: COLORS[i % len(COLORS)] for i, b in enumerate(BANKS)}
win = period_label.lower()

# defaults that depend on the banks
for k, v in {"p_maxw": 1.0, "p_nsims": 5000, "p_ardl_dep": BANKS[0], "p_ardl_form": ARDL_FORMS[0],
             "p_ardl_p": 4, "p_ardl_q": 4, "p_ardl_ic": "aic", "p_algo_bank": BANKS[0],
             "p_algo_strat": "SMA Crossover", "p_cost": 15.0, "p_capital": 100000,
             "p_sma_s": 20, "p_sma_l": 50, "p_macd_f": 12, "p_macd_s": 26, "p_macd_sig": 9,
             "p_rsi_n": 14, "p_rsi_lo": 30, "p_rsi_hi": 70, "p_bb_w": 20, "p_bb_k": 2.0,
             "p_price_mode": "Rebased to 100", "p_sb_metric": "Total return"}.items():
    init(k, v)
for _b in BANKS:
    init(f"p_cw_{_b}", round(100 / len(BANKS), 2))
for k, v in {"p_fc_port": "Max Sharpe", "p_fc_h": "1 year", "p_fc_amt": 100000,
             "p_fc_method": "Bootstrap (historical days)", "p_fc_drift": "Historical average"}.items():
    init(k, v)
if st.session_state.p_ardl_dep not in BANKS:
    st.session_state.p_ardl_dep = BANKS[0]
if st.session_state.p_algo_bank not in BANKS:
    st.session_state.p_algo_bank = BANKS[0]
_others = [b for b in BANKS if b != st.session_state.p_ardl_dep]
_saved_x = [x for x in st.session_state.get("p_ardl_x", []) if x in _others]
st.session_state.p_ardl_x = _saved_x or _others


# ---------------------------------------------------------------------------
# MARKET DATA — NIFTY indices, live quotes, bank universe
# ---------------------------------------------------------------------------
INDICES = {"NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK", "NIFTY PSU BANK": "^CNXPSUBANK"}
BANK_UNIVERSE = {
    "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "State Bank of India": "SBIN.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS", "Axis Bank": "AXISBANK.NS", "IndusInd Bank": "INDUSINDBK.NS",
    "Bank of Baroda": "BANKBARODA.NS", "Punjab National Bank": "PNB.NS", "Canara Bank": "CANBK.NS",
    "Union Bank of India": "UNIONBANK.NS", "Indian Bank": "INDIANB.NS", "Bank of India": "BANKINDIA.NS",
    "Bank of Maharashtra": "MAHABANK.NS", "Indian Overseas Bank": "IOB.NS", "UCO Bank": "UCOBANK.NS",
    "Central Bank of India": "CENTRALBK.NS", "Punjab & Sind Bank": "PSB.NS", "IDFC First Bank": "IDFCFIRSTB.NS",
    "Federal Bank": "FEDERALBNK.NS", "AU Small Finance Bank": "AUBANK.NS", "Bandhan Bank": "BANDHANBNK.NS",
    "Yes Bank": "YESBANK.NS", "RBL Bank": "RBLBANK.NS",
}
PSU_BANKS = {"SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK", "IOB",
             "UCOBANK", "CENTRALBK", "PSB"}
SYM_TO_NAME = {v.replace(".NS", ""): k for k, v in BANK_UNIVERSE.items()}
BANK_UNIVERSE_SYM = {v: v.replace(".NS", "") for v in BANK_UNIVERSE.values()}
BENCH_CSV = Path(__file__).parent / "data" / "benchmarks_5y.csv"
_ticker_of = {label(t): t for t in tickers}


def ticker_of(b: str) -> str:
    return _ticker_of.get(b, BANK_UNIVERSE.get(SYM_TO_NAME.get(b, ""), f"{b}.NS"))


def _field(raw: pd.DataFrame, field: str, syms) -> pd.DataFrame:
    """Pull one price field out of a yfinance download, whatever its column layout."""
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
    raw = yf.download(list(syms), period=period, interval="1d", auto_adjust=True, progress=False,
                      threads=False, timeout=15)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    close = _field(raw, "Close", syms).dropna(axis=1, how="all")
    if close.empty:
        raise ValueError("Yahoo Finance returned no prices.")
    return close.sort_index().ffill()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_quotes(syms: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(syms), period="5d", interval="1d", auto_adjust=False, progress=False,
                      threads=False, timeout=10)
    if raw is None or raw.empty:
        raise ValueError("no quotes")
    c, h, l, vv = (_field(raw, f, syms) for f in ("Close", "High", "Low", "Volume"))
    rows = {}
    for t in syms:
        s = c[t].dropna()
        if len(s) < 2:
            continue
        rows[t] = {"last": float(s.iloc[-1]), "prev": float(s.iloc[-2]),
                   "high": float(h[t].dropna().iloc[-1]), "low": float(l[t].dropna().iloc[-1]),
                   "volume": float(vv[t].dropna().iloc[-1]) if vv[t].notna().any() else np.nan, "date": s.index[-1]}
    if not rows:
        raise ValueError("no quotes")
    q = pd.DataFrame.from_dict(rows, orient="index")
    q["chg"] = q["last"] - q["prev"]
    q["pct"] = q["last"] / q["prev"] - 1
    return q


@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday(syms: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(syms), period="1d", interval="5m", auto_adjust=False, progress=False,
                      threads=False, timeout=10)
    if raw is None or raw.empty:
        raise ValueError("no intraday data")
    return _field(raw, "Close", syms)


@st.cache_data(ttl=900, show_spinner="Loading price history…")
def fetch_ohlc(sym: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False,
                      threads=False, timeout=15)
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
    """Latest price and day change. Falls back to the last two closes in the loaded data if Yahoo is down."""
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

for k, v in {"p_bench": "NIFTY 50", "p_beta_bank": BANKS[0], "p_roll": "1 year", "p_show_nifty": True,
             "p_exp_banks": [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"],
             "p_exp_bench": "NIFTY 50", "p_exp_per": "3 years", "p_cs_per": "1 year", "p_cs_int": "Daily",
             "p_cs_sym": SYM_TO_NAME.get(BANKS[0], "NIFTY 50")}.items():
    init(k, v)
if BENCH_OPTS and st.session_state.p_bench not in BENCH_OPTS:
    st.session_state.p_bench = BENCH_OPTS[0]
if st.session_state.p_beta_bank not in BANKS:
    st.session_state.p_beta_bank = BANKS[0]
_years = sorted({d.year for d in prices_all.index})
init("p_years", (_years[0], _years[-1]))
if not (_years[0] <= st.session_state.p_years[0] <= st.session_state.p_years[1] <= _years[-1]):
    st.session_state.p_years = (_years[0], _years[-1])
init("p_dates", (prices_all.index[0].date(), prices_all.index[-1].date()))

with sb_market:
    _sq, _ssrc = get_quotes({"NIFTY 50": INDICES["NIFTY 50"], "NIFTY BANK": INDICES["NIFTY BANK"]})
    if not _sq.empty:
        _open = market_status()[0]
        st.markdown('<div class="sb-mkt"><div class="sb-mkt-top"><span>Markets</span>'
                    f'<span class="sb-live {"on" if _open else ""}"><i></i>{"LIVE" if _open else "CLOSED"}</span></div>'
                    + "".join(f'<div class="sb-mkt-row"><span>{lab}</span><div><b>{row["last"]:,.0f}</b>'
                              f'<em class="{"u" if row["pct"] >= 0 else "d"}">{"▲" if row["pct"] >= 0 else "▼"} '
                              f'{abs(row["pct"]):.2%}</em></div></div>' for lab, row in _sq.iterrows())
                    + "</div>", unsafe_allow_html=True)
with sb_footer:
    st.markdown(f'<div class="sb-foot"><div>Data: {data_note}</div><div>Prices to {prices_all.index[-1]:%d %b %Y}</div>'
                f'<div>Built with Streamlit · Yahoo Finance</div></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE CHROME
# ---------------------------------------------------------------------------
def hero(title: str, subtitle: str, crumb: str | None = None):
    badges = "".join(f'<span class="badge">{b}</span>' for b in [
        f"{' · '.join(BANKS)}", f"{period_label}: {prices.index.min():%d %b %Y} → {prices.index.max():%d %b %Y}",
        f"{len(prices)} trading days", f"{data_note}"])
    c = f'<div class="crumb">{crumb}</div>' if crumb else ""
    st.markdown(f'<div class="hero">{c}<h1>{title}</h1><p>{subtitle}</p>{badges}</div>', unsafe_allow_html=True)


def view_header(sec: str, vk: str):
    icon, title, _ = SECTIONS[sec]
    vlabel, vdesc = next((l, d) for k, l, d in VIEWS[sec] if k == vk)
    hero(vlabel, vdesc, crumb=f"Home  ›  {title}  ›  {vlabel}")


def prev_next(sec: str, vk: str):
    keys = [k for k, _, _ in VIEWS[sec]]
    i = keys.index(vk)
    st.write("")
    c1, c2, c3 = st.columns([1, 1, 1])
    if i > 0:
        lbl = VIEWS[sec][i - 1][1]
        c1.button(f"◀  {lbl}", key="prev", on_click=nav, args=(sec, keys[i - 1]), width="stretch")
    c2.button(f"Back to {SECTIONS[sec][1]}", key="back", on_click=nav, args=(sec,), width="stretch")
    if i < len(keys) - 1:
        lbl = VIEWS[sec][i + 1][1]
        c3.button(f"{lbl}  ▶", key="next", on_click=nav, args=(sec, keys[i + 1]), width="stretch", type="primary")


def card_grid(items, cols=3, prefix=""):
    """items: list of (icon, title, desc, chips, on_click args, button label)"""
    for row in range(0, len(items), cols):
        cs = st.columns(cols)
        for c, it in zip(cs, items[row:row + cols]):
            icon, title, desc, chips, args, btn = it
            chip_html = "".join(f'<span class="chip">{ch}</span>' for ch in chips)
            c.markdown(f'<div class="card"><div class="title">{title}</div>'
                       f'<div class="desc">{desc}</div>{chip_html}</div>', unsafe_allow_html=True)
            c.button(btn, key=f"card_{prefix}_{title}", on_click=nav, args=args, width="stretch")
        st.write("")


# ===========================================================================
# HOME
# ===========================================================================
BANK_NAMES = dict(SYM_TO_NAME)


def sparkline(s: pd.Series, up: bool, w: int = 240, h: int = 52) -> str:
    """Small SVG line + area chart from a price series."""
    idx = np.linspace(0, len(s) - 1, min(90, len(s))).astype(int)
    v = s.iloc[idx].to_numpy(dtype=float)
    lo, hi = v.min(), v.max()
    y = h - 4 - (v - lo) / (hi - lo if hi > lo else 1) * (h - 8)
    x = np.linspace(0, w, len(v))
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    line, fill = ("#0F6E56", "#E1F5EE") if up else ("#A32D2D", "#FCEBEB")
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<polygon points="0,{h} {pts} {w},{h}" fill="{fill}"/>'
            f'<polyline points="{pts}" fill="none" stroke="{line}" stroke-width="2" '
            f'stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>')


def page_home():
    stats = c_stats(prices, rf)
    st.markdown(f'''<div class="home-head"><div><h1>PSU Bank Analytics</h1>
    <p>Portfolio optimisation · ARDL · Algorithmic trading</p></div>
    <span class="home-pill">{period_label} · {prices.index.min():%d %b %Y} → {prices.index.max():%d %b %Y}</span></div>''',
                unsafe_allow_html=True)

    # ---- Market snapshot ----
    iq, src = get_quotes(INDICES)
    bq, _ = get_quotes({b: ticker_of(b) for b in BANKS})
    if not iq.empty:
        st.markdown('<div class="sec-title">Market today</div>', unsafe_allow_html=True)
        cols = st.columns(len(iq), gap="medium")
        for c, (lab, row) in zip(cols, iq.iterrows()):
            up = row["pct"] >= 0
            c.markdown(f'<div class="mk-idx"><div class="mk-idx-n">{lab}</div><div class="mk-idx-v">{row["last"]:,.2f}</div>'
                       f'<div class="{"mk-up" if up else "mk-dn"}">{"▲" if up else "▼"} {row["chg"]:+,.2f} '
                       f'({row["pct"]:+.2%})</div></div>', unsafe_allow_html=True)
        st.write("")

    # ---- Ticker cards ----
    st.markdown(f'<div class="sec-title">Your {len(BANKS)} banks <span class="sec-count">{period_label} return</span></div>',
                unsafe_allow_html=True)
    cols = st.columns(len(BANKS), gap="medium")
    for col, b in zip(cols, BANKS):
        r = float(stats.loc[b, "Total return"])
        up = r >= 0
        col.markdown(
            f'<div class="tick"><div class="tick-top"><div><div class="tick-sym">{b}</div>'
            f'<div class="tick-name">{BANK_NAMES.get(b, "")}</div></div>'
            f'<span class="tick-pill {"up" if up else "down"}">{"▲" if up else "▼"} {r:+.1%}</span></div>'
            f'<div class="tick-px">₹{prices[b].iloc[-1]:,.2f}</div>'
            + (f'<div class="mk-chg {"pos" if bq.loc[b, "pct"] >= 0 else "neg"}">Today {"▲" if bq.loc[b, "pct"] >= 0 else "▼"} '
               f'{bq.loc[b, "pct"]:+.2%}</div>' if b in bq.index else "")
            + f'{sparkline(prices[b], up)}'
            f'<div class="tick-meta"><span>Volatility <b>{stats.loc[b, "Ann. volatility"]:.0%}</b></span>'
            f'<span>Max DD <b>{stats.loc[b, "Max drawdown"]:.0%}</b></span></div></div>',
            unsafe_allow_html=True)

    # ---- Analysis tiles ----
    st.write("")
    st.markdown('<div class="sec-title">Explore the analysis</div>', unsafe_allow_html=True)
    po = c_portfolio(prices, rf, 1.0, 2000)
    ms = po["perf"].loc["Max Sharpe"]
    top_w = po["weights"]["Max Sharpe"].idxmax()
    corr = an.daily_returns(prices).corr().values[np.triu_indices(len(BANKS), 1)].mean()
    tiles = [
        ("portfolio", "Portfolio Optimisation", "Optimal allocations, the efficient frontier and risk–return trade-offs.",
         f"Max Sharpe {ms['Sharpe']:.2f} · top: {top_w}"),
        ("ardl", "ARDL Model", "Lag effects between the banks, model fit and diagnostic tests.",
         f"Avg. correlation {corr:.2f}"),
        ("algo", "Algorithmic Trading", "Trading signals, strategy backtests and performance vs buy-and-hold.",
         f"{len(an.STRATEGY_DEFAULTS)} strategies × {len(BANKS)} banks"),
    ]
    cols = st.columns(3, gap="large")
    for col, (sec, title, desc, stat) in zip(cols, tiles):
        with col:
            with st.container(key=f"tile_{sec}"):
                st.markdown(f'<div class="tile-title">{title}</div><div class="tile-desc">{desc}</div>'
                            f'<span class="tile-stat">{stat}</span>', unsafe_allow_html=True)
                st.button("Explore  →", key=f"home_{sec}", on_click=nav, args=(sec,), width="stretch")

    # ---- Quick links ----
    st.write("")
    st.markdown('<div style="height:14px"></div><div class="sec-title">More</div>', unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4, gap="medium")
    with q4.container(key="quick_research"):
        st.button("Research & alerts  →", key="home_research", on_click=nav, args=("research",), width="stretch")
    with q3.container(key="quick_market"):
        st.button("Market & NIFTY  →", key="home_market", on_click=nav, args=("market",), width="stretch")
    with q1.container(key="quick_data"):
        st.button("Data & EDA  →", key="home_data", on_click=nav, args=("data",), width="stretch")
    with q2.container(key="quick_compare"):
        st.button("1Y vs 5Y comparison  →", key="home_compare", on_click=nav, args=("compare",), width="stretch")


# ===========================================================================
# FOLDER LANDING PAGE
# ===========================================================================
def page_folder(sec: str):
    icon, title, desc = SECTIONS[sec]
    hero(title, desc, crumb=f"Home  ›  {title}")
    items = VIEWS[sec]
    st.markdown(f'<div class="sec-title">Choose what to view <span class="sec-count">{len(items)} views</span></div>',
                unsafe_allow_html=True)
    for row in range(0, len(items), 3):
        cols = st.columns(3, gap="large")
        for j, (col, (k, l, d)) in enumerate(zip(cols, items[row:row + 3])):
            with col:
                with st.container(key=f"sub_{sec}_{k}"):
                    st.markdown(f'<div class="sub-top"><span class="sub-num">{row + j + 1:02d}</span>'
                                f'<span class="sub-tag">{title}</span></div>'
                                f'<div class="sub-title">{l}</div><div class="sub-desc">{d}</div>',
                                unsafe_allow_html=True)
                    st.button("Open  →", key=f"card_{sec}_{k}", on_click=nav, args=(sec, k), width="stretch")
        st.markdown('<div style="height:22px"></div>', unsafe_allow_html=True)


# ===========================================================================
# DATA & EDA
# ===========================================================================
def page_data(v: str):
    stats = c_stats(prices, rf)
    rets = an.daily_returns(prices)

    if v == "prices":
        mode = st.radio("Show as", ["Rebased to 100", "Actual price (₹)"], key="p_price_mode", horizontal=True)
        df = prices / prices.iloc[0] * 100 if mode.startswith("Rebased") else prices
        fig = px.line(df, color_discrete_map=color_map, title=f"Share prices — {period_label}",
                      labels={"value": "Index (start = 100)" if mode.startswith("Rebased") else "₹", "variable": ""})
        if mode.startswith("Rebased") and "NIFTY 50" in BENCH_OPTS:
            if st.toggle("Show NIFTY 50", key="p_show_nifty"):
                n50 = bench["NIFTY 50"].dropna()
                fig.add_trace(go.Scatter(x=n50.index, y=n50 / n50.iloc[0] * 100, name="NIFTY 50",
                                         line=dict(color="#0b1a26", width=3, dash="dash")))
        fig.update_layout(hovermode="x unified")
        chart(fig, 470)
        tr = stats["Total return"].sort_values(ascending=False)
        insight("What the chart says", [
            f"<b>{tr.index[0]}</b> was the best performer over the {win} window (<b>{tr.iloc[0]:+.1%}</b>); "
            f"<b>{tr.index[-1]}</b> was the weakest ({tr.iloc[-1]:+.1%}).",
            f"₹1 lakh split equally across the four banks at the start would be worth about "
            f"<b>{inr(1e5 * (1 + tr.mean()))}</b> now.",
            f"The gap between best and worst is <b>{(tr.iloc[0] - tr.iloc[-1]) * 100:.0f} percentage points</b> — "
            f"even within PSU banks, stock selection matters.",
        ], "The rebased view starts every bank at 100, so you compare growth rather than price levels. "
           "A line at 150 means the stock is up 50% since the start of the window.")

    elif v == "stats":
        st.dataframe(style(stats, pct_cols=["Total return", "CAGR", "Ann. return (mean)", "Ann. volatility", "Max drawdown"],
                           num_cols=["Sharpe ratio", "Skewness", "Excess kurtosis"],
                           money_cols=["Start price (₹)", "End price (₹)"]), width="stretch")
        insight("Key takeaways", [
            f"Best risk-adjusted return: <b>{stats['Sharpe ratio'].idxmax()}</b> (Sharpe {stats['Sharpe ratio'].max():.2f}).",
            f"Most volatile: <b>{stats['Ann. volatility'].idxmax()}</b> ({stats['Ann. volatility'].max():.1%} a year); "
            f"least volatile: <b>{stats['Ann. volatility'].idxmin()}</b> ({stats['Ann. volatility'].min():.1%}).",
            f"Deepest fall from peak: <b>{stats['Max drawdown'].idxmin()}</b> ({stats['Max drawdown'].min():.1%}).",
        ], f"CAGR is the yearly compounded growth. Sharpe = (return − {rf:.1%} risk-free) ÷ volatility; above 1 is good. "
           "Positive excess kurtosis means more extreme days than a normal distribution would predict.")

    elif v == "corr":
        corr = rets.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1,
                        title="Correlation of daily returns", aspect="auto")
        chart(fig, 460)
        pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().dropna()
        avg = pairs.mean()
        insight("What the correlations tell us", [
            f"Average correlation between the banks is <b>{avg:.2f}</b> — "
            + ("high: these PSU banks tend to move together." if avg > 0.6 else
               "moderate: there is some diversification benefit." if avg > 0.3 else "low: good diversification."),
            f"Most similar pair: <b>{pairs.idxmax()[0]} & {pairs.idxmax()[1]}</b> ({pairs.max():.2f}); "
            f"least similar: <b>{pairs.idxmin()[0]} & {pairs.idxmin()[1]}</b> ({pairs.min():.2f}).",
            "PSU banks share common drivers — RBI rate decisions, government recapitalisation and disinvestment news, "
            "and flows into the Nifty PSU Bank index — which keeps correlations high.",
        ], "1 means the two stocks always move together, 0 means unrelated. Lower correlation = more diversification.")

    elif v == "dist":
        fig = px.box(rets.melt(var_name="Bank", value_name="Daily return"), x="Bank", y="Daily return",
                     color="Bank", color_discrete_map=color_map, title="Distribution of daily returns")
        fig.update_layout(showlegend=False, yaxis_tickformat=".1%")
        chart(fig, 460)
        worst_bank = rets.min().idxmin()
        best_bank = rets.max().idxmax()
        insight("What the distribution shows", [
            f"Worst single day: <b>{worst_bank}</b> fell <b>{rets[worst_bank].min():.1%}</b> on "
            f"{rets[worst_bank].idxmin():%d %b %Y}.",
            f"Best single day: <b>{best_bank}</b> rose <b>{rets[best_bank].max():.1%}</b> on "
            f"{rets[best_bank].idxmax():%d %b %Y}.",
            f"Widest spread of daily moves: <b>{rets.std().idxmax()}</b>. "
            f"Excess kurtosis ranges from {stats['Excess kurtosis'].min():.1f} to {stats['Excess kurtosis'].max():.1f} — "
            "fat tails, so big moves happen more often than a bell curve suggests.",
        ], "The box holds the middle 50% of days; the line inside is the median. Dots are unusually big up or down days.")

    elif v == "dd":
        dd = prices.apply(an.drawdown_series)
        fig = px.line(dd, color_discrete_map=color_map, title="Drawdown from previous peak",
                      labels={"value": "Drawdown", "variable": ""})
        fig.update_traces(fill="tozeroy")
        fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 440)
        worst = dd.min().sort_values()
        insight("Biggest falls", [
            f"<b>{worst.index[0]}</b> had the deepest drawdown: <b>{worst.iloc[0]:.1%}</b> (bottom on "
            f"{dd[worst.index[0]].idxmin():%d %b %Y}).",
            "Currently below their peak: " + ", ".join(f"<b>{b}</b> {dd[b].iloc[-1]:.1%}" for b in BANKS) + ".",
        ], "A drawdown of −30% means the stock was 30% below its highest price so far. It shows the pain an investor "
           "would have felt buying at the top.")

    elif v == "download":
        c1, c2 = st.columns(2)
        for col, (k, df) in zip((c1, c2), data_by_period.items()):
            col.download_button(f"⬇️ Download {k} prices (CSV)", df.to_csv().encode(),
                                f"psu_bank_prices_{k.replace(' ', '').lower()}.csv", "text/csv", width="stretch")
        st.dataframe(prices.tail(15).sort_index(ascending=False).style.format("₹{:,.2f}"), width="stretch")
        insight("About the data", [
            f"{len(prices_all)} trading days of adjusted closing prices for {', '.join(BANKS)}.",
            "Source: Yahoo Finance (NSE). The 1-Year window is the last 12 months of the 5-Year data.",
        ])


# ===========================================================================
# PORTFOLIO OPTIMISATION
# ===========================================================================
def page_portfolio(v: str):
    with st.expander("⚙️ Portfolio settings"):
        c1, c2 = st.columns(2)
        c1.slider("Maximum weight per bank", round(1 / len(BANKS), 2), 1.0, step=0.05, key="p_maxw",
                  help="Cap concentration, e.g. 0.40 means no bank above 40%.")
        c2.select_slider("Random portfolios to simulate", [1000, 2500, 5000, 10000], key="p_nsims")
    po = c_portfolio(prices, rf, st.session_state.p_maxw, st.session_state.p_nsims)
    perf, W = po["perf"], po["weights"]
    ms, mv, ew = perf.loc["Max Sharpe"], perf.loc["Min Variance"], perf.loc["Equal Weight"]

    if v == "frontier":
        sims, fr = po["sims"], po["frontier"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sims["Volatility"], y=sims["Return"], mode="markers", name="Random portfolios",
                                 marker=dict(size=4, color=sims["Sharpe"], colorscale="Blues", opacity=0.55,
                                             showscale=True, colorbar=dict(title="Sharpe ratio", thickness=14))))
        if len(fr):
            fig.add_trace(go.Scatter(x=fr["Volatility"], y=fr["Return"], mode="lines", name="Efficient frontier",
                                     line=dict(color="#0f172a", width=3)))
        for name, sym in [("Max Sharpe", "star"), ("Min Variance", "diamond"), ("Equal Weight", "circle")]:
            fig.add_trace(go.Scatter(x=[perf.loc[name, "Volatility"]], y=[perf.loc[name, "Exp. return"]],
                                     mode="markers", name=name, marker=dict(size=18, symbol=sym, color="#ef4444",
                                                                            line=dict(color="white", width=1.5))))
        for b in BANKS:
            fig.add_trace(go.Scatter(x=[np.sqrt(po["cov"].loc[b, b])], y=[po["mu"][b]], mode="markers+text",
                                     text=[b], textposition="top center", showlegend=False,
                                     marker=dict(size=11, color=color_map[b])))
        fig.update_layout(title=f"Efficient frontier — {period_label}", xaxis_title="Annual volatility (risk)",
                          yaxis_title="Expected annual return", xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=-0.18))
        chart(fig, 540)
        single_min_vol = float(np.sqrt(np.diag(po["cov"])).min())
        guide = [
            ("Each dot", f"One possible way to split your money across the four banks. We tried "
                         f"{len(sims):,} random splits."),
            ("Left → right", "Risk (annual volatility): how much the portfolio's value swings in a year. "
                             "Further right = a bumpier ride."),
            ("Bottom → top", "Expected return per year, based on the past."),
            ("Dot colour", "The Sharpe ratio of that split: return earned per unit of risk. Darker blue = a better deal."),
            ("Black curve", "The efficient frontier: the highest return you can get for each level of risk. "
                            "Any portfolio below the curve could earn more without taking extra risk."),
            ("Coloured dots", "Each bank on its own (100% in one bank)."),
        ]
        st.markdown('<div class="guide"><div class="gt">How to read this chart</div>'
                    + "".join(f'<div class="guide-row"><span class="guide-key">{k}</span><span>{t}</span></div>'
                              for k, t in guide)
                    + f'<div class="formula"><b class="f">Sharpe ratio = (Expected return − Risk-free rate) ÷ Volatility</b><br>'
                      f'Example, Max Sharpe: ({ms["Exp. return"]:.1%} − {rf:.1%}) ÷ {ms["Volatility"]:.1%} = '
                      f'<b>{ms["Sharpe"]:.2f}</b>. In words: for every 1% of risk taken, this portfolio earned '
                      f'{ms["Sharpe"]:.2f}% more than a safe government T-bill paying {rf:.1%}.</div></div>',
                    unsafe_allow_html=True)
        beat = (sims["Sharpe"] < ms["Sharpe"]).mean() if len(sims) else np.nan
        mv_note = (f"That is lower than even the calmest single bank ({single_min_vol:.1%}), because the banks don't "
                   "always move together, so some ups and downs cancel out."
                   if mv["Volatility"] <= single_min_vol + 1e-4 else
                   "Spreading money across banks reduces risk because they don't always move together.")
        insight("What the frontier tells us", [
            f"<b>Best balance of risk and reward: Max Sharpe (★).</b> It expects about <b>{ms['Exp. return']:.1%}</b> "
            f"a year with <b>{ms['Volatility']:.1%}</b> volatility. Its Sharpe ratio of <b>{ms['Sharpe']:.2f}</b> is "
            f"higher than {beat:.0%} of the {len(sims):,} random portfolios.",
            f"<b>Lowest risk: Min Variance (◆)</b> at <b>{mv['Volatility']:.1%}</b> volatility, with expected return "
            f"{mv['Exp. return']:.1%}. {mv_note}",
            f"<b>Equal split, 25% each (●)</b>: Sharpe <b>{ew['Sharpe']:.2f}</b> vs {ms['Sharpe']:.2f}. It sits below "
            "the curve, so simply dividing money equally leaves return on the table for the risk taken.",
        ], "Pick the point on the black curve that matches how much risk you can live with. A cautious investor "
           "stays near the ◆; an investor chasing return per unit of risk picks the ★.")

    elif v == "weights":
        fig = make_subplots(rows=1, cols=3, specs=[[{"type": "domain"}] * 3], horizontal_spacing=0.04)
        for i, col in enumerate(W.columns, start=1):
            vals = W[col].clip(lower=0).round(4)
            txt = [f"<b>{b}</b><br>{x:.0%}" if x >= 0.04 else "" for b, x in vals.items()]
            fig.add_trace(go.Pie(labels=W.index, values=vals, hole=0.56, sort=False, direction="clockwise",
                                 marker=dict(colors=[color_map[b] for b in W.index], line=dict(color="#ffffff", width=2)),
                                 text=txt, textinfo="text", textposition="inside", insidetextorientation="horizontal",
                                 textfont=dict(color="#ffffff", size=13, family="Inter, sans-serif"),
                                 hovertemplate="<b>%{label}</b>: %{percent}<extra></extra>", name=col), 1, i)
        fig.update_layout(title="Portfolio weights", showlegend=True,
                          legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.06))
        for tr in fig.data:  # portfolio name in the centre of each donut
            fig.add_annotation(x=sum(tr.domain.x) / 2, y=sum(tr.domain.y) / 2, xref="paper", yref="paper",
                               text=f"<b>{tr.name.replace(' ', '<br>')}</b>", showarrow=False,
                               font=dict(size=15, color="#15354a", family="Poppins, sans-serif"))
        chart(fig, 430)
        st.markdown(
            '<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Bank</th>'
            + "".join(f"<th>{c}</th>" for c in W.columns) + "</tr></thead><tbody>"
            + "".join(f'<tr><th><span class="dot" style="background:{color_map[b]}"></span>{b}</th>'
                      + "".join(f"<td>{W.loc[b, c]:.2%}</td>" for c in W.columns) + "</tr>" for b in W.index)
            + "</tbody></table></div>", unsafe_allow_html=True)

        st.markdown('<div class="sec-title2">Build your own portfolio</div>'
                    '<div class="sec-note">Give each bank a percentage. When the total reaches 100%, '
                    'your portfolio is scored with the same inputs as the optimiser.</div>', unsafe_allow_html=True)
        with st.container(key="custom_w"):
            ccols = st.columns(len(BANKS))
            custom = np.array([c.number_input(f"{b} (%)", 0.0, 100.0, step=1.0, key=f"p_cw_{b}")
                               for c, b in zip(ccols, BANKS)], dtype=float)
        total = float(custom.sum())
        scale = max(total, 100.0)
        segs = "".join(f'<div style="width:{x / scale * 100:.2f}%;background:{color_map[b]}" title="{b} {x:.0f}%"></div>'
                       for b, x in zip(BANKS, custom))
        ok = abs(total - 100.0) < 0.01
        status = ('<span class="alloc-ok">Ready ✓</span>' if ok else
                  f'<span class="alloc-bad">{100 - total:+.0f}% to {"add" if total < 100 else "remove"}</span>')
        st.markdown(f'<div class="alloc"><div class="alloc-bar">{segs}</div><div class="alloc-txt">'
                    f'<span>Total allocated <b>{total:.0f}%</b></span>{status}</div></div>', unsafe_allow_html=True)
        if ok:
            w = custom / 100.0
            mu = po["mu"].reindex(BANKS).to_numpy(dtype=float)
            cov = po["cov"].loc[BANKS, BANKS].to_numpy(dtype=float)
            ret, vol = float(w @ mu), float(np.sqrt(max(0.0, w @ cov @ w)))
            shp = (ret - rf) / vol if vol > 0 else np.nan
            st.markdown('<div class="pf-grid">' + pf_card("Your portfolio", ret, vol, shp, "Your weights")
                        + pf_card("Max Sharpe", ms["Exp. return"], ms["Volatility"], ms["Sharpe"], "Optimiser's best, for comparison")
                        + "<div></div></div>", unsafe_allow_html=True)
        wms = W["Max Sharpe"].sort_values(ascending=False)
        held = [b for b in BANKS if W.loc[b, "Max Sharpe"] >= 0.01]
        zero = [b for b in BANKS if W.loc[b, "Max Sharpe"] < 0.01]
        mvw = W["Min Variance"].sort_values(ascending=False)
        lakh = lambda w_: ", ".join(f"<b>{b}</b> {inr(1e5 * x)}" for b, x in w_.items() if x >= 0.005)
        if len(held) == 1:
            ms_line = (f"<b>Max Sharpe puts all its money in {held[0]}.</b> Over this window {held[0]} gave the best "
                       f"return for the risk it carried, and adding any other bank would have lowered the Sharpe "
                       f"ratio. Real investors rarely hold one stock — set a cap such as 40% under "
                       f"⚙️ Portfolio settings → Maximum weight per bank to force diversification.")
        else:
            ms_line = (f"<b>Max Sharpe</b> spreads ₹1 lakh as: {lakh(wms)}"
                       + (f", and leaves out {', '.join(zero)}." if zero else "."))
        insight("How the money is allocated", [
            ms_line,
            f"<b>Min Variance</b> (the safest mix) would split ₹1 lakh as: {lakh(mvw)}. It leans on "
            f"<b>{mvw.index[0]}</b> because that bank's price swung the least, while small amounts in the others "
            f"smooth out the ups and downs.",
            "<b>Equal Weight</b> is the simple benchmark: ₹25,000 in each bank, no optimisation.",
            "These weights come from past returns, so they change with the time window. Switch between 1 Year and "
            "5 Years in the sidebar to see how stable they are.",
        ], "Each donut shows how every ₹100 is divided between the banks. Weights are never negative because "
           "short selling is not allowed, and they always add up to 100%.")

    elif v == "scorecard":
        st.markdown('<div class="pf-grid">' + "".join(
            pf_card(n, perf.loc[n, "Exp. return"], perf.loc[n, "Volatility"], perf.loc[n, "Sharpe"])
            for n in perf.index) + "</div>", unsafe_allow_html=True)
        long = perf[["Exp. return", "Volatility"]].reset_index().melt(id_vars="Portfolio", var_name="Measure")
        fig = px.bar(long, x="Portfolio", y="value", color="Measure", barmode="group", text_auto=".1%",
                     title="Return vs risk", color_discrete_sequence=["#285780", "#36877f"])
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title="")
        chart(fig, 380)
        insight("Which portfolio wins?", [
            f"Highest Sharpe: <b>{perf['Sharpe'].idxmax()}</b> ({perf['Sharpe'].max():.2f}).",
            f"Going from Min Variance to Max Sharpe adds <b>{(ms['Exp. return'] - mv['Exp. return']) * 100:+.1f} pp</b> "
            f"of return for <b>{(ms['Volatility'] - mv['Volatility']) * 100:+.1f} pp</b> of extra risk.",
        ], "Expected return and volatility are annualised from daily data. The best portfolio depends on the investor: "
           "a cautious investor picks Min Variance, a return-seeker picks Max Sharpe.")

    elif v == "growth":
        g = po["growth"].copy()
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(g.index).ffill()
            g["NIFTY 50"] = n50 / bench["NIFTY 50"].dropna().iloc[0]
        fig = px.line(g, title="Growth of ₹1 (in-sample)", labels={"value": "₹", "variable": ""},
                      color_discrete_sequence=["#285780", "#36877f", "#ad783e", "#0b1a26"])
        fig.update_layout(hovermode="x unified")
        chart(fig, 440)
        fin = g.iloc[-1].sort_values(ascending=False)
        start = prices.index[0]
        insight("How each portfolio grew", [
            f"If you had invested <b>₹1 lakh on {start:%d %b %Y}</b> and kept each portfolio's weights fixed, today "
            "you would have: " + ", ".join(f"<b>{k}</b> {inr(1e5 * v)} ({v:.1f}×, {v - 1:+.0%})" for k, v in fin.items()) + ".",
            f"The best performer here was <b>{fin.index[0]}</b>, and the gap to the weakest is "
            f"<b>{inr(1e5 * (fin.iloc[0] - fin.iloc[-1]))}</b> on the same ₹1 lakh.",
            "<b>Important:</b> the Max Sharpe and Min Variance weights were chosen using this same period, so they had "
            "the benefit of hindsight. The chart shows what <i>would have</i> worked, not what <i>will</i> work. "
            "For a forward-looking view, open <b>Forecast</b>.",
        ], "Every line starts at ₹1. A line at 3.0 means each ₹1 became ₹3. 'Rebalanced daily' means the portfolio is "
           "topped up or trimmed every day so the weights stay at their targets.")

    elif v == "forecast":
        st.markdown('<div class="sec-note">A Monte Carlo simulation: 5,000 possible futures are generated from the '
                    'portfolio\'s own historical daily returns, and the spread of outcomes is shown as a fan.</div>',
                    unsafe_allow_html=True)
        HORIZONS = {"3 months": 63, "6 months": 126, "1 year": 252, "2 years": 504}
        opts = list(W.columns)
        custom_w = np.array([st.session_state[f"p_cw_{b}"] for b in BANKS], dtype=float)
        if abs(custom_w.sum() - 100) < 0.01:
            opts.append("Your portfolio")
        if st.session_state.p_fc_port not in opts:
            st.session_state.p_fc_port = "Max Sharpe"
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Portfolio", opts, key="p_fc_port")
        c2.select_slider("Forecast horizon", list(HORIZONS), key="p_fc_h")
        c3.number_input("Amount invested (₹)", 10_000, 10_000_000, step=10_000, key="p_fc_amt")
        c1, c2 = st.columns(2)
        c1.radio("Simulation method", ["Bootstrap (historical days)", "Normal (GBM)"], key="p_fc_method", horizontal=True,
                 help="Bootstrap re-samples real past days, keeping fat tails. GBM assumes normally distributed returns.")
        c2.radio("Return assumption", ["Historical average", "Conservative (risk-free)"], key="p_fc_drift", horizontal=True,
                 help="Conservative keeps the same risk but assumes only the risk-free return, "
                      "so a strong past run is not projected forward.")

        name = st.session_state.p_fc_port
        wts = custom_w / 100 if name == "Your portfolio" else W[name].reindex(BANKS).to_numpy(dtype=float)
        h = HORIZONS[st.session_state.p_fc_h]
        amt = float(st.session_state.p_fc_amt)
        method = "bootstrap" if st.session_state.p_fc_method.startswith("Bootstrap") else "normal"
        drift = "riskfree" if st.session_state.p_fc_drift.startswith("Conservative") else "historical"
        fc_res = c_forecast(prices, tuple(np.round(wts, 6)), h, method, drift, rf)

        hist = (1 + prices.pct_change().dropna() @ wts).cumprod()
        hist = hist.iloc[-min(len(hist), h):]
        hist = hist / hist.iloc[-1] * amt
        fdates = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=h)
        b = fc_res["bands"] * amt
        x0 = [prices.index[-1]] + list(fdates)
        band = lambda col: [amt] + list(b[col])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Past (rebased to today)",
                                 line=dict(color="#64748b", width=2)))
        fig.add_trace(go.Scatter(x=x0, y=band("p95"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x0, y=band("p5"), fill="tonexty", fillcolor="rgba(40,87,128,0.13)",
                                 line=dict(width=0), name="90% range (5th–95th)"))
        fig.add_trace(go.Scatter(x=x0, y=band("p75"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x0, y=band("p25"), fill="tonexty", fillcolor="rgba(40,87,128,0.28)",
                                 line=dict(width=0), name="50% range (25th–75th)"))
        fig.add_trace(go.Scatter(x=x0, y=band("p50"), name="Median path", line=dict(color="#285780", width=3)))
        fig.add_hline(y=amt, line_dash="dot", line_color="#94a3b8")
        fig.add_vline(x=prices.index[-1], line_dash="dot", line_color="#94a3b8")
        fig.update_layout(title=f"{name}: {inr(amt)} over the next {st.session_state.p_fc_h}",
                          yaxis_title="Portfolio value (₹)", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.15))
        chart(fig, 500)

        med, p5, p95, mean = (fc_res[k] * amt for k in ("median", "p5", "p95", "mean"))
        pl = fc_res["prob_loss"]
        cards = [
            ("Median outcome", inr(med), f"{med / amt - 1:+.1%}", "pos" if med >= amt else "neg", True),
            ("Bad case (5%)", inr(p5), f"{p5 / amt - 1:+.1%} · 1 in 20 chance of worse", "neg" if p5 < amt else "pos", False),
            ("Good case (95%)", inr(p95), f"{p95 / amt - 1:+.1%} · 1 in 20 chance of better", "pos", False),
            ("Chance of a loss", f"{pl:.0%}", f"value below {inr(amt)} at the end", "neg" if pl > 0.5 else "navy", False),
        ]
        st.markdown('<div class="fc-grid">' + "".join(
            f'<div class="fc-card{" hl" if hl else ""}"><div class="fc-lbl">{l}</div>'
            f'<div class="fc-val {cls}">{val}</div><div class="fc-sub">{sub}</div></div>'
            for l, val, sub, cls, hl in cards) + "</div>", unsafe_allow_html=True)

        c1, c2 = st.columns([3, 2])
        with c1:
            hf = go.Figure(go.Histogram(x=fc_res["terminal"] * amt, nbinsx=60, marker_color="#36877f", opacity=0.85,
                                        name="Simulated end values"))
            hf.add_vline(x=p5, line_dash="dash", line_color="#c2413b")
            hf.add_vline(x=amt, line_dash="dot", line_color="#64748b")
            hf.add_vline(x=med, line_dash="solid", line_color="#285780")
            for xv, txt, col, yy, anc in [(p5, f"Bad case (5%)<br>{inr(p5)}", "#c2413b", 0.97, "right"),
                                          (amt, f"Invested<br>{inr(amt)}", "#475569", 0.80, "left"),
                                          (med, f"Median<br>{inr(med)}", "#285780", 0.63, "left")]:
                hf.add_annotation(x=xv, y=yy, yref="paper", text=txt, showarrow=False, xanchor=anc,
                                  xshift=-6 if anc == "right" else 6, align=anc,
                                  font=dict(size=11, color=col), bgcolor="rgba(255,255,255,0.85)")
            hf.update_layout(title="Distribution of ending values", xaxis_title="₹", yaxis_title="Number of paths",
                             showlegend=False)
            chart(hf, 360)
        with c2:
            rows = ""
            for pn in W.columns:
                r_ = c_forecast(prices, tuple(np.round(W[pn].reindex(BANKS).to_numpy(dtype=float), 6)),
                                h, method, drift, rf)
                rows += (f"<tr><th>{pn}</th><td>{inr(r_['median'] * amt)}</td><td>{inr(r_['p5'] * amt)}</td>"
                         f"<td>{r_['prob_loss']:.0%}</td></tr>")
            st.markdown('<div class="input-heading" style="font-size:1.1rem">All portfolios, same settings</div>'
                        '<div class="matrix-wrap"><table class="matrix"><thead><tr><th></th><th>Median</th>'
                        f'<th>Bad case</th><th>P(loss)</th></tr></thead><tbody>{rows}</tbody></table></div>',
                        unsafe_allow_html=True)

        var_amt = amt - p5
        insight("What the forecast says", [
            f"Investing <b>{inr(amt)}</b> in the <b>{name}</b> portfolio, the typical (median) outcome after "
            f"{st.session_state.p_fc_h} is <b>{inr(med)}</b>.",
            f"In a bad year (worst 5% of simulations) it could fall to <b>{inr(p5)}</b> — a 95% Value-at-Risk of "
            f"<b>{inr(max(var_amt, 0))}</b>." if var_amt > 0 else
            f"Even the worst 5% of simulations end above the amount invested ({inr(p5)}).",
            f"There is a <b>{pl:.0%}</b> chance of ending below the amount invested.",
            f"Built on {'re-sampled real trading days' if method == 'bootstrap' else 'a normal (GBM) model'} with "
            + ("the historical average return of " + f"{fc_res['hist_ann_return']:.1%} a year"
               if drift == "historical" else f"a conservative {rf:.1%} risk-free return")
            + f" and volatility of {fc_res['hist_ann_vol']:.1%}.",
        ], "The dark band holds the middle 50% of simulated outcomes, the light band 90%. The past is not a "
           "guarantee: PSU bank stocks react sharply to RBI policy, government decisions and asset-quality news, "
           "so treat this as a range of possibilities, not a prediction. Switch to the Conservative assumption to "
           "avoid projecting a strong past rally forward.")

    elif v == "inputs":
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            st.markdown('<div class="input-heading">Expected annual return <span style="white-space:nowrap">(μ)</span></div>', unsafe_allow_html=True)
            rows = "".join(f'<div class="return-row"><span>{bank}</span><strong>{val:.2%}</strong></div>' for bank, val in po["mu"].items())
            st.markdown(f'<div class="return-panel">{rows}</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="input-heading">Annualised covariance matrix (Σ)</div>', unsafe_allow_html=True)
            cov = po["cov"]
            headers = "".join(f'<th>{bank}</th>' for bank in cov.columns)
            rows = "".join('<tr><th>' + str(bank) + '</th>' + ''.join(
                f'<td class="{"diag" if i == j else ""}">{cov.iloc[i,j]:.4f}</td>' for j in range(len(cov.columns))) + '</tr>'
                for i, bank in enumerate(cov.index))
            st.markdown(f'<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Σ</th>{headers}</tr></thead><tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)
        mu_s = po["mu"].sort_values(ascending=False)
        cov_ = po["cov"]
        vols = np.sqrt(np.diag(cov_))
        b0 = cov_.index[0]
        pair = max(((a, b) for i, a in enumerate(cov_.index) for b in cov_.index[i + 1:]), key=lambda t: cov_.loc[t])
        insight("Where the numbers come from", [
            f"<b>μ (expected annual return)</b> = each bank's average daily return × 252 trading days. "
            f"Example: <b>{mu_s.index[0]}</b> at {mu_s.iloc[0]:.1%} means that, on average over this window, it grew "
            f"about {mu_s.iloc[0]:.0%} a year. Lowest: <b>{mu_s.index[-1]}</b> at {mu_s.iloc[-1]:.1%}.",
            f"<b>Σ (covariance matrix)</b> shows how the banks move together. The shaded diagonal is each bank's own "
            f"variance (volatility squared). Example: {b0}'s {cov_.loc[b0, b0]:.4f} → √{cov_.loc[b0, b0]:.4f} = "
            f"<b>{vols[0]:.1%}</b> volatility a year.",
            f"Off-diagonal numbers are co-movement. Positive means the two banks tend to rise and fall together; "
            f"the strongest pair here is <b>{pair[0]} & {pair[1]}</b>. The smaller these numbers, the more "
            "diversification you get by combining them.",
            f"<b>The optimiser</b> uses only μ and Σ. It tests weight combinations and picks the one with the highest "
            f"(return − {rf:.1%}) ÷ risk for <b>Max Sharpe</b>, or the lowest risk for <b>Min Variance</b>. Rules: "
            "weights add up to 100% and none can be negative (no short selling).",
        ], "Think of μ as 'how fast each bank grew' and Σ as 'how bumpy the ride was and whether the banks bump "
           "together'. Everything else on these pages is calculated from these two tables.")


# ===========================================================================
# ARDL
# ===========================================================================
def page_ardl(v: str):
    with st.expander("⚙️ ARDL settings", expanded=(v == "model")):
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Dependent variable (Y)", BANKS, key="p_ardl_dep")
        others = [b for b in BANKS if b != st.session_state.p_ardl_dep]
        st.session_state.p_ardl_x = [x for x in st.session_state.p_ardl_x if x in others] or others
        c2.multiselect("Explanatory variables (X)", others, key="p_ardl_x")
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
            sm = pd.concat({**{f"{c} – log price": levels[c] for c in levels.columns},
                            **{f"{c} – log return": returns[c] for c in returns.columns}}, axis=1)
            adf = c_adf(sm)
            show = adf.copy()
            show["Conclusion"] = np.where(show["p-value"] < 0.05, "✅ Stationary", "⚠️ Non-stationary")
            st.dataframe(style(show, num_cols=["ADF stat", "p-value", "5% critical"]), width="stretch")
            n_px = int((adf.loc[[i for i in adf.index if "price" in i], "p-value"] >= 0.05).sum())
            n_rt = int((adf.loc[[i for i in adf.index if "return" in i], "p-value"] < 0.05).sum())
            insight("Stationarity check", [
                f"<b>{n_px} of {len(levels.columns)}</b> log-price series are non-stationary (have a unit root, I(1)).",
                f"<b>{n_rt} of {len(returns.columns)}</b> return series are stationary (I(0)).",
                "Since the variables are a mix of I(0) and I(1) and none is I(2), the ARDL approach is valid — "
                "this is its main advantage over Johansen cointegration, which needs everything to be I(1).",
            ], "ADF null hypothesis: the series has a unit root (non-stationary). p-value below 0.05 → reject → stationary.")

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
                sig = coefs[(coefs["p-value"] < 0.05) & (coefs.index != "const")]
                own = [i for i in sig.index if i.startswith(f"{dep}.L")]
                same_day = [i for i in sig.index if i.endswith(".L0")]
                lagged_x = [i for i in sig.index if i not in own and i not in same_day]
                bullets = [f"The {ic.upper()} criterion picked <b>ARDL({order_txt})</b>: {out['order'][0]} lag(s) of "
                           f"{dep} and " + ", ".join(f"{o} of {x}" for x, o in zip(exogs, out["order"][1:])) + "."]
                if same_day and is_ret:
                    i0 = same_day[0]
                    bullets.append(f"Same-day link: a 1% move in <b>{i0.split('.')[0]}</b> goes with a "
                                   f"<b>{sig.loc[i0, 'Coefficient']:.2f}%</b> move in {dep} on the same day.")
                bullets.append(f"Own past returns significant: <b>{', '.join(own) if own else 'none'}</b>. "
                               + ("Past returns help predict today's — a sign of momentum or mean reversion."
                                  if own else "Consistent with weak-form market efficiency."))
                if lagged_x:
                    bullets.append(f"Lagged spill-overs from other banks: <b>{', '.join(lagged_x)}</b>.")
                insight("What the model says", bullets,
                        "Names like IOB.L1 mean 'IOB's value one day earlier'; .L0 means the same day. "
                        "✅ marks terms with p-value below 0.05.")

            elif v == "fit":
                fit = out["fit"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Actual"], name="Actual", line=dict(color="#94a3b8")))
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Fitted"], name="Fitted (ARDL)", line=dict(color="#2563eb")))
                fig.update_layout(title=f"{dep}: actual vs fitted", hovermode="x unified",
                                  yaxis_title="Log return (%)" if is_ret else "Log price")
                chart(fig, 460)
                rmse = float(np.sqrt((fit["Residual"] ** 2).mean()))
                insight("How well does it fit?", [
                    f"The model explains <b>{out['r2']:.0%}</b> of the variation in {dep}"
                    + (" daily returns." if is_ret else " (log price)."),
                    f"Typical error (RMSE): <b>{rmse:.3f}</b>" + (" percentage points per day." if is_ret else "."),
                    "Most of the fit comes from the same-day moves of the other banks — PSU bank stocks react to the "
                    "same news together." if is_ret else
                    "A high R² in levels is expected because prices trend — check the bounds test before trusting it.",
                ], "The closer the blue line hugs the grey one, the better the fit.")

            elif v == "diag":
                d = out["diag"]
                show = d.copy()
                show["Value"] = [f"{int(x):,}" if t == "Observations" else f"{x:,.4f}" for t, x in d["Value"].items()]
                c1, c2 = st.columns([2, 3])
                c1.dataframe(show, width="stretch")
                fig = px.histogram(out["fit"], x="Residual", nbins=50, title="Residual distribution",
                                   color_discrete_sequence=["#2563eb"])
                with c2:
                    chart(fig, 340)
                dw = d.loc["Durbin-Watson", "Value"]
                jb = d.loc["Jarque-Bera p-value", "Value"]
                lb = d.loc["Ljung-Box (10) p-value", "Value"]
                insight("Is the model valid?", [
                    f"Durbin-Watson = <b>{dw:.2f}</b> → " + ("✅ no first-order autocorrelation." if 1.5 < dw < 2.5
                                                            else "⚠️ some autocorrelation left."),
                    f"Ljung-Box p = <b>{lb:.3f}</b> → " + ("✅ no leftover autocorrelation up to 10 lags." if lb > 0.05
                                                           else "⚠️ residuals still autocorrelated — try more lags."),
                    f"Jarque-Bera p = <b>{jb:.3f}</b> → " + ("✅ residuals look normal." if jb > 0.05 else
                                                             "⚠️ residuals are not normal (fat tails) — common for "
                                                             "stock returns; coefficients are still unbiased."),
                ], "Good residuals look like random noise: no pattern over time and roughly bell-shaped.")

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
            verdict = ("✅ F-stat is above the upper bound → there <b>is</b> a long-run (cointegrating) relationship."
                       if p_hi < 0.05 else
                       "❌ F-stat is below the lower bound → <b>no</b> long-run relationship." if p_lo >= 0.05 else
                       "⚠️ F-stat falls between the bounds → <b>inconclusive</b>.")
            insight("Do these banks share a long-run relationship?", [
                f"Tested on <b>log prices</b> with ARDL({', '.join(map(str, out_l['order']))}), Pesaran–Shin–Smith case 3.",
                verdict,
                "If cointegrated, the banks' prices can drift apart in the short run but are pulled back together over time.",
            ], "Bounds test null: no long-run relationship. Below the lower (I(0)) bound → accept the null; above the "
               "upper (I(1)) bound → reject it; in between → inconclusive.")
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
        c3.number_input("Cost per trade (bps)", 0.0, 100.0, step=1.0, key="p_cost",
                        help="≈ brokerage + STT (0.1% on delivery) + exchange & GST charges, per side.")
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
        fig = make_subplots(rows=2 if has_sub else 1, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            row_heights=[0.7, 0.3] if has_sub else [1.0])
        fig.add_trace(go.Scatter(x=price.index, y=price, name=bank, line=dict(color="#334155")), 1, 1)
        if strat in ("SMA Crossover", "Bollinger Bands"):
            for c in ind.columns:
                fig.add_trace(go.Scatter(x=ind.index, y=ind[c], name=c, line=dict(
                    width=1.4, dash="dot" if strat == "Bollinger Bands" and c != "Middle" else None)), 1, 1)
        ch = pos.diff().fillna(pos)
        buys, sells = price[ch > 0], price[ch < 0]
        fig.add_trace(go.Scatter(x=buys.index, y=buys, mode="markers", name="Buy",
                                 marker=dict(symbol="triangle-up", size=13, color="#16a34a")), 1, 1)
        fig.add_trace(go.Scatter(x=sells.index, y=sells, mode="markers", name="Sell",
                                 marker=dict(symbol="triangle-down", size=13, color="#dc2626")), 1, 1)
        if strat == "MACD":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color="#2563eb")), 2, 1)
            fig.add_trace(go.Scatter(x=ind.index, y=ind["Signal"], name="Signal", line=dict(color="#f59e0b")), 2, 1)
        elif strat == "RSI Mean Reversion":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI", line=dict(color="#8b5cf6")), 2, 1)
            fig.add_hline(y=params["lower"], line_dash="dash", line_color="green", row=2, col=1)
            fig.add_hline(y=params["upper"], line_dash="dash", line_color="red", row=2, col=1)
        fig.update_layout(title=f"{bank}: price and {strat} signals", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.12))
        chart(fig, 580 if has_sub else 480)
        insight("What the strategy did", [
            f"<b>Rule:</b> {RULES[strat]}",
            f"{tag} made <b>{len(trades)}</b> trade(s) and was invested "
            f"<b>{mt.loc['Time in market', 'Strategy']:.0%}</b> of the time.",
            f"Result: <b>{s_tr:+.1%}</b> vs buy-and-hold <b>{b_tr:+.1%}</b> → "
            + ("✅ the strategy beat buy-and-hold." if s_tr > b_tr else "❌ buy-and-hold did better."),
        ], "▲ green = buy signal, ▼ red = sell signal. Trades are executed the next day to avoid look-ahead bias.")

    elif v == "equity":
        eq = pd.DataFrame({"Strategy": capital * bt["equity"], "Buy & Hold": capital * bt["bh"]})
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(eq.index).ffill()
            eq["NIFTY 50"] = capital * n50 / n50.dropna().iloc[0]
        fig = px.line(eq, title=f"Growth of {inr(capital)}", labels={"value": "₹", "variable": ""},
                      color_discrete_sequence=["#285780", "#36877f", "#0b1a26"])
        fig.update_layout(hovermode="x unified")
        chart(fig, 460)
        insight("Money made", [
            f"{inr(capital)} with {tag} → <b>{inr(capital * bt['equity'].iloc[-1])}</b> ({s_tr:+.1%}).",
            f"Same money with buy-and-hold → <b>{inr(capital * bt['bh'].iloc[-1])}</b> ({b_tr:+.1%}).",
            f"Difference: <b>{inr(capital * (bt['equity'].iloc[-1] - bt['bh'].iloc[-1]))}</b> after "
            f"{cost:.0f} bps cost on every buy and sell.",
        ], "Flat stretches in the blue line are periods when the strategy was out of the market, holding cash.")

    elif v == "drawdown":
        ddf = pd.DataFrame({"Strategy": an.drawdown_series(bt["equity"]), "Buy & Hold": an.drawdown_series(bt["bh"])})
        fig = px.line(ddf, title="Drawdown", labels={"value": "Drawdown", "variable": ""},
                      color_discrete_sequence=["#285780", "#36877f"])
        fig.update_traces(fill="tozeroy")
        fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 440)
        sd, bd = mt.loc["Max drawdown", "Strategy"], mt.loc["Max drawdown", "Buy & Hold"]
        insight("Downside protection", [
            f"Worst fall — strategy: <b>{sd:.1%}</b>, buy-and-hold: <b>{bd:.1%}</b>.",
            "✅ The strategy cut the worst loss — useful for risk-averse investors even if total return is lower."
            if sd > bd else "❌ The strategy did not reduce the worst loss here.",
        ], "Drawdown is the fall from the highest value reached so far. Smaller (closer to 0) is better.")

    elif v == "metrics":
        disp = mt.copy().astype(object)
        for r in mt.index:
            for c in mt.columns:
                x = mt.loc[r, c]
                disp.loc[r, c] = "–" if pd.isna(x) else f"{x:.2f}" if r == "Sharpe" else \
                    f"{int(x)}" if r == "Trades" else f"{x:.2%}"
        k = st.columns(4)
        k[0].metric("Total return", f"{s_tr:.1%}", f"{(s_tr - b_tr) * 100:+.1f} pp vs B&H")
        k[1].metric("Sharpe", f"{mt.loc['Sharpe', 'Strategy']:.2f}",
                    f"{mt.loc['Sharpe', 'Strategy'] - mt.loc['Sharpe', 'Buy & Hold']:+.2f} vs B&H")
        k[2].metric("Win rate", "–" if pd.isna(mt.loc["Win rate", "Strategy"]) else f"{mt.loc['Win rate', 'Strategy']:.0%}")
        k[3].metric("Trades", int(mt.loc["Trades", "Strategy"]))
        st.dataframe(disp, width="stretch")
        insight("Scorecard", [
            f"Sharpe {mt.loc['Sharpe', 'Strategy']:.2f} vs {mt.loc['Sharpe', 'Buy & Hold']:.2f} for buy-and-hold → "
            + ("better risk-adjusted return." if mt.loc['Sharpe', 'Strategy'] > mt.loc['Sharpe', 'Buy & Hold']
               else "buy-and-hold was better per unit of risk."),
            f"Volatility {mt.loc['Ann. volatility', 'Strategy']:.1%} vs {mt.loc['Ann. volatility', 'Buy & Hold']:.1%} — "
            "lower because the strategy sits in cash part of the time.",
        ], "Win rate = share of trades that made money after costs. Time in market = share of days holding the stock.")

    elif v == "trades":
        if len(trades):
            st.dataframe(style(trades, pct_cols=["Return"], money_cols=["Entry ₹", "Exit ₹"]), width="stretch", height=380)
            st.download_button("⬇️ Download trade log", trades.to_csv(index=False).encode(),
                               f"trades_{bank}_{strat.replace(' ', '_')}.csv", "text/csv")
            insight("Trade summary", [
                f"<b>{len(trades)}</b> trades · average return per trade <b>{trades['Return'].mean():+.2%}</b> · "
                f"average holding <b>{trades['Days held'].mean():.0f} days</b>.",
                f"Best trade: <b>{trades['Return'].max():+.1%}</b> · worst trade: <b>{trades['Return'].min():+.1%}</b>.",
            ], "Each row is one buy followed by one sell. Returns are after costs on both sides.")
        else:
            st.info("No trades were triggered with these settings — try different parameters in Strategy settings.")

    elif v == "scoreboard":
        sb = c_scoreboard(prices, cost, rf)
        metric = st.radio("Compare by", ["Total return", "Sharpe", "Max drawdown", "CAGR"], key="p_sb_metric",
                          horizontal=True)
        piv = sb.pivot(index="Strategy", columns="Bank", values=metric).reindex(["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
        st.dataframe(piv.style.format("{:.2f}" if metric == "Sharpe" else "{:.1%}")
                     .background_gradient(cmap="RdYlGn", axis=None), width="stretch")
        tr = sb.pivot(index="Strategy", columns="Bank", values="Total return")
        best = tr.drop("Buy & Hold").idxmax()
        n_beat = int((tr.drop("Buy & Hold") > tr.loc["Buy & Hold"]).values.sum())
        insight("Which strategy works best?", [
            "Best strategy per bank (total return): " + ", ".join(f"<b>{b}</b> → {best[b]}" for b in BANKS) + ".",
            f"<b>{n_beat} of {len(an.STRATEGY_DEFAULTS) * len(BANKS)}</b> strategy–bank combinations beat buy-and-hold.",
            "In strongly trending markets, buy-and-hold is hard to beat; rules help most in choppy or falling markets.",
        ], "Green = better, red = worse. All strategies use default settings so the comparison is fair.")

    elif v == "heatmap":
        grid = c_grid(price, cost, rf, years)
        fig = px.imshow(grid.astype(float), text_auto=".2f", color_continuous_scale="Blues", aspect="auto",
                        title=f"{bank}: Sharpe ratio for each SMA pair", labels=dict(color="Sharpe"))
        chart(fig, 500)
        stacked = grid.astype(float).stack().dropna()
        bs, bl = stacked.idxmax()
        bh_sh = mt.loc["Sharpe", "Buy & Hold"]
        insight("Parameter sensitivity", [
            f"Best pair: <b>SMA {bs} / {bl}</b> with Sharpe <b>{stacked.max():.2f}</b> "
            f"(buy-and-hold: {bh_sh:.2f}).",
            f"<b>{(stacked > bh_sh).mean():.0%}</b> of the {len(stacked)} combinations beat buy-and-hold's Sharpe.",
            "⚠️ Picking the single best cell is over-fitting — a robust strategy shows a broad green region, "
            "not one isolated bright spot.",
        ], "Rows = short SMA, columns = long SMA. Each cell is a full backtest on the selected bank.")


# ===========================================================================
# 1Y vs 5Y
# ===========================================================================
def page_compare(v: str):
    if v == "risk":
        cols = ["CAGR", "Ann. volatility", "Sharpe ratio", "Max drawdown"]
        comp = pd.concat({k: c_stats(df, rf)[cols] for k, df in data_by_period.items()}, axis=1)
        st.dataframe(style(comp, pct_cols=[c for c in comp.columns if c[1] != "Sharpe ratio"],
                           num_cols=[c for c in comp.columns if c[1] == "Sharpe ratio"]), width="stretch")
        cg = pd.DataFrame({k: c_stats(df, rf)["CAGR"] for k, df in data_by_period.items()})
        fig = px.bar(cg.reset_index(names="Bank").melt(id_vars="Bank", var_name="Window", value_name="CAGR"),
                     x="Bank", y="CAGR", color="Window", barmode="group", text_auto=".0%",
                     title="CAGR: 1 Year vs 5 Years", color_discrete_sequence=["#ad783e", "#285780"])
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        r1, r5 = cg["1 Year"].rank(ascending=False), cg["5 Years"].rank(ascending=False)
        insight("How the picture changes with time", [
            f"Best over 1 Year: <b>{cg['1 Year'].idxmax()}</b> · best over 5 Years: <b>{cg['5 Years'].idxmax()}</b>.",
            "Rank changed for: " + (", ".join(f"<b>{b}</b> (#{int(r5[b])} → #{int(r1[b])})" for b in BANKS if r1[b] != r5[b])
                                    or "none — rankings are stable") + ".",
            "The 5-Year window includes the PSU-bank re-rating after the clean-up of bad loans, so long-run "
            "returns can look very different from the last 12 months.",
        ])

    elif v == "weights":
        pw = {k: c_portfolio(df, rf, 1.0, 1000) for k, df in data_by_period.items()}
        w = pd.concat({k: r["weights"] for k, r in pw.items()}, axis=1)
        st.dataframe(style(w, pct_cols=w.columns), width="stretch")
        ms = pd.DataFrame({k: r["weights"]["Max Sharpe"] for k, r in pw.items()})
        fig = px.bar(ms.reset_index(names="Bank").melt(id_vars="Bank", var_name="Window", value_name="Weight"),
                     x="Bank", y="Weight", color="Window", barmode="group", text_auto=".0%",
                     title="Max-Sharpe weights", color_discrete_sequence=["#ad783e", "#285780"])
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        shift = (ms["1 Year"] - ms["5 Years"]).abs().sum() / 2
        insight("Are the optimal weights stable?", [
            f"Max Sharpe favours <b>{ms['1 Year'].idxmax()}</b> on 1 Year and <b>{ms['5 Years'].idxmax()}</b> on 5 Years.",
            f"<b>{shift:.0%}</b> of the portfolio would have to be reallocated to move from the 5-Year to the "
            "1-Year optimal mix.",
            "Large shifts show how sensitive Markowitz weights are to the estimation window — a known weakness "
            "of mean-variance optimisation.",
        ])

    elif v == "ardl":
        rows = []
        with st.spinner("Fitting ARDL for every bank in both windows…"):
            for dep_b in BANKS:
                ex = tuple(b for b in BANKS if b != dep_b)
                for k, df in data_by_period.items():
                    try:
                        o = c_ardl(an.log_returns(df) * 100, dep_b, ex, 3, 3, "aic")
                        nsig = int(((o["coefs"]["p-value"] < 0.05) & (o["coefs"].index != "const")).sum())
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": str(o["order"]),
                                     "R²": o["r2"], "AIC": o["aic"], "Significant terms": nsig})
                    except Exception as e:
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": f"error: {e}"})
        ac = pd.DataFrame(rows)
        st.dataframe(style(ac.set_index(["Dependent", "Window"]), num_cols=["R²", "AIC"]), width="stretch")
        if "R²" in ac:
            r2 = ac.pivot(index="Dependent", columns="Window", values="R²")
            insight("ARDL across windows", [
                f"Best explained bank (5 Years): <b>{r2['5 Years'].idxmax()}</b> (R² {r2['5 Years'].max():.2f}).",
                "R² comes mostly from same-day co-movement with the other PSU banks; lagged terms add little, "
                "which fits weak-form market efficiency.",
            ], "Model on log returns, lags chosen by AIC (max 3). Open the ARDL folder for full detail on any bank.")

    elif v == "trading":
        tables = {}
        for k, df in data_by_period.items():
            tables[k] = c_scoreboard(df, 15.0, rf).pivot(index="Strategy", columns="Bank", values="Total return") \
                .reindex(["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
        c1, c2 = st.columns(2)
        beats = {}
        for col, (k, t) in zip((c1, c2), tables.items()):
            col.markdown(f"**{k}**")
            col.dataframe(t.style.format("{:.1%}").background_gradient(cmap="RdYlGn", axis=None), width="stretch")
            beats[k] = int((t.drop("Buy & Hold") > t.loc["Buy & Hold"]).values.sum())
        n = len(an.STRATEGY_DEFAULTS) * len(BANKS)
        insight("Does algorithmic trading work in both windows?", [
            f"Strategy–bank pairs beating buy-and-hold: <b>{beats['1 Year']}/{n}</b> on 1 Year, "
            f"<b>{beats['5 Years']}/{n}</b> on 5 Years.",
            "Over long, strongly rising periods buy-and-hold usually wins; rules add value mainly by avoiding big falls.",
        ], "Total return after 15 bps cost per side, default strategy settings.")


# ===========================================================================
# MARKET & NIFTY
# ===========================================================================
def _pct_span(p: float) -> str:
    up = p >= 0
    return f'<span class="{"mk-up" if up else "mk-dn"}">{"▲" if up else "▼"} {abs(p):.2f}%</span>'


@st.fragment(run_every=60)
def ticker_tape():
    syms = {**INDICES, **{b: ticker_of(b) for b in BANKS}}
    q, src = get_quotes(syms)
    is_open, now = market_status()
    status = (f'<div class="mk-status {"open" if is_open else "closed"}"><span class="mk-dot"></span>'
              f'{"Market open" if is_open else "Market closed"} · {now:%d %b, %H:%M} IST'
              f'{"" if src == "live" else " · offline data"}</div>')
    if q.empty:
        st.markdown(status, unsafe_allow_html=True)
        return
    items = "".join(f'<span class="mk-item"><b>{lab}</b>{row["last"]:,.2f} {_pct_span(row["pct"])}</span>'
                    for lab, row in q.iterrows())
    st.markdown(f'<div class="mk-bar">{status}<div class="mk-tape"><div class="mk-track">{items}{items}</div></div></div>',
                unsafe_allow_html=True)


def quote_card(lab: str, name: str, row, spark: pd.Series | None, money: bool = True) -> str:
    up = row["pct"] >= 0
    px_ = f"₹{row['last']:,.2f}" if money else f"{row['last']:,.2f}"
    rng = ""
    if np.isfinite(row.get("high", np.nan)) and np.isfinite(row.get("low", np.nan)) and row["high"] > row["low"]:
        pos = (row["last"] - row["low"]) / (row["high"] - row["low"]) * 100
        rng = (f'<div class="mk-range"><span>{row["low"]:,.1f}</span><div class="mk-rbar"><i style="left:{pos:.0f}%"></i>'
               f'</div><span>{row["high"]:,.1f}</span></div>')
    sp = sparkline(spark.dropna(), up) if spark is not None and spark.dropna().shape[0] > 3 else ""
    return (f'<div class="tick"><div class="tick-top"><div><div class="tick-sym">{lab}</div>'
            f'<div class="tick-name">{name}</div></div>'
            f'<span class="tick-pill {"up" if up else "down"}">{"▲" if up else "▼"} {row["pct"]:+.2%}</span></div>'
            f'<div class="tick-px">{px_}</div><div class="mk-chg {"pos" if up else "neg"}">{row["chg"]:+,.2f} today</div>'
            f'{sp}{rng}</div>')


def page_market(v: str):
    if v == "live":
        is_open, now = market_status()
        st.markdown(f'<div class="sec-note">NSE trading hours are 9:15 am – 3:30 pm IST, Monday to Friday (exchange '
                    f'holidays aside). Prices come from Yahoo Finance, refresh every 60 seconds and may be delayed by up '
                    f'to 15 minutes. Outside market hours the cards show the last closing session.</div>',
                    unsafe_allow_html=True)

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
                st.markdown('<div class="sec-title">Indices</div>', unsafe_allow_html=True)
                cols = st.columns(len(iq), gap="medium")
                for c, (lab, row) in zip(cols, iq.iterrows()):
                    c.markdown(quote_card(lab, "NSE index", row, spark_for(lab), money=False), unsafe_allow_html=True)
            if not bq.empty:
                st.markdown('<div class="sec-title">Your banks today</div>', unsafe_allow_html=True)
                cols = st.columns(len(bq), gap="medium")
                for c, (lab, row) in zip(cols, bq.iterrows()):
                    c.markdown(quote_card(lab, BANK_NAMES.get(lab, ""), row, spark_for(lab)), unsafe_allow_html=True)
            when = "intraday (5-minute)" if intr is not None else "last 60 trading days"
            st.caption(f"Source: {'Yahoo Finance (live)' if src == 'live' else 'last closes in the loaded data (offline)'}"
                       f" · sparklines: {when} · updated {market_status()[1]:%H:%M:%S} IST")
            if not bq.empty:
                n_up = int((bq["pct"] > 0).sum())
                bullets = [f"<b>{n_up} of {len(bq)}</b> of your banks are up "
                           f"{'today' if is_open else 'in the latest session'}; "
                           f"best: <b>{bq['pct'].idxmax()}</b> ({bq['pct'].max():+.2%}), "
                           f"weakest: <b>{bq['pct'].idxmin()}</b> ({bq['pct'].min():+.2%})."]
                if "NIFTY 50" in iq.index:
                    n50 = iq.loc["NIFTY 50", "pct"]
                    beat = [b for b in bq.index if bq.loc[b, "pct"] > n50]
                    bullets.append(f"NIFTY 50 is <b>{n50:+.2%}</b>. Beating the market: "
                                   f"<b>{', '.join(beat) if beat else 'none of your banks'}</b>.")
                if "NIFTY PSU BANK" in iq.index:
                    bullets.append(f"The NIFTY PSU BANK index is <b>{iq.loc['NIFTY PSU BANK', 'pct']:+.2%}</b>, "
                                   "the best quick read on how the whole public-sector banking space is trading.")
                insight("Market pulse", bullets, "Green ▲ means the price is above yesterday's close, red ▼ below. "
                        "The bar under each card shows where today's price sits between the day's low and high.")
        live_board()

        st.markdown('<div class="sec-title" style="margin-top:18px">Bank sector heatmap</div>', unsafe_allow_html=True)

        @st.fragment(run_every=120)
        def heatmap():
            uq, src = get_quotes(BANK_UNIVERSE)
            if src != "live" or len(uq) < 6:
                st.info("The sector heatmap needs live data from Yahoo Finance, which isn't reachable right now.")
                return
            df = uq.reset_index(names="Name")
            df["Bank"] = df["Name"].map(lambda n: BANK_UNIVERSE[n].replace(".NS", ""))
            df["Group"] = np.where(df["Bank"].isin(PSU_BANKS), "Public sector banks", "Private banks")
            df["pct100"] = df["pct"] * 100
            df["size"] = 1
            fig = px.treemap(df, path=[px.Constant("Indian banks"), "Group", "Bank"], values="size", color="pct100",
                             color_continuous_scale=["#b91c1c", "#fca5a5", "#f1f5f9", "#86efac", "#15803d"],
                             color_continuous_midpoint=0, custom_data=["pct100", "Name"],
                             title="Today's % change across Indian banks")
            fig.update_traces(texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%", textfont_size=14,
                              hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[0]:+.2f}%<extra></extra>")
            fig.update_layout(coloraxis_colorbar=dict(title="% chg"))
            chart(fig, 520)
            g = df.groupby("Group")["pct"].mean()
            mine = [SYM_TO_NAME.get(b) for b in BANKS]
            rank = df.sort_values("pct", ascending=False).reset_index(drop=True)
            ranks = [f"<b>{r.Bank}</b> #{i + 1}" for i, r in rank.iterrows() if r.Name in mine]
            insight("Across the banking sector", [
                "Average move today: " + ", ".join(f"<b>{k}</b> {v_:+.2%}" for k, v_ in g.items()) + ".",
                f"Top gainer: <b>{rank.iloc[0].Bank}</b> ({rank.iloc[0].pct:+.2%}); top loser: "
                f"<b>{rank.iloc[-1].Bank}</b> ({rank.iloc[-1].pct:+.2%}).",
                f"Your banks rank (out of {len(rank)}): " + ", ".join(ranks) + "." if ranks else
                "None of your banks are in this list.",
            ], "Every box is one bank, all the same size. Green = up today, red = down; the stronger the colour, "
               "the bigger the move.")
        heatmap()

    elif v in ("vs_nifty", "beta"):
        if not BENCH_OPTS:
            st.warning("NIFTY data isn't available: Yahoo Finance is unreachable and data/benchmarks_5y.csv "
                       "isn't in the repo. Add that file to use this page.")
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
            fig.add_trace(go.Scatter(x=bb.index, y=bb, name=bname, line=dict(color="#0b1a26", width=3.5, dash="dash")))
            fig.update_layout(title=f"Your banks vs {bname} — {period_label} (start = 100)", hovermode="x unified",
                              yaxis_title="Value of 100 invested")
            chart(fig, 460)
            rel = rb.div(bb, axis=0) * 100
            fig = px.line(rel, color_discrete_map=color_map, title=f"Relative strength vs {bname}",
                          labels={"value": "Bank ÷ index (start = 100)", "variable": ""})
            fig.add_hline(y=100, line_dash="dot", line_color="#0b1a26")
            fig.update_layout(hovermode="x unified")
            chart(fig, 380)
            br = B.iloc[-1] / B.iloc[0] - 1
            R = P.pct_change().dropna()
            Rb = B.pct_change().dropna()
            tbl = pd.DataFrame({"Bank return": P.iloc[-1] / P.iloc[0] - 1, f"{bname} return": br,
                                "Out/under-performance": P.iloc[-1] / P.iloc[0] - 1 - br,
                                "Days beating index": (R.gt(Rb, axis=0)).mean(),
                                "Correlation": R.corrwith(Rb)})
            st.dataframe(tbl.style.format({c: "{:.1%}" for c in tbl.columns if c != "Correlation"} | {"Correlation": "{:.2f}"})
                         .map(lambda x: "color:#15803d;font-weight:600" if x > 0 else "color:#b91c1c;font-weight:600",
                              subset=["Out/under-performance"]), width="stretch")
            winners = tbl.index[tbl["Out/under-performance"] > 0].tolist()
            insight(f"Did your banks beat the {bname}?", [
                f"Over the {win} window the <b>{bname}</b> returned <b>{br:+.1%}</b>.",
                (f"Beat the index: <b>{', '.join(winners)}</b>. " if winners else "<b>None</b> of your banks beat the index. ")
                + f"Best relative performer: <b>{tbl['Out/under-performance'].idxmax()}</b> "
                  f"({tbl['Out/under-performance'].max():+.1%} vs the index).",
                f"Most closely tied to the index: <b>{tbl['Correlation'].idxmax()}</b> "
                f"(correlation {tbl['Correlation'].max():.2f}).",
            ], "In the relative-strength chart a rising line means the bank is outperforming the index; above 100 means "
               "it has done better than the index since the start of the window.")

        else:
            bt = an.beta_table(P.pct_change().dropna(), B.pct_change().dropna(), rf)
            st.dataframe(bt.style.format({"Beta": "{:.2f}", "Alpha (ann.)": "{:+.1%}", "Correlation": "{:.2f}",
                                          "R²": "{:.2f}", "Tracking error": "{:.1%}", "Information ratio": "{:.2f}",
                                          "Upside capture": "{:.0%}", "Downside capture": "{:.0%}"}), width="stretch")
            c1, c2 = st.columns([1, 3])
            c1.selectbox("Bank for scatter plot", BANKS, key="p_beta_bank")
            bk = st.session_state.p_beta_bank
            d = pd.concat([P[bk].pct_change(), B.pct_change()], axis=1, keys=["r", "m"]).dropna() * 100
            slope, icpt = np.polyfit(d["m"], d["r"], 1)
            xs = np.linspace(d["m"].min(), d["m"].max(), 50)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d["m"], y=d["r"], mode="markers", name="Daily returns",
                                     marker=dict(size=6, color=color_map[bk], opacity=0.45)))
            fig.add_trace(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", name=f"Beta = {slope:.2f}",
                                     line=dict(color="#0b1a26", width=3)))
            fig.update_layout(title=f"{bk} vs {bname}: daily returns", xaxis_title=f"{bname} daily return (%)",
                              yaxis_title=f"{bk} daily return (%)")
            with c2:
                chart(fig, 440)
            hi, lo = bt["Beta"].idxmax(), bt["Beta"].idxmin()
            bb_ = bt.loc[bk]
            insight("What beta and alpha mean here", [
                f"<b>{bk}</b> has a beta of <b>{bb_['Beta']:.2f}</b>: when the {bname} moves 1%, {bk} typically moves "
                f"<b>{bb_['Beta']:.2f}%</b> in the same direction. "
                + ("That is more than the market — an aggressive stock." if bb_["Beta"] > 1.05 else
                   "That is less than the market — a defensive stock." if bb_["Beta"] < 0.95 else
                   "That is roughly in line with the market."),
                f"Highest beta: <b>{hi}</b> ({bt.loc[hi, 'Beta']:.2f}); lowest: <b>{lo}</b> ({bt.loc[lo, 'Beta']:.2f}). "
                "PSU bank stocks usually carry high betas because they react strongly to RBI policy, government "
                "announcements and bad-loan news.",
                f"Alpha of <b>{bb_['Alpha (ann.)']:+.1%}</b> a year is the return {bk} earned beyond what its beta "
                f"alone explains (after the {rf:.1%} risk-free rate). Positive alpha = outperformance.",
                f"R² of <b>{bb_['R²']:.2f}</b> means {bb_['R²']:.0%} of {bk}'s daily moves are explained by the index; "
                "the rest is bank-specific.",
            ], "Upside capture of 120% means the stock rose 1.2× as much as the index on up days; downside capture of "
               "80% means it fell only 0.8× as much on down days. Ideal: high upside, low downside.")

    elif v == "returns":
        data = prices_all.copy()
        if "NIFTY 50" in BENCH_OPTS:
            data["NIFTY 50"] = bench_all["NIFTY 50"]
        cal = an.calendar_returns(data)
        yr_num = [int(str(i).rstrip("*")) for i in cal.index]
        st.select_slider("Years to show", options=_years, key="p_years")
        y0, y1 = st.session_state.p_years
        sel = cal[[y0 <= y <= y1 for y in yr_num]]
        fig = px.imshow(sel.T * 100, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0, title="Calendar-year returns (%)",
                        labels=dict(x="Year", y="", color="Return %"))
        chart(fig, 360)
        bullets = []
        if "NIFTY 50" in sel.columns:
            beats = {b: int((sel[b] > sel["NIFTY 50"]).sum()) for b in BANKS}
            bullets.append("Years beating NIFTY 50: " + ", ".join(f"<b>{b}</b> {n}/{len(sel)}" for b, n in beats.items()) + ".")
        best = sel[BANKS].stack()
        if len(best):
            bullets.append(f"Best single year: <b>{best.idxmax()[1]}</b> in {best.idxmax()[0]} "
                           f"(<b>{best.max():+.0%}</b>); worst: <b>{best.idxmin()[1]}</b> in {best.idxmin()[0]} "
                           f"({best.min():+.0%}).")

        st.markdown('<div class="sec-title2">Custom period</div><div class="sec-note">Pick any start and end date '
                    'to see the point-to-point return and annualised growth (CAGR).</div>', unsafe_allow_html=True)
        dr = st.date_input("Start and end date", key="p_dates", min_value=prices_all.index[0].date(),
                           max_value=prices_all.index[-1].date())
        if isinstance(dr, (list, tuple)) and len(dr) == 2 and dr[0] < dr[1]:
            ps = an.period_stats(data, dr[0], dr[1], rf)
            st.dataframe(ps.style.format({"Start": "{:,.2f}", "End": "{:,.2f}", "Total return": "{:+.1%}",
                                          "CAGR": "{:+.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                          "Max drawdown": "{:.1%}"}), width="stretch")
            fig = px.bar(ps.reset_index(names="Name"), x="Name", y="CAGR", text_auto="+.1%", color="Name",
                         color_discrete_map={**color_map, "NIFTY 50": "#0b1a26"},
                         title=f"CAGR from {dr[0]:%d %b %Y} to {dr[1]:%d %b %Y}")
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%", xaxis_title="")
            chart(fig, 360)
            bullets.append(f"From {dr[0]:%d %b %Y} to {dr[1]:%d %b %Y} the best CAGR was <b>{ps['CAGR'].idxmax()}</b> "
                           f"({ps['CAGR'].max():+.1%} a year).")
        else:
            st.info("Pick both a start and an end date.")

        st.markdown('<div class="sec-title2">Rolling returns</div>', unsafe_allow_html=True)
        ROLL = {"3 months": 63, "6 months": 126, "1 year": 252}
        st.radio("Holding period", list(ROLL), key="p_roll", horizontal=True)
        w = ROLL[st.session_state.p_roll]
        roll = data.pct_change(w, fill_method=None).dropna(how="all")
        fig = go.Figure()
        for c in roll.columns:
            is_n = c == "NIFTY 50"
            fig.add_trace(go.Scatter(x=roll.index, y=roll[c], name=c, line=dict(
                color="#0b1a26" if is_n else color_map.get(c), width=3 if is_n else 1.8, dash="dash" if is_n else None)))
        fig.add_hline(y=0, line_color="#94a3b8")
        fig.update_layout(title=f"Rolling {st.session_state.p_roll} return", yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, 400)
        pos = (roll[BANKS] > 0).mean()
        bullets.append(f"Buying on a random day and holding for {st.session_state.p_roll} made money "
                       + ", ".join(f"<b>{b}</b> {pos[b]:.0%}" for b in BANKS) + " of the time.")
        insight("What the returns say", bullets,
                "Years marked * are partial (the data doesn't cover the full calendar year). CAGR is the steady yearly "
                "growth rate that would turn the start value into the end value.")

    elif v == "explorer":
        PER = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}
        c1, c2, c3 = st.columns([3, 1, 1])
        c1.multiselect("Banks to compare", list(BANK_UNIVERSE), key="p_exp_banks",
                       help="23 NSE-listed banks. Pick any combination.")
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
            cl = pd.DataFrame({n.replace(".NS", ""): prices_all[n.replace(".NS", "")] for n in syms
                               if n.replace(".NS", "") in prices_all.columns})
            if bench_all is not None and st.session_state.p_exp_bench in bench_all.columns:
                cl[bsym] = bench_all[st.session_state.p_exp_bench]
            src = "offline"
            st.warning("Yahoo Finance isn't reachable, so only banks already in the loaded data are shown.")
        cl = cl.rename(columns=lambda c: c.replace(".NS", "") if c != bsym else st.session_state.p_exp_bench)
        bn = st.session_state.p_exp_bench
        bser = cl[bn] if bn in cl.columns else None
        banks_ = [c for c in cl.columns if c != bn]
        if not banks_:
            st.info("No data for the selected banks.")
            return
        reb = cl.apply(lambda s: s / s.dropna().iloc[0] * 100)
        fig = go.Figure()
        pal = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9", "#d946ef", "#84cc16", "#f97316", "#14b8a6", "#6366f1", "#e11d48"]
        for i, c in enumerate(banks_):
            fig.add_trace(go.Scatter(x=reb.index, y=reb[c], name=c, line=dict(width=2, color=pal[i % len(pal)])))
        if bser is not None:
            fig.add_trace(go.Scatter(x=reb.index, y=reb[bn], name=bn, line=dict(color="#0b1a26", width=3.5, dash="dash")))
        fig.update_layout(title=f"Growth of 100 — last {st.session_state.p_exp_per}", hovermode="x unified")
        chart(fig, 470)
        m = an.explorer_metrics(cl[banks_], bser, rf)
        if bser is not None:
            bm = an.explorer_metrics(cl[[bn]], None, rf)
            m = pd.concat([m, bm])
        m.insert(0, "Sector", ["PSU" if i in PSU_BANKS else ("Index" if i == bn else "Private") for i in m.index])
        st.dataframe(m.style.format({"Last price": "{:,.2f}", "Return": "{:+.1%}", "CAGR": "{:+.1%}",
                                     "Volatility": "{:.1%}", "Sharpe": "{:.2f}", "Beta": "{:.2f}",
                                     "Max drawdown": "{:.1%}", "52W high": "{:,.2f}", "52W low": "{:,.2f}",
                                     "From 52W high": "{:+.1%}"}, na_rep="–"), width="stretch")
        mb = m.drop(index=bn, errors="ignore")
        bullets = [f"Best return: <b>{mb['Return'].idxmax()}</b> ({mb['Return'].max():+.0%}); weakest: "
                   f"<b>{mb['Return'].idxmin()}</b> ({mb['Return'].min():+.0%}) over {st.session_state.p_exp_per}."]
        if bn in m.index:
            beat = mb.index[mb["Return"] > m.loc[bn, "Return"]].tolist()
            bullets.append(f"{len(beat)} of {len(mb)} beat the <b>{bn}</b> ({m.loc[bn, 'Return']:+.0%}).")
        grp = mb.groupby("Sector")["Return"].mean()
        if len(grp) > 1:
            bullets.append("Average return by sector: " + ", ".join(f"<b>{k}</b> {v_:+.0%}" for k, v_ in grp.items()) + ".")
        near = mb["From 52W high"].idxmax()
        bullets.append(f"Closest to its 52-week high: <b>{near}</b> ({mb.loc[near, 'From 52W high']:+.1%}).")
        insight("Explorer summary", bullets, "Beta is measured against the chosen benchmark. 'From 52W high' shows how "
                "far the price is below its highest level in the past year.")

        if 2 <= len(names) <= 6 and src == "live":
            def use_banks(n_):
                st.session_state.p_tickers = ", ".join(BANK_UNIVERSE[x] for x in n_)
                st.session_state.p_source = "Live – Yahoo Finance"
                nav("home")
            st.button(f"Use these {len(names)} banks in every folder  →", key="use_exp", type="primary",
                      on_click=use_banks, args=(list(names),))
            st.caption("Reloads Portfolio, ARDL, Algo trading and all other pages with these banks. "
                       "Change back any time under Settings → Data & assumptions.")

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
        short = name if name in INDICES else sym.replace(".NS", "")
        if df is None or len(df) < 5:
            s = prices_all.get(short) if short in prices_all.columns else (
                bench_all[short] if bench_all is not None and short in bench_all.columns else None)
            if s is None:
                st.warning("Live candlestick data isn't available right now, and this stock isn't in the loaded data.")
                return
            st.info("Live OHLC data isn't reachable, so a closing-price line is shown instead of candles.")
            fig = px.line(s, title=f"{name}: closing price")
            chart(fig, 460)
            return
        n_s, n_l = (10, 40) if weekly else (50, 200)
        ma_s, ma_l = df["Close"].rolling(n_s).mean(), df["Close"].rolling(n_l).mean()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                                     name=short, increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
                                     increasing_fillcolor="#16a34a", decreasing_fillcolor="#dc2626"), 1, 1)
        fig.add_trace(go.Scatter(x=df.index, y=ma_s, name=f"{n_s}-{'week' if weekly else 'day'} MA",
                                 line=dict(color="#2563eb", width=1.6)), 1, 1)
        fig.add_trace(go.Scatter(x=df.index, y=ma_l, name=f"{n_l}-{'week' if weekly else 'day'} MA",
                                 line=dict(color="#f59e0b", width=1.6)), 1, 1)
        vol_col = np.where(df["Close"] >= df["Open"], "rgba(22,163,74,0.55)", "rgba(220,38,38,0.55)")
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_col, showlegend=False), 2, 1)
        yr = df[df.index > df.index[-1] - pd.DateOffset(years=1)]
        hi52, lo52 = yr["High"].max(), yr["Low"].min()
        fig.add_hline(y=hi52, line_dash="dot", line_color="#15803d", row=1, col=1,
                      annotation_text=f"52W high {hi52:,.1f}", annotation_position="top left")
        fig.add_hline(y=lo52, line_dash="dot", line_color="#b91c1c", row=1, col=1,
                      annotation_text=f"52W low {lo52:,.1f}", annotation_position="bottom left")
        fig.update_layout(title=f"{name} — {st.session_state.p_cs_int.lower()} candles", xaxis_rangeslider_visible=False,
                          hovermode="x unified", legend=dict(orientation="h", y=-0.12))
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        chart(fig, 620)
        last, prev = df["Close"].iloc[-1], df["Close"].iloc[-2]
        money = "" if name in INDICES else "₹"
        cards = [("Last", f"{money}{last:,.2f}", f"{last / prev - 1:+.2%} vs previous candle", "pos" if last >= prev else "neg"),
                 ("52-week high", f"{money}{hi52:,.2f}", f"{last / hi52 - 1:+.1%} from high", "navy"),
                 ("52-week low", f"{money}{lo52:,.2f}", f"{last / lo52 - 1:+.1%} above low", "navy"),
                 ("Avg. volume", f"{df['Volume'].tail(20).mean():,.0f}", f"last 20 {'weeks' if weekly else 'days'}", "navy")]
        st.markdown('<div class="fc-grid">' + "".join(
            f'<div class="fc-card"><div class="fc-lbl">{l}</div><div class="fc-val {c}">{v_}</div>'
            f'<div class="fc-sub">{s_}</div></div>' for l, v_, s_, c in cards) + "</div>", unsafe_allow_html=True)
        bullets = []
        if ma_l.notna().any():
            above = last > ma_l.iloc[-1]
            bullets.append(f"Price is <b>{'above' if above else 'below'}</b> its {n_l}-{'week' if weekly else 'day'} "
                           f"moving average ({ma_l.iloc[-1]:,.1f}) → long-term trend looks "
                           f"<b>{'up' if above else 'down'}</b>.")
            cross = (ma_s > ma_l).astype(int).diff()
            lastx = cross[cross != 0].dropna()
            if len(lastx) and lastx.index[-1] != cross.index[0]:
                kind = "golden cross (bullish)" if lastx.iloc[-1] > 0 else "death cross (bearish)"
                bullets.append(f"Most recent moving-average crossover: a <b>{kind}</b> on {lastx.index[-1]:%d %b %Y}.")
        else:
            bullets.append(f"Not enough history for the {n_l}-period average — choose a longer period.")
        bullets.append(f"The price is <b>{last / hi52 - 1:+.1%}</b> from its 52-week high and "
                       f"<b>{last / lo52 - 1:+.1%}</b> above its 52-week low.")
        insight("Reading the chart", bullets,
                "Each candle shows one day (or week): the body runs from open to close, green if it closed higher, red "
                "if lower; the thin wicks mark the high and low. A golden cross is when the short average climbs above "
                "the long one; a death cross is the opposite.")


# ===========================================================================
# RESEARCH & ALERTS — movers, screener, fundamentals, news, alerts
# ===========================================================================
import re as _re
from datetime import datetime as _dt, timezone as _tz

POS_WORDS = {"surge", "surges", "jump", "jumps", "rise", "rises", "rising", "gain", "gains", "rally", "rallies",
             "beat", "beats", "upgrade", "upgrades", "upgraded", "record", "strong", "stronger", "growth", "grows",
             "higher", "outperform", "outperforms", "bullish", "soar", "soars", "climb", "climbs", "boost", "boosts",
             "approval", "approves", "robust", "improve", "improves", "improved", "recovery", "recovers", "profit",
             "profits", "buy", "dividend", "expands", "expansion", "upside", "positive", "top", "best", "high"}
NEG_WORDS = {"fall", "falls", "falling", "drop", "drops", "slump", "slumps", "decline", "declines", "loss",
             "losses", "plunge", "plunges", "downgrade", "downgrades", "downgraded", "weak", "weaker", "miss",
             "misses", "fraud", "penalty", "penalised", "penalized", "fine", "fined", "slip", "slips", "tumble",
             "tumbles", "bearish", "sell", "lower", "concern", "concerns", "probe", "cut", "cuts", "crash", "slide",
             "slides", "warning", "default", "defaults", "npa", "npas", "stress", "risk", "risks", "worst", "low",
             "pressure", "lawsuit", "scam", "negative", "downside"}


def sentiment(text: str):
    words = _re.findall(r"[a-z]+", (text or "").lower())
    score = sum(w in POS_WORDS for w in words) - sum(w in NEG_WORDS for w in words)
    return ("Positive" if score > 0 else "Negative" if score < 0 else "Neutral"), score


def _info_raw(sym: str) -> dict:
    import yfinance as yf
    return dict(yf.Ticker(sym).info or {})


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching fundamentals from Yahoo Finance…")
def fetch_info_many(syms: tuple) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    def one(s):
        try:
            return s, _info_raw(s)
        except Exception:
            return s, {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(ex.map(one, syms))


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching company data…")
def fetch_company(sym: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(sym)
    out = {"info": {}, "divs": None, "income": None, "balance": None, "calendar": {}}
    for k, fn in [("info", lambda: dict(t.info or {})), ("divs", lambda: t.dividends),
                  ("income", lambda: t.income_stmt), ("balance", lambda: t.balance_sheet),
                  ("calendar", lambda: t.calendar)]:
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
        link = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
                or it.get("link") or "")
        src = (c.get("provider") or {}).get("displayName") or it.get("publisher") or "Yahoo Finance"
        when = None
        raw_t = c.get("pubDate") or c.get("displayTime")
        if raw_t:
            try:
                when = pd.Timestamp(raw_t).tz_convert("UTC") if pd.Timestamp(raw_t).tzinfo else \
                    pd.Timestamp(raw_t).tz_localize("UTC")
            except Exception:
                when = None
        elif it.get("providerPublishTime"):
            when = pd.Timestamp(int(it["providerPublishTime"]), unit="s", tz="UTC")
        out.append({"title": title, "link": link, "source": src, "time": when,
                    "summary": c.get("summary") or c.get("description") or ""})
    return out


def ratios(info: dict) -> dict:
    g = lambda *ks: next((info[k] for k in ks if info.get(k) not in (None, "", "Infinity")), np.nan)
    dy = info.get("trailingAnnualDividendYield")
    if dy in (None, 0) and info.get("dividendYield") not in (None, ""):
        dy = float(info["dividendYield"]) / 100
    to_f = lambda x: float(x) if isinstance(x, (int, float, np.floating)) else np.nan
    return {"Name": info.get("longName") or info.get("shortName") or "", "Price": to_f(g("currentPrice", "regularMarketPrice")),
            "Mkt cap (₹ cr)": to_f(g("marketCap")) / 1e7, "P/E": to_f(g("trailingPE")), "Fwd P/E": to_f(g("forwardPE")),
            "P/B": to_f(g("priceToBook")), "EPS": to_f(g("trailingEps")), "Book value": to_f(g("bookValue")),
            "Div. yield": to_f(dy if dy is not None else np.nan), "ROE": to_f(g("returnOnEquity")),
            "ROA": to_f(g("returnOnAssets")), "Beta": to_f(g("beta")), "52W high": to_f(g("fiftyTwoWeekHigh")),
            "52W low": to_f(g("fiftyTwoWeekLow")), "Avg volume": to_f(g("averageVolume"))}


def ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = (pd.Timestamp(_dt.now(_tz.utc)) - ts).total_seconds() / 60
    if mins < 60:
        return f"{max(int(mins), 1)} min ago"
    if mins < 60 * 24:
        return f"{int(mins // 60)} h ago"
    return f"{int(mins // 1440)} d ago"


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
        right = (f'<span class="{"mk-up" if up else "mk-dn"}">{"▲" if up else "▼"} {abs(r["pct"]):.2%}</span>'
                 if kind != "active" else f'<b>₹{r["Value (₹ cr)"]:,.0f} cr</b>')
        html += (f'<div class="mv-row"><span class="mv-rank">{i}</span><div class="mv-name"><b>{r["Bank"]}</b>'
                 f'<span>₹{r["last"]:,.2f} · {r["Sector"]}</span></div>{right}</div>')
    return html


def page_research(v: str):
    if v == "movers":
        @st.fragment(run_every=60)
        def movers():
            uq, src = _universe_quotes()
            if uq.empty:
                st.warning("Market movers need live data from Yahoo Finance, which isn't reachable right now.")
                return
            if src != "live":
                st.info("Yahoo Finance isn't reachable — showing only the banks in the loaded data, using their last closes.")
            g = uq.sort_values("pct", ascending=False)
            act = uq.dropna(subset=["Value (₹ cr)"]).sort_values("Value (₹ cr)", ascending=False)
            c1, c2, c3 = st.columns(3, gap="large")
            c1.markdown(f'<div class="mv-card"><div class="mv-h up">Top gainers</div>{_mv_rows(g.head(5), "g")}</div>',
                        unsafe_allow_html=True)
            c2.markdown(f'<div class="mv-card"><div class="mv-h dn">Top losers</div>'
                        f'{_mv_rows(g.tail(5).iloc[::-1], "l")}</div>', unsafe_allow_html=True)
            if len(act):
                c3.markdown(f'<div class="mv-card"><div class="mv-h">Most active (value traded)</div>'
                            f'{_mv_rows(act.head(5), "active")}</div>', unsafe_allow_html=True)
            else:
                c3.info("Trading volume isn't available offline.")
            gs = g.iloc[::-1]
            fig = go.Figure(go.Bar(x=gs["pct"] * 100, y=gs["Bank"], orientation="h",
                                   marker_color=np.where(gs["pct"] >= 0, "#16a34a", "#dc2626"),
                                   text=[f"{x:+.2f}%" for x in gs["pct"] * 100], textposition="outside",
                                   customdata=gs.index, hovertemplate="%{customdata}: %{x:+.2f}%<extra></extra>"))
            fig.update_layout(title="Today's % change — all banks", xaxis_title="% change", showlegend=False)
            chart(fig, max(380, 26 * len(gs) + 120))
            adv, dec = int((uq["pct"] > 0).sum()), int((uq["pct"] < 0).sum())
            sec = uq.groupby("Sector")["pct"].mean()
            mine = [b for b in BANKS if b in set(uq["Bank"])]
            insight("Market breadth", [
                f"<b>{adv} advancing</b> vs <b>{dec} declining</b> banks (advance–decline ratio "
                f"{adv / max(dec, 1):.2f}) → " + ("buyers in control." if adv > dec else
                                                  "sellers in control." if dec > adv else "a balanced day."),
                "Average move: " + ", ".join(f"<b>{k}</b> {v_:+.2%}" for k, v_ in sec.items()) + ".",
                (f"Your banks today: " + ", ".join(f"<b>{b}</b> {uq.set_index('Bank').loc[b, 'pct']:+.2%}" for b in mine) + ".")
                if mine else "None of your banks are in this list.",
            ], "Most active ranks by value traded (shares traded × price), which shows where the money is flowing. "
               "Refreshes every 60 seconds.")
        movers()

    elif v == "screener":
        try:
            info = fetch_info_many(tuple(BANK_UNIVERSE.values()))
        except Exception:
            info = {}
        rows = {BANK_UNIVERSE_SYM[s]: ratios(i) for s, i in info.items() if i}
        if not rows:
            st.warning("The screener needs fundamentals from Yahoo Finance, which aren't reachable right now.")
            return
        df = pd.DataFrame(rows).T
        df.insert(0, "Sector", ["PSU" if b in PSU_BANKS else "Private" for b in df.index])
        uq, _ = _universe_quotes()
        if not uq.empty:
            df["Day %"] = uq.set_index("Bank")["pct"].reindex(df.index)
            df["Price"] = df["Price"].fillna(uq.set_index("Bank")["last"].reindex(df.index))
        df["From 52W high"] = df["Price"] / df["52W high"] - 1
        num = ["Price", "Mkt cap (₹ cr)", "P/E", "P/B", "Div. yield", "ROE", "From 52W high"]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        pe_max = float(np.ceil(np.nanmax([df["P/E"].max(), 10]) / 5) * 5)
        for k, v_ in {"p_scr_sector": ["PSU", "Private"], "p_scr_pe": pe_max, "p_scr_mcap": 0, "p_scr_dy": 0.0,
                      "p_scr_roe": -10.0, "p_scr_near": False, "p_scr_sort": "Mkt cap (₹ cr)"}.items():
            init(k, v_)
        st.session_state.p_scr_pe = min(st.session_state.p_scr_pe, pe_max)
        with st.container(key="scr_filters"):
            st.markdown('<div class="input-heading" style="font-size:1.05rem">Filters</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.multiselect("Sector", ["PSU", "Private"], key="p_scr_sector")
            c2.slider("Max P/E", 0.0, pe_max, step=1.0, key="p_scr_pe")
            c3.number_input("Min market cap (₹ crore)", 0, 2_000_000, step=5_000, key="p_scr_mcap")
            c1, c2, c3 = st.columns(3)
            c1.slider("Min dividend yield (%)", 0.0, 10.0, step=0.25, key="p_scr_dy")
            c2.slider("Min ROE (%)", -10.0, 30.0, step=1.0, key="p_scr_roe")
            c3.toggle("Only within 10% of 52-week high", key="p_scr_near")
        s = st.session_state
        ok = df["Sector"].isin(s.p_scr_sector)
        ok &= (df["P/E"] <= s.p_scr_pe) | (df["P/E"].isna() & (s.p_scr_pe >= pe_max))
        ok &= (df["Mkt cap (₹ cr)"].fillna(0) >= s.p_scr_mcap)
        ok &= (df["Div. yield"].fillna(0) * 100 >= s.p_scr_dy)
        ok &= (df["ROE"] * 100 >= s.p_scr_roe) | (df["ROE"].isna() & (s.p_scr_roe <= -10))
        if s.p_scr_near:
            ok &= df["From 52W high"] >= -0.10
        res = df[ok]
        c1, c2 = st.columns([3, 1])
        c1.markdown(f'<div class="sec-title2" style="margin-top:6px">{len(res)} of {len(df)} banks match</div>',
                    unsafe_allow_html=True)
        sort_opts = ["Mkt cap (₹ cr)", "P/E", "P/B", "Div. yield", "ROE", "Day %", "From 52W high"]
        c2.selectbox("Sort by", [o for o in sort_opts if o in res.columns], key="p_scr_sort")
        show_cols = ["Sector", "Name", "Price", "Day %", "Mkt cap (₹ cr)", "P/E", "P/B", "Div. yield", "ROE", "From 52W high"]
        res = res.sort_values(s.p_scr_sort, ascending=s.p_scr_sort in ("P/E", "P/B"))
        st.dataframe(res[[c for c in show_cols if c in res.columns]].style.format(
            {"Price": "₹{:,.2f}", "Day %": "{:+.2%}", "Mkt cap (₹ cr)": "{:,.0f}", "P/E": "{:.1f}", "P/B": "{:.2f}",
             "Div. yield": "{:.2%}", "ROE": "{:.1%}", "From 52W high": "{:+.1%}"}, na_rep="–"), width="stretch", height=420)
        pl = res.dropna(subset=["P/B", "ROE"])
        if len(pl) >= 2:
            fig = px.scatter(pl.reset_index(names="Bank"), x="P/B", y="ROE", size=pl["Mkt cap (₹ cr)"].fillna(1).clip(lower=1).values,
                             color="Sector", text="Bank", color_discrete_map={"PSU": "#16827b", "Private": "#285780"},
                             title="Valuation vs profitability (bubble size = market cap)")
            fig.update_traces(textposition="top center")
            fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Price-to-book (x)", yaxis_title="Return on equity")
            chart(fig, 460)
        bl = []
        if res["P/B"].notna().any():
            bl.append(f"Cheapest on book value: <b>{res['P/B'].idxmin()}</b> (P/B {res['P/B'].min():.2f}); most expensive: "
                      f"<b>{res['P/B'].idxmax()}</b> ({res['P/B'].max():.2f}).")
        if res["ROE"].notna().any():
            bl.append(f"Most profitable: <b>{res['ROE'].idxmax()}</b> (ROE {res['ROE'].max():.1%}).")
        if res["Div. yield"].notna().any() and res["Div. yield"].max() > 0:
            bl.append(f"Highest dividend yield: <b>{res['Div. yield'].idxmax()}</b> ({res['Div. yield'].max():.2%}).")
        both = res.dropna(subset=["P/B", "ROE"])
        if len(both):
            val = (both["ROE"] / both["P/B"]).idxmax()
            bl.append(f"Best 'value for profitability' (highest ROE per unit of P/B): <b>{val}</b>.")
        insight("Screener highlights", bl or ["No banks match — loosen the filters."],
                "For banks, P/B (price ÷ book value) and ROE are the classic pair: a bank earning a higher ROE usually "
                "deserves a higher P/B. Banks above the trend look expensive, those below look cheap. Fundamentals come "
                "from Yahoo Finance and can lag the latest quarterly results.")

    elif v == "fundamentals":
        opts = list(BANK_UNIVERSE)
        init("p_fund_bank", SYM_TO_NAME.get(BANKS[0], opts[0]))
        init("p_fund_stmt", "Income statement")
        c1, c2 = st.columns([2, 1])
        c1.selectbox("Company", opts, key="p_fund_bank")
        name = st.session_state.p_fund_bank
        sym = BANK_UNIVERSE[name]
        short = sym.replace(".NS", "")
        try:
            co = fetch_company(sym)
        except Exception:
            co = {}
        info = co.get("info") or {}
        if not info and co.get("divs") is None and co.get("income") is None:
            st.warning("Company fundamentals need Yahoo Finance, which isn't reachable right now.")
            return
        r = ratios(info)
        ind = " · ".join(x for x in [info.get("industry"), "PSU bank" if short in PSU_BANKS else "Private bank"] if x)
        st.markdown(f'<div class="co-head"><div><div class="co-name">{r["Name"] or name}</div>'
                    f'<div class="co-sub">NSE: {short} · {ind}</div></div>'
                    f'<div class="co-px">₹{r["Price"]:,.2f}</div></div>' if np.isfinite(r["Price"]) else
                    f'<div class="co-head"><div><div class="co-name">{name}</div><div class="co-sub">NSE: {short}</div></div></div>',
                    unsafe_allow_html=True)
        fmt = lambda x, f: "–" if x is None or not np.isfinite(x) else f.format(x)
        cards = [("Market cap", fmt(r["Mkt cap (₹ cr)"], "₹{:,.0f} cr")), ("P/E (trailing)", fmt(r["P/E"], "{:.1f}×")),
                 ("Price / book", fmt(r["P/B"], "{:.2f}×")), ("EPS (trailing)", fmt(r["EPS"], "₹{:.2f}")),
                 ("Book value / share", fmt(r["Book value"], "₹{:.2f}")), ("Dividend yield", fmt(r["Div. yield"], "{:.2%}")),
                 ("Return on equity", fmt(r["ROE"], "{:.1%}")), ("Return on assets", fmt(r["ROA"], "{:.2%}")),
                 ("Beta", fmt(r["Beta"], "{:.2f}")),
                 ("52-week range", f'{fmt(r["52W low"], "₹{:,.1f}")} – {fmt(r["52W high"], "₹{:,.1f}")}'),
                 ("Avg. daily volume", fmt(r["Avg volume"], "{:,.0f}")), ("Forward P/E", fmt(r["Fwd P/E"], "{:.1f}×"))]
        st.markdown('<div class="fc-grid">' + "".join(f'<div class="fc-card"><div class="fc-lbl">{l}</div>'
                    f'<div class="fc-val navy" style="font-size:1.25rem">{v_}</div></div>' for l, v_ in cards) + "</div>",
                    unsafe_allow_html=True)
        cal = co.get("calendar") or {}
        ev = []
        try:
            ed = cal.get("Earnings Date")
            ed = ed[0] if isinstance(ed, (list, tuple)) and ed else ed
            if ed:
                ev.append(("Next earnings date", pd.Timestamp(ed).strftime("%d %b %Y")))
            xd = cal.get("Ex-Dividend Date")
            if xd:
                ev.append(("Ex-dividend date", pd.Timestamp(xd).strftime("%d %b %Y")))
        except Exception:
            pass
        if ev:
            st.markdown('<div class="ev-row">' + "".join(f'<div class="ev"><span>{l}</span><b>{v_}</b></div>' for l, v_ in ev)
                        + "</div>", unsafe_allow_html=True)

        divs = co.get("divs")
        bullets = []
        if divs is not None and len(divs):
            dv = divs.copy()
            dv.index = pd.to_datetime(dv.index).tz_localize(None) if getattr(dv.index, "tz", None) else pd.to_datetime(dv.index)
            ann = dv.groupby(dv.index.year).sum().tail(12)
            fig = go.Figure(go.Bar(x=[str(y) for y in ann.index], y=ann.values, marker_color="#16827b",
                                   text=[f"₹{x:.2f}" for x in ann.values], textposition="outside"))
            fig.update_layout(title=f"{short}: dividends per share by year", yaxis_title="₹ per share")
            chart(fig, 360)
            yrs_paid = int((ann > 0).sum())
            bullets.append(f"{short} paid a dividend in <b>{yrs_paid} of the last {len(ann)}</b> years; latest year "
                           f"<b>₹{ann.iloc[-1]:.2f}</b> per share" + (f" (yield {r['Div. yield']:.2%})." if np.isfinite(r["Div. yield"]) else "."))
        else:
            st.info("No dividend history available for this company.")

        st.radio("Financial statement", ["Income statement", "Balance sheet"], key="p_fund_stmt", horizontal=True)
        stmt = co.get("income") if st.session_state.p_fund_stmt == "Income statement" else co.get("balance")
        KEY_ROWS = {"Income statement": ["Total Revenue", "Interest Income", "Interest Expense", "Net Interest Income",
                                         "Operating Revenue", "Pretax Income", "Tax Provision", "Net Income",
                                         "Net Income Common Stockholders", "Diluted EPS", "Basic EPS"],
                    "Balance sheet": ["Total Assets", "Cash And Cash Equivalents", "Total Liabilities Net Minority Interest",
                                      "Total Debt", "Stockholders Equity", "Common Stock Equity", "Tangible Book Value",
                                      "Ordinary Shares Number"]}[st.session_state.p_fund_stmt]
        if stmt is not None and len(stmt):
            stt = stmt.copy()
            rows_ = [k for k in KEY_ROWS if k in stt.index] or list(stt.index[:12])
            stt = stt.loc[rows_]
            stt.columns = [pd.Timestamp(c).strftime("FY %Y") if not isinstance(c, str) else c for c in stt.columns]
            per_share = [k for k in rows_ if "EPS" in k]
            counts = [k for k in rows_ if "Shares" in k]
            disp = stt.astype(float).copy()
            money_rows = [k for k in rows_ if k not in per_share + counts]
            disp.loc[money_rows] = disp.loc[money_rows] / 1e7
            st.dataframe(disp.style.format("{:,.0f}", na_rep="–", subset=pd.IndexSlice[money_rows + counts, :])
                         .format("₹{:,.2f}", na_rep="–", subset=pd.IndexSlice[per_share, :]), width="stretch")
            st.caption("Amounts in ₹ crore (EPS in ₹ per share). Source: Yahoo Finance annual statements.")
            if "Net Income" in stt.index and stt.shape[1] >= 2:
                ni = stt.loc["Net Income"].astype(float).dropna()
                if len(ni) >= 2 and ni.iloc[-1] != 0:
                    g_ = ni.iloc[0] / ni.iloc[1] - 1
                    bullets.append(f"Net profit in {stt.columns[0]}: <b>₹{ni.iloc[0] / 1e7:,.0f} crore</b>, "
                                   f"<b>{g_:+.0%}</b> vs the year before.")
        else:
            st.info("Financial statements aren't available for this company right now.")

        try:
            info_all = fetch_info_many(tuple(BANK_UNIVERSE.values()))
        except Exception:
            info_all = {}
        peers = pd.DataFrame({BANK_UNIVERSE_SYM[s]: ratios(i) for s, i in info_all.items() if i}).T
        if len(peers) and "P/B" in peers:
            peers["Sector"] = ["PSU" if b in PSU_BANKS else "Private" for b in peers.index]
            grp = "PSU" if short in PSU_BANKS else "Private"
            pg = peers[peers["Sector"] == grp]["P/B"].astype(float).dropna().sort_values()
            if len(pg) >= 2:
                fig = go.Figure(go.Bar(x=pg.index, y=pg.values, marker_color=["#16827b" if b == short else "#cbd5e1" for b in pg.index],
                                       text=[f"{x:.2f}×" for x in pg.values], textposition="outside"))
                fig.update_layout(title=f"Price-to-book vs other {grp} banks", yaxis_title="P/B (×)")
                chart(fig, 360)
                if short in pg.index:
                    med = pg.median()
                    bullets.append(f"{short} trades at <b>{pg[short]:.2f}× book</b> vs a {grp}-bank median of "
                                   f"{med:.2f}× → " + ("<b>cheaper</b> than peers." if pg[short] < med else "<b>pricier</b> than peers."))
        if np.isfinite(r["ROE"]):
            bullets.append(f"ROE of <b>{r['ROE']:.1%}</b>: every ₹100 of shareholders' money earned ₹{r['ROE'] * 100:.1f} "
                           "of profit last year. Indian banks above ~15% are generally seen as strong.")
        insight("Fundamentals in plain words", bullets or ["Limited data available for this company."],
                "P/E = price ÷ earnings per share (how many years of profit you pay for). P/B = price ÷ book value per "
                "share — the main valuation yardstick for banks. Data from Yahoo Finance may lag the latest results.")

    elif v == "news":
        init("p_news_banks", [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME][:4] or ["State Bank of India"])
        init("p_news_filter", "All")
        init("p_news_mkt", True)
        c1, c2, c3 = st.columns([3, 1.3, 1])
        c1.multiselect("Banks", list(BANK_UNIVERSE), key="p_news_banks", max_selections=6)
        c2.radio("Show", ["All", "Positive", "Neutral", "Negative"], key="p_news_filter", horizontal=True)
        c3.toggle("Market news", key="p_news_mkt", help="Also include NIFTY 50 headlines.")
        targets = {BANK_UNIVERSE[n].replace(".NS", ""): BANK_UNIVERSE[n] for n in st.session_state.p_news_banks}
        if st.session_state.p_news_mkt:
            targets["NIFTY 50"] = INDICES["NIFTY 50"]
        items, failed = [], []
        for lab, sym in targets.items():
            try:
                for it in fetch_news(sym):
                    tag, sc = sentiment(it["title"] + " " + it["summary"])
                    items.append({**it, "who": lab, "tag": tag, "score": sc})
            except Exception:
                failed.append(lab)
        if not items:
            st.warning("No headlines available — Yahoo Finance news isn't reachable right now." if failed else
                       "No recent headlines for the selected banks.")
            return
        news = pd.DataFrame(items).drop_duplicates(subset=["title"])
        news["t"] = pd.to_datetime(news["time"], utc=True, errors="coerce")
        news = news.sort_values("t", ascending=False, na_position="last")
        cnt = news.groupby(["who", "tag"]).size().unstack(fill_value=0).reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
        fig = go.Figure()
        for tag, col in [("Positive", "#16a34a"), ("Neutral", "#94a3b8"), ("Negative", "#dc2626")]:
            fig.add_trace(go.Bar(y=cnt.index, x=cnt[tag], name=tag, orientation="h", marker_color=col))
        fig.update_layout(barmode="stack", title="Headline sentiment by bank", xaxis_title="Number of headlines")
        chart(fig, max(260, 46 * len(cnt) + 120))
        show = news if st.session_state.p_news_filter == "All" else news[news["tag"] == st.session_state.p_news_filter]
        html = ""
        for _, n in show.head(40).iterrows():
            summ = n["summary"][:220] + ("…" if len(n["summary"]) > 220 else "")
            link = f'<a href="{n["link"]}" target="_blank">{n["title"]}</a>' if n["link"] else n["title"]
            html += (f'<div class="nw"><div class="nw-top"><span class="nw-tag {n["tag"].lower()}">{n["tag"]}</span>'
                     f'<span class="nw-who">{n["who"]}</span><span class="nw-meta">{n["source"]} · {ago(n["t"])}</span></div>'
                     f'<div class="nw-title">{link}</div>' + (f'<div class="nw-sum">{summ}</div>' if summ else "") + "</div>")
        st.markdown(html or '<div class="sec-note">No headlines in this category.</div>', unsafe_allow_html=True)
        tot = news["tag"].value_counts()
        mood = news["score"].mean()
        insight("News mood", [
            f"<b>{len(news)}</b> recent headlines: <b>{tot.get('Positive', 0)}</b> positive, "
            f"<b>{tot.get('Neutral', 0)}</b> neutral, <b>{tot.get('Negative', 0)}</b> negative.",
            "Overall tone: " + ("<b>positive</b>." if mood > 0.15 else "<b>negative</b>." if mood < -0.15 else "<b>mixed / neutral</b>."),
            (f"Most positive coverage: <b>{(cnt['Positive'] - cnt['Negative']).idxmax()}</b>; most negative: "
             f"<b>{(cnt['Positive'] - cnt['Negative']).idxmin()}</b>.") if len(cnt) > 1 else "",
        ], "Sentiment is tagged with a simple keyword method (words like 'surge', 'profit', 'upgrade' vs 'fall', 'loss', "
           "'downgrade'). It's a quick guide, not a judgement on the stock — always read the headline itself.")

    elif v == "alerts":
        init("alerts", [])
        init("p_watch", [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"])
        st.markdown('<div class="sec-note">Set price targets or % move triggers. The app checks live prices every '
                    '60 seconds and pops up a notification when one is hit. Alerts work while this app is open in your '
                    'browser and last for this session.</div>', unsafe_allow_html=True)
        st.multiselect("Watchlist", list(BANK_UNIVERSE), key="p_watch")
        CONDS = ["Price rises above (₹)", "Price falls below (₹)", "Day move up by at least (%)",
                 "Day move down by at least (%)"]
        with st.form("add_alert", clear_on_submit=True, border=False):
            st.markdown('<div class="input-heading" style="font-size:1.05rem">New alert</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1])
            a_name = c1.selectbox("Bank", list(BANK_UNIVERSE),
                                  index=list(BANK_UNIVERSE).index(st.session_state.p_watch[0]) if st.session_state.p_watch else 0)
            a_cond = c2.selectbox("Condition", CONDS)
            a_val = c3.number_input("Value", min_value=0.0, value=100.0, step=0.5)
            c4.write("")
            if c4.form_submit_button("Add alert", type="primary", width="stretch"):
                st.session_state.alerts.append({"id": f"{len(st.session_state.alerts)}-{_dt.now().timestamp():.0f}",
                                                "name": a_name, "cond": a_cond, "value": float(a_val),
                                                "created": _dt.now().strftime("%d %b %H:%M"), "triggered": None})
                st.toast(f"Alert added for {BANK_UNIVERSE[a_name].replace('.NS', '')}", icon="✅")

        def remove_alert(aid):
            st.session_state.alerts = [a for a in st.session_state.alerts if a["id"] != aid]

        def clear_triggered():
            st.session_state.alerts = [a for a in st.session_state.alerts if not a["triggered"]]

        @st.fragment(run_every=60)
        def monitor():
            alerts = st.session_state.alerts
            names = list(dict.fromkeys(list(st.session_state.p_watch) + [a["name"] for a in alerts]))
            if not names:
                st.info("Add banks to your watchlist or create an alert to start monitoring.")
                return
            q, src = get_quotes({n: BANK_UNIVERSE[n] for n in names})
            now = market_status()[1]
            for a in alerts:
                if a["triggered"] or a["name"] not in q.index:
                    continue
                row = q.loc[a["name"]]
                hit = {CONDS[0]: row["last"] >= a["value"], CONDS[1]: row["last"] <= a["value"],
                       CONDS[2]: row["pct"] * 100 >= a["value"], CONDS[3]: row["pct"] * 100 <= -a["value"]}[a["cond"]]
                if hit:
                    a["triggered"] = now.strftime("%d %b %H:%M")
                    st.toast(f"🔔 {BANK_UNIVERSE[a['name']].replace('.NS', '')}: {a['cond'].split(' (')[0].lower()} "
                             f"{a['value']:g} — now ₹{row['last']:,.2f} ({row['pct']:+.2%})", icon="🔔")
            st.markdown(f'<div class="al-status"><span class="mk-dot" style="background:{"#22c55e" if src == "live" else "#f59e0b"}">'
                        f'</span>Monitoring {len([a for a in alerts if not a["triggered"]])} active alert(s) · last check '
                        f'{now:%H:%M:%S} IST · {"live prices" if src == "live" else "offline: last closes"}</div>',
                        unsafe_allow_html=True)
            if alerts:
                st.markdown('<div class="sec-title2">Your alerts</div>', unsafe_allow_html=True)
                for a in alerts:
                    row = q.loc[a["name"]] if a["name"] in q.index else None
                    sym = BANK_UNIVERSE[a["name"]].replace(".NS", "")
                    if row is not None and "Price" in a["cond"]:
                        gap = a["value"] - row["last"]
                        dist = f"now ₹{row['last']:,.2f} · {abs(gap):,.2f} away ({abs(gap) / row['last']:.1%})"
                    elif row is not None:
                        dist = f"today {row['pct']:+.2%}"
                    else:
                        dist = "no price yet"
                    status = (f'<span class="al-chip hit">Triggered {a["triggered"]}</span>' if a["triggered"]
                              else '<span class="al-chip wait">Waiting</span>')
                    c1, c2 = st.columns([6, 1])
                    unit = "₹" if "Price" in a["cond"] else ""
                    pct = "%" if "%" in a["cond"] else ""
                    c1.markdown(f'<div class="al-row"><b>{sym}</b><span>{a["cond"].split(" (")[0]} {unit}{a["value"]:g}{pct}</span>'
                                f'<span class="al-dist">{dist}</span>{status}</div>', unsafe_allow_html=True)
                    c2.button("Remove", key=f"rm_{a['id']}", on_click=remove_alert, args=(a["id"],), width="stretch")
                if any(a["triggered"] for a in alerts):
                    st.button("Clear triggered alerts", key="clr_alerts", on_click=clear_triggered)
            wl = [n for n in st.session_state.p_watch if n in q.index]
            if wl:
                st.markdown('<div class="sec-title2">Watchlist digest</div>', unsafe_allow_html=True)
                cols = st.columns(min(len(wl), 4), gap="medium")
                for i, n in enumerate(wl):
                    sym = BANK_UNIVERSE[n].replace(".NS", "")
                    spark = prices_all[sym].iloc[-60:] if sym in prices_all.columns else None
                    cols[i % len(cols)].markdown(quote_card(sym, n, q.loc[n], spark), unsafe_allow_html=True)
                dig = q.loc[wl, ["last", "chg", "pct"]].rename(columns={"last": "Price (₹)", "chg": "Change (₹)", "pct": "Change (%)"})
                dig["Change (%)"] = (dig["Change (%)"] * 100).round(2)
                dig["Active alerts"] = [sum(1 for a in alerts if a["name"] == n and not a["triggered"]) for n in wl]
                dig.insert(0, "Symbol", [BANK_UNIVERSE[n].replace(".NS", "") for n in wl])
                st.download_button("Download watchlist digest (CSV)", dig.round(2).to_csv(index_label="Bank").encode(),
                                   f"watchlist_digest_{now:%Y%m%d_%H%M}.csv", "text/csv")
                up_ = [BANK_UNIVERSE[n].replace(".NS", "") for n in wl if q.loc[n, "pct"] > 0]
                insight("Watchlist digest", [
                    f"<b>{len(up_)} of {len(wl)}</b> watchlist banks are up: {', '.join(up_) if up_ else 'none'}.",
                    f"Biggest mover: <b>{BANK_UNIVERSE[q.loc[wl, 'pct'].abs().idxmax()].replace('.NS', '')}</b> "
                    f"({q.loc[q.loc[wl, 'pct'].abs().idxmax(), 'pct']:+.2%}).",
                    f"{sum(1 for a in alerts if a['triggered'])} alert(s) triggered this session.",
                ], "Notifications appear in the corner of the screen. They work while this tab is open; email or phone "
                   "alerts would need a paid messaging service connected to the app.")
        monitor()


# ===========================================================================
# ROUTER
# ===========================================================================
ticker_tape()
sec, view = st.session_state.section, st.session_state.view
if sec == "home" or sec not in SECTIONS:
    page_home()
elif view is None:
    page_folder(sec)
else:
    view_header(sec, view)
    {"market": page_market, "research": page_research, "data": page_data, "portfolio": page_portfolio, "ardl": page_ardl,
     "algo": page_algo, "compare": page_compare}[sec](view)
    prev_next(sec, view)
