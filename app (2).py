"""
PSU Bank Stocks – Financial Analytics App
Portfolio Optimisation · ARDL · Algorithmic Trading  (1-Year & 5-Year)

Open a section in the sidebar, then a view. Each view leads with its main
finding, followed by the chart or table behind it.
Run locally:   streamlit run app.py
"""
from datetime import datetime as _dt
from pathlib import Path
import html as _html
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
DEFAULT_TICKERS = ["CENTRALBK.NS", "IOB.NS", "CANBK.NS", "UCOBANK.NS"]
APP_TITLE = "PSU Bank Analytics"
APP_SUBTITLE = "Financial Analytics project, NMIMS Bengaluru"
PERIODS = {"1 Year": 1, "5 Years": 5}
BUNDLED = Path(__file__).parent / "data" / "prices_5y.csv"
# One colour per bank, checked for colour blindness on white and on the dark home panel.
# Green and red are kept for gains and losses only.
COLORS = ["#B0186F", "#C27400", "#2A92DE", "#5B3FB5", "#7A4A2B", "#6B7280"]
COLORS_DARK = ["#E0559F", "#C98A12", "#3E9BE0", "#7A5CE6", "#B58A6A", "#A3A9B5"]
INK, MUTED, BASE = "#21134D", "#5A5074", "#8479A8"  # main series, small text, baseline series
GAIN, LOSS = "#12733C", "#B3261E"
SEQ = ["#E9E4F5", "#9A8CC6", "#21134D"]
FONT = "Anek Latin, sans-serif"
FINDING = {"slot": None}  # where the current page puts its main finding
ARDL_FORMS = ["Log returns (stationary)", "Log prices (levels)"]

SECTIONS = {
    "market": ("", "Market & NIFTY", "Live prices, comparison with NIFTY, beta, returns by year and a bank explorer."),
    "research": ("", "Research & Alerts", "Market movers, a screener, company fundamentals, news sentiment and price alerts."),
    "data": ("", "Data & EDA", "Prices, returns, risk, correlation and drawdowns for your banks."),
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
        ("scoreboard", "Strategy scoreboard", "Every strategy on every bank"),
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
@import url('https://fonts.googleapis.com/css2?family=Anek+Latin:wdth,wght@75..125,300..800&display=swap');
:root {
  --ink: #21134D; --ink-2: #5A5074; --paper: #FAF9FD; --card: #FFFFFF; --wash: #EFECF7; --line: #D9D4E6;
  --gain: #12733C; --loss: #B3261E; --focus: #C27400;
  --s1: 0.8125rem; --s2: 0.9375rem; --s3: 1.0625rem; --s4: 1.375rem; --s5: 2rem; --r: 8px;
}
html, body, .stApp, .stMarkdown, p, li, label, input, button, h1, h2, h3, h4 { font-family: 'Anek Latin', sans-serif; }
h1, h2, h3, h4 { font-family: 'Anek Latin', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.stApp { background: var(--paper) !important; color: var(--ink) !important; }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1280px; }
.stButton button:focus-visible, .stDownloadButton button:focus-visible, a:focus-visible {
  outline: 3px solid var(--focus) !important; outline-offset: 2px; }
/* Sidebar */
section[data-testid="stSidebar"] { background: var(--wash) !important; border-right: 1px solid var(--line); }
.sb-brand { padding: 0 4px 14px; }
.sb-name { font-stretch: 85%; font-weight: 700; font-size: var(--s4); line-height: 1.1; color: var(--ink); }
.sb-sub, .sb-foot { font-size: var(--s1); color: var(--ink-2); line-height: 1.5; }
.sb-foot { border-top: 1px solid var(--line); margin-top: 14px; padding-top: 12px; }
.sb-label { font-size: var(--s1); font-weight: 600; color: var(--ink-2); margin: 12px 0 2px 4px; }
.sb-mkt { border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 8px 4px; font-size: var(--s2); }
.sb-mkt div { display: flex; justify-content: space-between; gap: 8px; padding: 2px 0; font-variant-numeric: tabular-nums; }
section[data-testid="stSidebar"] .stButton button {
  background: transparent; border: 0 !important; border-radius: var(--r); justify-content: flex-start;
  min-height: 38px; padding: 0.35rem 0.7rem; color: var(--ink); }
section[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; }
section[data-testid="stSidebar"] .stButton button p { font-size: var(--s2); font-weight: 500; text-align: left; }
section[data-testid="stSidebar"] .stButton button:hover { background: #E0DAF0; color: var(--ink); }
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] { background: var(--ink); color: #fff; }
section[data-testid="stSidebar"] .stButton button[kind="primary"] p { font-weight: 600; }
.st-key-p_period [role="radiogroup"] { background: #DED8ED; border-radius: var(--r); padding: 4px; gap: 4px; flex-wrap: nowrap; }
.st-key-p_period [role="radiogroup"] label { flex: 1; justify-content: center; margin: 0; padding: 6px 10px; border-radius: 6px; }
.st-key-p_period [role="radiogroup"] label > div:first-child { display: none; }
.st-key-p_period [role="radiogroup"] label:has(input:checked) { background: #fff; }
.st-key-p_period [role="radiogroup"] label:has(input:focus-visible) { outline: 3px solid var(--focus); }
/* Main buttons */
[data-testid="stMain"] .stButton button, [data-testid="stMain"] .stDownloadButton button {
  border-radius: var(--r); border: 1px solid #A79FC0; background: var(--card); color: var(--ink); min-height: 44px; font-weight: 600; }
[data-testid="stMain"] .stButton button:hover, [data-testid="stMain"] .stDownloadButton button:hover {
  background: var(--wash); border-color: var(--ink); color: var(--ink); }
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"] { background: var(--ink); border-color: var(--ink); color: #fff; }
[data-testid="stMain"] button[kind="primary"]:hover, [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #3A2675; color: #fff; }
/* The weave: the one loud thing in the app */
.weave { background: var(--ink); color: #fff; border-radius: var(--r); padding: 34px 36px 26px; overflow: hidden; margin-bottom: 30px; }
.weave h1 { color: #fff !important; font-stretch: 82%; font-weight: 600 !important; font-size: clamp(2rem, 4.4vw, 3.5rem) !important;
  line-height: 1.02; letter-spacing: -0.015em; margin: 0; padding: 0; max-width: 17ch; text-wrap: balance; }
.weave-sub { color: #CFC6E6; font-size: var(--s3); margin: 12px 0 0; max-width: 62ch; }
.weave svg { display: block; width: calc(100% + 72px); height: clamp(210px, 30vw, 360px); margin: 6px -36px 10px; animation: draw 2.4s cubic-bezier(.3,.1,.2,1) both; }
.weave svg path { fill: none; stroke-width: 1.15; mix-blend-mode: screen; animation: glow 7s ease-in-out infinite; }
.weave svg .g1 { animation-delay: -1.4s; } .weave svg .g2 { animation-delay: -2.8s; }
.weave svg .g3 { animation-delay: -4.2s; } .weave svg .g4 { animation-delay: -5.6s; }
@keyframes draw { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0 0 0 0); } }
@keyframes glow { 0%, 100% { opacity: .38; } 50% { opacity: 1; } }
.wv-banks { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 24px; }
.wv-bank { border-top: 4px solid; padding-top: 10px; font-variant-numeric: tabular-nums; }
.wv-n { font-size: var(--s2); color: #E4DEF3; min-height: 1.5em; }
.wv-r { font-size: var(--s5); font-stretch: 85%; font-weight: 600; line-height: 1.15; }
.wv-m { font-size: var(--s2); color: #CFC6E6; }
.weave .up { color: #8FE3AE; } .weave .dn { color: #FFB0A6; }
/* Page heading, findings */
.ph { display: flex; justify-content: space-between; align-items: flex-end; gap: 8px 24px; flex-wrap: wrap; padding-bottom: 12px; border-bottom: 1px solid var(--line); }
.ph-t { font-size: var(--s5); font-stretch: 85%; font-weight: 700; line-height: 1.1; }
.ph-d, .ph-m, .sec-note { color: var(--ink-2); font-size: var(--s2); }
.finding { padding: 6px 0 4px; max-width: 78ch; }
.finding .lead { font-size: var(--s4); line-height: 1.35; font-weight: 400; margin: 0 0 8px; }
.finding .lead b { font-weight: 700; }
.finding ul { margin: 0; padding-left: 1.1rem; color: #3D325E; }
.finding li { font-size: var(--s3); margin: 3px 0; }
.how { font-size: var(--s2); color: var(--ink-2); max-width: 78ch; margin: 2px 0 10px; }
.sec-title { font-size: var(--s4); font-stretch: 88%; font-weight: 700; margin: 12px 0 10px; }
.input-heading { font-size: var(--s3); font-weight: 700; margin: 0 0 10px; }
/* Market */
.up { color: var(--gain); font-weight: 600; } .dn { color: var(--loss); font-weight: 600; }
.strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); margin: 0 0 24px; font-variant-numeric: tabular-nums; }
.strip > div { padding: 12px 14px 12px 0; }
.strip .n { font-size: var(--s2); color: var(--ink-2); } .strip .v { font-size: var(--s4); font-weight: 600; line-height: 1.25; }
.status { font-size: var(--s2); color: var(--ink-2); margin-bottom: 8px; }
.status i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #8479A8; margin-right: 7px; }
.status.open i { background: var(--gain); }
.tick { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 16px; margin-bottom: 12px; font-variant-numeric: tabular-nums; }
.tick-sym { font-size: var(--s3); font-weight: 700; } .tick-name { font-size: var(--s1); color: var(--ink-2); min-height: 1.4em; }
.tick-px { font-size: var(--s5); font-stretch: 85%; font-weight: 600; line-height: 1.2; }
.tick svg { display: block; width: 100%; height: 52px; margin: 8px 0; }
.mk-range { display: flex; align-items: center; gap: 8px; font-size: var(--s1); color: var(--ink-2); }
.mk-rbar { flex: 1; height: 4px; background: var(--line); position: relative; }
.mk-rbar i { position: absolute; top: -4px; width: 3px; height: 12px; background: var(--ink); transform: translateX(-50%); }
/* Home results and section menus */
[class*="st-key-tile_"] { border-top: 3px solid var(--ink); padding-top: 14px; }
.tile-t { font-size: var(--s4); font-stretch: 88%; font-weight: 700; }
.tile-d { font-size: var(--s3); color: #3D325E; min-height: 4.6em; }
.tile-v { min-height: 140px; display: flex; align-items: center; }
.bar { display: flex; gap: 2px; width: 100%; height: 56px; } .bar div { border-radius: 4px; }
.keys { display: flex; flex-wrap: wrap; gap: 2px 14px; font-size: var(--s1); color: var(--ink-2); margin-top: 8px; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.cells { display: grid; gap: 3px; width: 100%; max-width: 360px; font-size: var(--s1); font-variant-numeric: tabular-nums; }
.cells span { color: var(--ink-2); overflow: hidden; white-space: nowrap; align-self: center; }
.cells div { height: 24px; display: flex; align-items: center; justify-content: center; border-radius: 4px; }
[class*="st-key-sub_"] { border-top: 1px solid #A79FC0; padding: 14px 0 22px; }
.sub-t { font-size: var(--s4); font-stretch: 88%; font-weight: 700; } .sub-d { color: var(--ink-2); font-size: var(--s3); min-height: 3em; }
/* Data panels */
[data-testid="stMetric"], [data-testid="stPlotlyChart"] { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 12px; }
[data-testid="stMetricValue"] { font-stretch: 85%; font-weight: 600; }
.pf-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin: 6px 0 16px; }
.fc-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 4px 0 16px; }
.pfc, .fc-card, .panel, .matrix-wrap { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 16px; font-variant-numeric: tabular-nums; }
.pfc-name { font-size: var(--s4); font-stretch: 88%; font-weight: 700; } .pfc-sub { font-size: var(--s1); color: var(--ink-2); }
.pfc-row { display: flex; justify-content: space-between; align-items: baseline; padding: 8px 0; border-top: 1px solid var(--line); }
.pfc-row span, .fc-lbl, .fc-sub { font-size: var(--s2); color: var(--ink-2); } .pfc-row b { font-size: var(--s4); font-weight: 600; }
.fc-card.hl { background: var(--ink); color: #fff; } .fc-card.hl * { color: #fff; }
.fc-val { font-size: var(--s4); font-weight: 600; }
.pos { color: var(--gain); } .neg { color: var(--loss); } .navy, .indigo { color: var(--ink); }
.alloc-bar { display: flex; gap: 2px; height: 14px; background: var(--wash); } .alloc { margin: 8px 0 16px; }
.alloc-txt { display: flex; justify-content: space-between; margin-top: 6px; font-size: var(--s2); }
.alloc-ok { color: var(--gain); font-weight: 600; } .alloc-bad { color: #8A5200; font-weight: 600; }
.return-row { display: flex; justify-content: space-between; padding: 10px 4px; border-bottom: 1px solid var(--line); } .return-row:last-child { border: 0; }
.matrix-wrap { overflow-x: auto; } .matrix { width: 100%; border-collapse: collapse; text-align: right; }
.matrix th, .matrix td { padding: 9px 10px; border: 0; border-bottom: 1px solid var(--line); } .matrix th:first-child { text-align: left; }
.matrix tr:last-child > * { border-bottom: 0; } .matrix td.diag { background: var(--wash); font-weight: 700; }
.guide { margin: 6px 0 14px; max-width: 86ch; } .guide-row { display: flex; gap: 14px; padding: 7px 0; border-bottom: 1px solid var(--line); font-size: var(--s2); }
.guide-key { flex: 0 0 130px; font-weight: 700; } .formula { padding: 12px 0; font-size: var(--s2); }
/* Research */
.mv-h { font-size: var(--s4); font-stretch: 88%; font-weight: 700; margin-bottom: 6px; }
.mv-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 9px 0; border-top: 1px solid var(--line); font-variant-numeric: tabular-nums; }
.mv-row small { display: block; color: var(--ink-2); font-size: var(--s1); }
.facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 0 24px; margin: 8px 0 18px; font-variant-numeric: tabular-nums; }
.facts > div { border-top: 1px solid var(--line); padding: 10px 0; } .facts span { display: block; font-size: var(--s2); color: var(--ink-2); } .facts b { font-size: var(--s4); font-weight: 600; }
.nw { border-top: 1px solid var(--line); padding: 12px 0; } .nw-top { font-size: var(--s1); color: var(--ink-2); }
.nw-title, .nw-title a { font-size: var(--s3); font-weight: 600; color: var(--ink) !important; }
.nw-tag { font-weight: 700; } .nw-tag.positive { color: var(--gain); } .nw-tag.negative { color: var(--loss); }
.al { border-top: 1px solid var(--line); padding: 10px 0; } .al small { display: block; font-size: var(--s2); color: var(--ink-2); }
@media (max-width: 800px) {
  .pf-grid { grid-template-columns: 1fr; } .fc-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .weave { padding: 24px 20px; } .weave svg { width: calc(100% + 40px); margin: 6px -20px 10px; }
  .wv-banks { grid-template-columns: 1fr 1fr; gap: 18px; } .tile-d, .sub-d { min-height: 0; } .guide-row { display: block; }
}
@media (prefers-reduced-motion: reduce) { .weave svg { animation: none; } .weave svg path { animation: none; opacity: .75; } }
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


def _pct_span(p: float) -> str:
    """p is a fraction: 0.012 -> ▲ 1.20%"""
    return f'<span class="{"up" if p >= 0 else "dn"}">{"▲" if p >= 0 else "▼"} {abs(p):.2%}</span>'


def style(df: pd.DataFrame, pct_cols=(), num_cols=(), money_cols=()):
    fmt = {c: "{:.2%}" for c in pct_cols if c in df.columns}
    fmt.update({c: "{:.3f}" for c in num_cols if c in df.columns})
    fmt.update({c: "₹{:,.2f}" for c in money_cols if c in df.columns})
    return df.style.format(fmt, na_rep="–")


def shade(df: pd.DataFrame, fmt: str):
    """Table shaded purple (negative) to green (positive), centred on zero."""
    m = float(np.nanmax(np.abs(df.to_numpy(dtype=float)))) or 1.0
    return df.style.format(fmt, na_rep="–").background_gradient(cmap="PRGn", vmin=-1.6 * m, vmax=1.6 * m, axis=None)


def insight(title: str, bullets: list[str], how: str | None = None):
    """The finding goes to the top of the page (first bullet large); the reading guide stays under the chart."""
    items = [b for b in bullets if b]
    if items:
        rest = "".join(f"<li>{b}</li>" for b in items[1:])
        body = f'<div class="finding"><p class="lead">{items[0]}</p>' + (f"<ul>{rest}</ul>" if rest else "") + "</div>"
        (FINDING["slot"] or st).markdown(body, unsafe_allow_html=True)
    if how:
        st.markdown(f'<div class="how"><b>How to read it.</b> {how}</div>', unsafe_allow_html=True)


def chart(fig, height=440, zoom=True):
    t = fig.layout.title.text
    if t:
        fig.update_layout(title=dict(text=str(t), font=dict(size=17, family=FONT, color=INK), x=0.01, xanchor="left"))
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=12, r=12, t=56, b=12),
        font=dict(family=FONT, color=INK, size=14),
        legend_title=None,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        colorway=COLORS,
        legend=dict(font=dict(color=INK)),
    )
    for upd in (fig.update_xaxes, fig.update_yaxes):
        upd(gridcolor="#ECE9F4", linecolor="#D9D4E6", zerolinecolor="#A79FC0", title_font_color=INK, tickfont_color=MUTED)
    _decorate(fig, height, zoom)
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


def _decorate(fig, height, zoom=True):
    """Shared chart graphics: tooltips, rounded bars, and for time series a zoom bar, crosshair and end dots."""
    try:
        fig.update_layout(hoverlabel=dict(bgcolor="#ffffff", bordercolor="#D9D4E6",
                                          font=dict(family=FONT, color=INK, size=12)))
        try:
            fig.update_layout(barcornerradius=4)
        except Exception:
            pass
        xs = _is_timeseries(fig)
        if xs is None:
            return
        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1,
                         spikedash="dot", spikecolor="#94a3b8")
        if zoom and height >= 360 and (xs.max() - xs.min()).days > 90:
            fig.update_layout(xaxis=dict(rangeselector=dict(
                buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                         dict(count=6, label="6M", step="month", stepmode="backward"),
                         dict(count=1, label="YTD", step="year", stepmode="todate"),
                         dict(count=1, label="1Y", step="year", stepmode="backward"),
                         dict(step="all", label="All")],
                x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="#EFECF7", activecolor="#C9BFE6",
                bordercolor="#D9D4E6", borderwidth=1, font=dict(size=11, color=INK))))
        lines = [t for t in fig.data if getattr(t, "type", "") == "scatter" and (t.mode in (None, "lines"))
                 and not getattr(t, "fill", None) and getattr(t.line, "width", None) != 0
                 and getattr(t, "xaxis", "x") in (None, "x")]
        if 0 < len(lines) <= 8:
            for t in lines:
                col = t.line.color
                if not col or len(t.x) == 0:
                    continue
                fig.add_trace(go.Scatter(x=[t.x[-1]], y=[t.y[-1]], mode="markers", showlegend=False,
                                         hoverinfo="skip",
                                         marker=dict(size=9, color=col, line=dict(color="#ffffff", width=2))))
    except Exception:
        pass


def nav(section: str, view: str | None = None):
    st.session_state.section, st.session_state.view = section, view
    if section in SECTIONS and section not in st.session_state.open_folders:
        st.session_state.open_folders = st.session_state.open_folders + [section]


def toggle_folder(section: str):
    """Folder click: open its page first; close it only if you are already on that page."""
    s = st.session_state
    if section in s.open_folders and s.section == section and s.view is None:
        s.open_folders = [x for x in s.open_folders if x != section]
    else:
        nav(section)


def init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value


for _k in [k for k in st.session_state.keys() if str(k).startswith("p_")]:
    st.session_state[_k] = st.session_state[_k]

init("section", "home")
init("alerts", [])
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


def pf_card(name: str, ret: float, vol: float, sharpe: float, sub: str = "") -> str:
    sub_html = f'<div class="pfc-sub">{sub}</div>' if sub else ""
    sh = f"{sharpe:.2f}" if np.isfinite(sharpe) else "–"
    return (
        f'<div class="pfc"><div class="pfc-name">{name}</div>{sub_html}'
        f'<div class="pfc-row"><span>Expected return</span><b class="{"pos" if ret >= 0 else "neg"}">{ret:+.2%}</b></div>'
        f'<div class="pfc-row"><span>Volatility</span><b>{vol:.2%}</b></div>'
        f'<div class="pfc-row"><span>Sharpe ratio</span><b>{sh}</b></div></div>'
    )


@st.cache_data(show_spinner="Simulating 5,000 future paths…")
def c_forecast(prices, weights, horizon, method, drift, rf):
    return an.portfolio_forecast(prices, list(weights), horizon, 5000, method, drift, rf)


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
with st.sidebar:
    st.markdown(
        f'<div class="sb-brand"><div class="sb-name">{APP_TITLE}</div><div class="sb-sub">{APP_SUBTITLE}</div></div>',
        unsafe_allow_html=True,
    )
    sb_market = st.container()
    st.markdown('<div class="sb-label">Analysis window</div>', unsafe_allow_html=True)
    st.radio("Analysis window", list(PERIODS), key="p_period", horizontal=True, label_visibility="collapsed")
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
        st.text_input("Yahoo Finance tickers", key="p_tickers", help="NSE tickers end in .NS, separated by commas.")
        st.radio("Data source", ["Live – Yahoo Finance", "Bundled CSV in repo", "Upload CSV"], key="p_source")
        upload = st.file_uploader("CSV: Date + one column per bank", type="csv") if st.session_state.p_source == "Upload CSV" else None
        st.number_input("Risk-free rate (% p.a.)", 0.0, 15.0, step=0.25, key="p_rf", help="Current 91-day T-bill or 10-yr G-sec yield.")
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
        data_note = "Live, Yahoo Finance"
    elif source == "Bundled CSV in repo":
        prices_all, data_note = load_csv(BUNDLED), "Bundled CSV"
    else:
        if upload is None:
            st.info("Upload a CSV under Settings in the sidebar to continue.")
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
for _b in BANKS:
    init(f"p_cw_{_b}", round(100 / len(BANKS), 2))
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
st.session_state.p_ardl_x = _saved_x or _others


# ---------------------------------------------------------------------------
# MARKET DATA — NIFTY indices, live quotes, bank universe
# ---------------------------------------------------------------------------
INDICES = {"NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK", "NIFTY PSU BANK": "^CNXPSUBANK"}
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
PSU_BANKS = {"SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK", "IOB", "UCOBANK", "CENTRALBK", "PSB"}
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
        return _bench_live(), "Live, Yahoo Finance"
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

if st.session_state.section not in ("home", "market"):  # those pages already show the indices
    with sb_market:
        _sq, _ = get_quotes({k: INDICES[k] for k in ("NIFTY 50", "NIFTY BANK")})
        if not _sq.empty:
            st.markdown(
                '<div class="sb-mkt">' + "".join(
                    f'<div><span>{lab}</span><span>{row["last"]:,.0f} {_pct_span(row["pct"])}</span></div>' for lab, row in _sq.iterrows()
                ) + "</div>",
                unsafe_allow_html=True,
            )
with sb_footer:
    st.markdown(
        f'<div class="sb-foot"><div>Data: {data_note}</div><div>Prices to {prices_all.index[-1]:%d %b %Y}</div>'
        f'<div>Student project, not investment advice</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# LIVE MARKET WATCHLIST COMMAND BAR (Static Responsive Grid — No Horizontal Scrolling)
# ---------------------------------------------------------------------------
def sec_title(text: str) -> str:
    return f'<div class="sec-title" role="heading" aria-level="2">{text}</div>'


def status_html(src: str) -> str:
    is_open, now = market_status()
    return (
        f'<div class="status {"open" if is_open else ""}"><i></i>NSE {"open" if is_open else "closed"}, {now:%d %b %H:%M} IST'
        f'{"" if src == "live" else ". Live prices unavailable, showing last saved close"}</div>'
    )


def strip_html(q: pd.DataFrame) -> str:
    return '<div class="strip">' + "".join(
        f'<div><div class="n">{lab}</div><div class="v">{"" if lab in INDICES else "₹"}{row["last"]:,.2f}</div>{_pct_span(row["pct"])}</div>'
        for lab, row in q.iterrows()
    ) + "</div>"


@st.fragment(run_every=60)
def live_market_bar():
    q, src = get_quotes({**INDICES, **{b: ticker_of(b) for b in BANKS}})
    st.markdown(status_html(src) + (strip_html(q) if not q.empty else ""), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE CHROME
# ---------------------------------------------------------------------------


def page_header(sec: str, vk: str | None):
    if vk is None:
        title, desc = SECTIONS[sec][1:]
    else:
        title, desc = next((l, d) for k, l, d in VIEWS[sec] if k == vk)
    st.markdown(
        f'<div class="ph"><div><div class="ph-t" role="heading" aria-level="1">{title}</div><div class="ph-d">{desc}</div></div>'
        f'<div class="ph-m">{prices.index.min():%d %b %Y} to {prices.index.max():%d %b %Y}, {len(prices):,} trading days</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def weave_svg(px_: pd.DataFrame, colors: tuple, w: int = 1200, h: int = 340, strands: int = 10, n: int = 190) -> str:
    """Guilloche band per bank, drawn from real prices: centre line = log growth, band width = rolling volatility."""
    growth = np.log(px_ / px_.iloc[0]).rolling(5, min_periods=1).mean()
    vol = px_.pct_change().rolling(21, min_periods=5).std().bfill().fillna(0)
    idx = np.linspace(0, len(px_) - 1, min(n, len(px_))).astype(int)
    G, V = growth.to_numpy(float)[idx], vol.to_numpy(float)[idx]
    lo, hi = np.nanmin(G), np.nanmax(G)
    vmax = np.nanquantile(V, 0.95) or 1.0
    x = np.linspace(0, w, len(idx))
    out = []
    for i, col in enumerate(colors):
        mid = h - 46 - (G[:, i] - lo) / ((hi - lo) or 1) * (h - 92)
        amp = 5 + 34 * np.clip(V[:, i] / vmax, 0, 1.15)
        groups = [""] * 5
        for k in range(strands):
            y = mid + amp * np.sin(2 * np.pi * (6 + 1.5 * i) * x / w + 2 * np.pi * k / strands)
            groups[k % 5] += "M" + "L".join(f"{a:.0f} {b:.1f}" for a, b in zip(x, y))
        out += [f'<path class="g{j}" d="{d}" stroke="{col}" vector-effect="non-scaling-stroke"/>' for j, d in enumerate(groups)]
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="Price growth and volatility of each bank">{"".join(out)}</svg>'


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


def sparkline(s: pd.Series, up: bool, w: int = 240, h: int = 52) -> str:
    v = s.iloc[np.linspace(0, len(s) - 1, min(90, len(s))).astype(int)].to_numpy(dtype=float)
    lo, hi = v.min(), v.max()
    y = h - 4 - (v - lo) / (hi - lo if hi > lo else 1) * (h - 8)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(np.linspace(0, w, len(v)), y))
    return (
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none"><polyline points="{pts}" fill="none" '
        f'stroke="{GAIN if up else LOSS}" stroke-width="2" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def page_home():
    stats = c_stats(prices, rf)
    tr = stats["Total return"].sort_values(ascending=False)
    iq, src = get_quotes(INDICES)
    bq, _ = get_quotes({b: ticker_of(b) for b in BANKS})
    nm = lambda b: BANK_NAMES.get(b, b)
    cols_html = ""
    for i, b in enumerate(BANKS):
        r = float(stats.loc[b, "Total return"])
        today = f', {_pct_span(bq.loc[b, "pct"])} today' if b in bq.index else ""
        cols_html += (
            f'<div class="wv-bank" style="border-color:{COLORS_DARK[i % len(COLORS_DARK)]}"><div class="wv-n">{nm(b)}</div>'
            f'<div class="wv-r">{r:+.1%}</div><div class="wv-m">₹{prices[b].iloc[-1]:,.2f}{today}</div>'
            f'<div class="wv-m">{stats.loc[b, "Ann. volatility"]:.0%} volatility</div></div>'
        )
    verb = "gained" if tr.iloc[0] >= 0 else "held up best, down"
    span = "a year" if years == 1 else f"{years} years"
    st.markdown(
        f'<div class="weave"><h1>{nm(tr.index[0])} {verb} {abs(tr.iloc[0]):.0%} in {span}</h1>'
        f'<p class="weave-sub">Each ribbon is one bank. It climbs as the share price grows and widens when the price turns volatile.</p>'
        f'{weave_svg(prices, tuple(COLORS_DARK[i % len(COLORS_DARK)] for i in range(len(BANKS))))}'
        f'<div class="wv-banks">{cols_html}</div></div>',
        unsafe_allow_html=True,
    )
    if not iq.empty:
        st.markdown(sec_title("Market today") + status_html(src) + strip_html(iq), unsafe_allow_html=True)

    st.markdown(sec_title("What the analysis found"), unsafe_allow_html=True)
    po = c_portfolio(prices, rf, 1.0, 2000)
    w = po["weights"]["Max Sharpe"].clip(lower=0)
    held = w[w >= 0.01].sort_values(ascending=False)
    bar = '<div style="width:100%"><div class="bar">' + "".join(
        f'<div style="flex:{x:.4f};background:{color_map[b]}" title="{b} {x:.0%}"></div>' for b, x in held.items()
    ) + '</div><div class="keys">' + "".join(
        f'<span><span class="dot" style="background:{color_map[b]}"></span>{b} {x:.0%}</span>' for b, x in held.items()
    ) + "</div></div>"

    cm = an.daily_returns(prices).corr()
    avg = cm.values[np.triu_indices(len(BANKS), 1)].mean()
    short = lambda b: b if len(b) <= 7 else b[:6] + "…"
    head = "<span></span>" + "".join(f'<span title="{b}">{short(b)}</span>' for b in BANKS)
    gridcols = f"grid-template-columns:5.6em repeat({len(BANKS)},1fr)"
    cells = f'<div class="cells" style="{gridcols}">{head}' + "".join(
        (f'<span title="{a}">{short(a)}</span>' if b == BANKS[0] else "") + f'<div title="{a} and {b}" style="background:rgba(33,19,77,{0.08 + 0.92 * max(cm.loc[a, b], 0) ** 2:.2f});'
        f'color:{"#fff" if cm.loc[a, b] > 0.62 else INK}">{cm.loc[a, b]:.2f}</div>'
        for a in BANKS for b in BANKS
    ) + "</div>"

    piv = c_scoreboard(prices, st.session_state.p_cost, rf).pivot(index="Strategy", columns="Bank", values="Total return")
    strats = list(an.STRATEGY_DEFAULTS)
    beat = piv.loc[strats, BANKS].gt(piv.loc["Buy & Hold", BANKS], axis=1)
    wins, tests = int(beat.values.sum()), beat.size
    sname = {"SMA Crossover": "SMA", "RSI Mean Reversion": "RSI", "Bollinger Bands": "Bollinger"}
    grid = f'<div class="cells" style="{gridcols}">{head}' + "".join(
        (f'<span title="{s}">{sname.get(s, s)}</span>' if b == BANKS[0] else "") + f'<div title="{s} on {b}" style="background:{INK if beat.loc[s, b] else "#E4DFF0"};color:{"#fff" if beat.loc[s, b] else MUTED}">'
        f'{"beat" if beat.loc[s, b] else "–"}</div>'
        for s in strats for b in BANKS
    ) + "</div>"
    ms = po["perf"].loc["Max Sharpe"]
    top = held.index[0] if len(held) else BANKS[0]
    tiles = [
        ("portfolio", "Portfolio optimisation", bar,
         f"The best risk-adjusted mix puts {held.iloc[0] if len(held) else 0:.0%} in {top}, for a Sharpe ratio of {ms['Sharpe']:.2f}.", "Open portfolios"),
        ("ardl", "ARDL model", cells,
         f"The banks’ daily returns correlate {avg:.2f} on average. ARDL tests how much one bank’s moves explain another’s.", "Open ARDL model"),
        ("algo", "Algorithmic trading", grid,
         f"{wins} of {tests} strategy and bank pairs beat simply holding the share, after trading costs.", "Open trading"),
    ]
    for col, (sec_, title, art, text, btn) in zip(st.columns(3, gap="large"), tiles):
        with col.container(key=f"tile_{sec_}"):
            st.markdown(f'<div class="tile-t">{title}</div><div class="tile-v">{art}</div><div class="tile-d">{text}</div>', unsafe_allow_html=True)
            st.button(btn, key=f"home_{sec_}", on_click=nav, args=(sec_,), width="stretch", type="primary")

    st.markdown('<div style="height:16px"></div>' + sec_title("More to explore"), unsafe_allow_html=True)
    for col, sec_ in zip(st.columns(4), ("market", "research", "data", "compare")):
        col.button(SECTIONS[sec_][1], key=f"home_{sec_}", icon=NAV_ICONS[sec_], on_click=nav, args=(sec_,), width="stretch")


# ===========================================================================
# FOLDER LANDING PAGE
# ===========================================================================
def page_folder(sec: str):
    items = VIEWS[sec]
    for row in range(0, len(items), 3):
        for j, (col, (k, l, d)) in enumerate(zip(st.columns(3, gap="large"), items[row : row + 3])):
            num = f"{row + j + 1}. " if sec == "ardl" else ""  # only ARDL is a step-by-step workflow
            with col.container(key=f"sub_{sec}_{k}"):
                st.markdown(f'<div class="sub-t">{num}{l}</div><div class="sub-d">{d}</div>', unsafe_allow_html=True)
                st.button(f"Open {l if l.isupper() else l[0].lower() + l[1:]}" if not l.startswith(("Banks", "Beta")) else f"Open {l}",
                          key=f"card_{sec}_{k}", on_click=nav, args=(sec, k), width="stretch")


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
                        line=dict(color=INK, width=3, dash="dash"),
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
                f"₹1 lakh split equally across the banks at the start would be worth about "
                f"<b>{inr(1e5 * (1 + tr.mean()))}</b> now.",
                f"The gap between best and worst is <b>{(tr.iloc[0] - tr.iloc[-1]) * 100:.0f} percentage points</b> — "
                f"even within PSU banks, stock selection matters.",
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
            color_continuous_scale=SEQ,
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
                    "high: these PSU banks tend to move together."
                    if avg > 0.6
                    else "moderate: there is some diversification benefit."
                    if avg > 0.3
                    else "low: good diversification."
                ),
                f"Most similar pair: <b>{pairs.idxmax()[0]} & {pairs.idxmax()[1]}</b> ({pairs.max():.2f}); "
                f"least similar: <b>{pairs.idxmin()[0]} & {pairs.idxmin()[1]}</b> ({pairs.min():.2f}).",
                "PSU banks share common drivers — RBI rate decisions, government recapitalisation and disinvestment news, "
                "and flows into the Nifty PSU Bank index — which keeps correlations high.",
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
        n_rows = -(-len(BANKS) // 2)
        fig = make_subplots(rows=n_rows, cols=2, shared_yaxes=True, shared_xaxes=True, subplot_titles=BANKS, vertical_spacing=0.12, horizontal_spacing=0.04)
        for i, b in enumerate(BANKS):
            r_, g_, b_ = (int(color_map[b][k : k + 2], 16) for k in (1, 3, 5))
            fig.add_trace(
                go.Scatter(x=dd.index, y=dd[b], name=b, mode="lines", fill="tozeroy", showlegend=False,
                           fillcolor=f"rgba({r_},{g_},{b_},0.18)", line=dict(color=color_map[b], width=1.8)),
                i // 2 + 1, i % 2 + 1,
            )
        fig.update_yaxes(tickformat=".0%")
        chart(fig, 250 * n_rows, zoom=False)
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
def page_portfolio(v: str):
    with st.expander("Portfolio settings"):
        c1, c2 = st.columns(2)
        c1.slider(
            "Maximum weight per bank",
            round(1 / len(BANKS), 2),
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
                    colorscale=[[0, "#CFC6E6"], [1, INK]],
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
                    line=dict(color=INK, width=3),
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
            ("Each dot", f"One possible way to split your money across the banks. We tried {len(sims):,} random splits."),
            ("Left → right", "Risk (annual volatility): how much the portfolio's value swings in a year. Further right = a bumpier ride."),
            ("Bottom → top", "Expected return per year, based on the past."),
            ("Dot colour", "The Sharpe ratio of that split: return earned per unit of risk. Darker = a better deal."),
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
                f"<b>Equal split, {1 / len(BANKS):.0%} each (●)</b>: Sharpe <b>{ew['Sharpe']:.2f}</b> vs {ms['Sharpe']:.2f}.",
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
                    textfont=dict(color="#ffffff", size=13, family=FONT),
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
                font=dict(size=15, color=INK, family=FONT),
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
            '<div class="sec-title">Build your own portfolio</div>'
            '<div class="sec-note">Give each bank a percentage. When the total reaches 100%, '
            'your portfolio is scored with the same inputs as the optimiser.</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="custom_w"):
            ccols = st.columns(len(BANKS))
            custom = np.array(
                [c.number_input(f"{b} (%)", 0.0, 100.0, step=1.0, key=f"p_cw_{b}") for c, b in zip(ccols, BANKS)],
                dtype=float,
            )
        total = float(custom.sum())
        scale = max(total, 100.0)
        segs = "".join(
            f'<div style="width:{x / scale * 100:.2f}%;background:{color_map[b]}" title="{b} {x:.0f}%"></div>'
            for b, x in zip(BANKS, custom)
        )
        ok = abs(total - 100.0) < 0.01
        status = (
            '<span class="alloc-ok">Ready ✓</span>'
            if ok
            else f'<span class="alloc-bad">{100 - total:+.0f}% to {"add" if total < 100 else "remove"}</span>'
        )
        st.markdown(
            f'<div class="alloc"><div class="alloc-bar">{segs}</div><div class="alloc-txt">'
            f'<span>Total allocated <b>{total:.0f}%</b></span>{status}</div></div>',
            unsafe_allow_html=True,
        )
        if ok:
            w = custom / 100.0
            mu = po["mu"].reindex(BANKS).to_numpy(dtype=float)
            cov = po["cov"].loc[BANKS, BANKS].to_numpy(dtype=float)
            ret, vol = float(w @ mu), float(np.sqrt(max(0.0, w @ cov @ w)))
            shp = (ret - rf) / vol if vol > 0 else np.nan
            st.markdown(
                '<div class="pf-grid">'
                + pf_card("Your portfolio", ret, vol, shp, "Your weights")
                + pf_card("Max Sharpe", ms["Exp. return"], ms["Volatility"], ms["Sharpe"], "Optimiser's best, for comparison")
                + "<div></div></div>",
                unsafe_allow_html=True,
            )
        wms = W["Max Sharpe"].sort_values(ascending=False)
        held = [b for b in BANKS if W.loc[b, "Max Sharpe"] >= 0.01]
        zero = [b for b in BANKS if W.loc[b, "Max Sharpe"] < 0.01]
        mvw = W["Min Variance"].sort_values(ascending=False)
        lakh = lambda w_: ", ".join(f"<b>{b}</b> {inr(1e5 * x)}" for b, x in w_.items() if x >= 0.005)
        if len(held) == 1:
            ms_line = (
                f"<b>Max Sharpe puts all its money in {held[0]}.</b> Set a cap such as 40% under "
                f"Portfolio settings, Maximum weight per bank, to force diversification."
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
            color_discrete_sequence=[INK, BASE],
        )
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title="")
        chart(fig, 380)
        insight(
            "Which portfolio wins?",
            [
                f"<b>{perf['Sharpe'].idxmax()}</b> earns the most return per unit of risk, with a Sharpe ratio of {perf['Sharpe'].max():.2f}. Equal Weight manages {ew['Sharpe']:.2f}.",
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
            color_discrete_map={"Max Sharpe": INK, "Min Variance": BASE, "Equal Weight": BASE, "NIFTY 50": "#6B7280"},
        )
        for n_, d_ in (("Equal Weight", "dot"), ("NIFTY 50", "dash")):
            fig.update_traces(line_dash=d_, selector=dict(name=n_))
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
        if abs(custom_w.sum() - 100) < 0.01:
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
        wts = custom_w / 100 if name == "Your portfolio" else W[name].reindex(BANKS).to_numpy(dtype=float)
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
                x=x0, y=band("p5"), fill="tonexty", fillcolor="rgba(33, 19, 77, 0.14)",
                line=dict(width=0), name="90% range (5th–95th)",
            )
        )
        fig.add_trace(go.Scatter(x=x0, y=band("p75"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=x0, y=band("p25"), fill="tonexty", fillcolor="rgba(33, 19, 77, 0.28)",
                line=dict(width=0), name="50% range (25th–75th)",
            )
        )
        fig.add_trace(go.Scatter(x=x0, y=band("p50"), name="Median path", line=dict(color=INK, width=3)))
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
            ("Bad case (5%)", inr(p5), f"{p5 / amt - 1:+.1%}, 1 in 20 chance of worse", "neg" if p5 < amt else "pos", False),
            ("Good case (95%)", inr(p95), f"{p95 / amt - 1:+.1%}, 1 in 20 chance of better", "pos", False),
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
                go.Histogram(x=fc_res["terminal"] * amt, nbinsx=60, marker_color=BASE, name="Simulated end values")
            )
            hf.add_vline(x=p5, line_dash="dash", line_color=LOSS, annotation_text="Bad case", annotation_position="top left")
            hf.add_vline(x=amt, line_dash="dot", line_color="#64748b", annotation_text="Invested", annotation_position="bottom right")
            hf.add_vline(x=med, line_dash="solid", line_color=INK, annotation_text="Median", annotation_position="top right")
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
            st.markdown(f'<div class="panel">{rows}</div>', unsafe_allow_html=True)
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
    with st.expander("ARDL settings", expanded=(v == "model")):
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
            n_px = int((adf.loc[[i for i in adf.index if i.endswith("log price")], "p-value"] >= 0.05).sum())
            n_rt = int((adf.loc[[i for i in adf.index if i.endswith("log return")], "p-value"] < 0.05).sum())
            k_px, k_rt = len(levels.columns), len(returns.columns)
            if n_rt < k_rt:
                concl = (
                    f"{k_rt - n_rt} return series did not test as stationary, so an I(2) variable cannot be ruled out. "
                    "ARDL needs every variable to be I(0) or I(1); try the 5-year window before relying on it."
                )
            elif n_px == 0:
                concl = "Every log price already tests as stationary, I(0). ARDL still applies, though ordinary regression would too."
            elif n_px == k_px:
                concl = "Prices are I(1) and returns, their first differences, are stationary. Nothing is I(2), so ARDL and the bounds test can be used."
            else:
                concl = "Prices are a mix of I(0) and I(1), and their first differences are stationary. Nothing is I(2), which is the case ARDL is built for."
            insight(
                "",
                [
                    f"<b>{n_px} of {k_px}</b> log-price series are non-stationary; <b>{n_rt} of {k_rt}</b> return series are stationary.",
                    concl,
                ],
                "The ADF null hypothesis is that a series has a unit root. A p-value below 0.05 rejects it, so the series is stationary.",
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
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Actual"], name="Actual", line=dict(color=BASE)))
                fig.add_trace(go.Scatter(x=fit.index, y=fit["Fitted"], name="Fitted (ARDL)", line=dict(color=INK)))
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
                    "The closer the dark line tracks the lighter one, the better the in-sample fit.",
                )

            elif v == "diag":
                d = out["diag"]
                show = d.copy()
                show["Value"] = [f"{int(x):,}" if t == "Observations" else f"{x:,.4f}" for t, x in d["Value"].items()]
                c1, c2 = st.columns([2, 3])
                c1.dataframe(show, width="stretch")
                fig = px.histogram(out["fit"], x="Residual", nbins=50, title="Residual distribution", color_discrete_sequence=[INK])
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
    with st.expander("Strategy settings", expanded=(v == "signals")):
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
        fig.add_trace(go.Scatter(x=price.index, y=price, name=bank, line=dict(color=INK)), 1, 1)
        if strat in ("SMA Crossover", "Bollinger Bands"):
            for c in ind.columns:
                fig.add_trace(
                    go.Scatter(
                        x=ind.index,
                        y=ind[c],
                        name=c,
                        line=dict(width=1.4, dash="dot" if strat == "Bollinger Bands" and c != "Middle" else None),
                    ),
                    1,
                    1,
                )
        ch = pos.diff().fillna(pos)
        buys, sells = price[ch > 0], price[ch < 0]
        fig.add_trace(
            go.Scatter(x=buys.index, y=buys, mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=13, color=GAIN)),
            1,
            1,
        )
        fig.add_trace(
            go.Scatter(x=sells.index, y=sells, mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=13, color=LOSS)),
            1,
            1,
        )
        if strat == "MACD":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color=INK)), 2, 1)
            fig.add_trace(go.Scatter(x=ind.index, y=ind["Signal"], name="Signal", line=dict(color="#C27400")), 2, 1)
        elif strat == "RSI Mean Reversion":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI", line=dict(color=BASE)), 2, 1)
            fig.add_hline(y=params["lower"], line_dash="dash", line_color="green", row=2, col=1)
            fig.add_hline(y=params["upper"], line_dash="dash", line_color="red", row=2, col=1)
        fig.update_layout(title=f"{bank}: price and {strat} signals", hovermode="x unified", legend=dict(orientation="h", y=-0.12))
        chart(fig, 580 if has_sub else 480)
        insight(
            "What the strategy did",
            [
                f"{tag} returned <b>{s_tr:+.1%}</b> over {len(trades)} trades. Buying and holding returned <b>{b_tr:+.1%}</b>.",
                f"The rule: {RULES[strat]}",
            ],
            "▲ green = buy signal, ▼ red = sell signal.",
        )

    elif v == "equity":
        eq = pd.DataFrame({"Strategy": capital * bt["equity"], "Buy & Hold": capital * bt["bh"]})
        if "NIFTY 50" in BENCH_OPTS:
            n50 = bench["NIFTY 50"].reindex(eq.index).ffill()
            eq["NIFTY 50"] = capital * n50 / n50.dropna().iloc[0]
        fig = px.line(eq, title=f"Growth of {inr(capital)}", labels={"value": "₹", "variable": ""}, color_discrete_sequence=[INK, BASE, "#6B7280"])
        fig.update_traces(line_dash="dash", selector=dict(name="NIFTY 50"))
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
        fig = px.line(ddf, title="Fall from the previous peak", labels={"value": "Drawdown", "variable": ""}, color_discrete_sequence=[INK, BASE])
        fig.update_traces(fill="tozeroy", fillcolor="rgba(33, 19, 77, 0.12)", selector=dict(name="Strategy"))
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
        st.dataframe(disp, width="stretch")
        better = mt.loc["Sharpe", "Strategy"] > mt.loc["Sharpe", "Buy & Hold"]
        insight(
            "",
            [
                f"{tag} {'beat' if s_tr > b_tr else 'trailed'} buy-and-hold by <b>{abs(s_tr - b_tr) * 100:.1f} percentage points</b>.",
                f"Its risk-adjusted return was {'better' if better else 'no better'}: Sharpe {mt.loc['Sharpe', 'Strategy']:.2f} against {mt.loc['Sharpe', 'Buy & Hold']:.2f}.",
            ],
            "pp means percentage points. B&H is buy-and-hold: buying on day one and never selling.",
        )

    elif v == "trades":
        if len(trades):
            st.dataframe(style(trades, pct_cols=["Return"], money_cols=["Entry ₹", "Exit ₹"]), width="stretch", height=380)
            st.download_button(
                "Download trade log",
                trades.to_csv(index=False).encode(),
                f"trades_{bank}_{strat.replace(' ', '_')}.csv",
                "text/csv",
                icon=":material/download:",
            )
            tr_ = trades["Return"].dropna()
            if len(tr_):
                insight(
                    "",
                    [
                        f"<b>{int((tr_ > 0).sum())} of {len(tr_)}</b> trades made money, averaging {tr_.mean():+.1%} each.",
                        f"Best trade {tr_.max():+.1%}, worst {tr_.min():+.1%}.",
                    ],
                )
        else:
            st.info("These settings triggered no trades. Try shorter averages or looser thresholds in Strategy settings.")

    elif v == "scoreboard":
        sb = c_scoreboard(prices, cost, rf)
        metric = st.radio("Compare by", ["Total return", "Sharpe", "Max drawdown", "CAGR"], key="p_sb_metric", horizontal=True)
        piv = sb.pivot(index="Strategy", columns="Bank", values=metric).reindex(["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
        st.dataframe(shade(piv, "{:.2f}" if metric == "Sharpe" else "{:.1%}"), width="stretch")
        strat_rows = piv.drop(index="Buy & Hold")
        beats = strat_rows.gt(piv.loc["Buy & Hold"], axis=1)
        top_ = strat_rows.stack().idxmax()
        insight(
            "",
            [
                f"<b>{int(beats.values.sum())} of {beats.size}</b> strategy and bank pairs beat buy-and-hold on {metric.lower() if metric != 'CAGR' else metric}.",
                f"Best pair: <b>{top_[0]} on {top_[1]}</b>. Most reliable strategy: <b>{beats.sum(axis=1).idxmax()}</b>, ahead on {int(beats.sum(axis=1).max())} of {len(BANKS)} banks.",
            ],
            "Green is positive and purple is negative. These are past results on one window, so a winner here may not repeat.",
        )

    elif v == "heatmap":
        grid = c_grid(price, cost, rf, years)
        fig = px.imshow(
            grid.astype(float),
            text_auto=".2f",
            color_continuous_scale=SEQ,
            aspect="auto",
            title=f"{bank}: Sharpe ratio for each SMA pair",
            labels=dict(color="Sharpe"),
        )
        chart(fig, 500)
        flat = grid.astype(float).stack().dropna()
        if len(flat):
            pair = sorted(int(x) for x in flat.idxmax())
            insight(
                "",
                [
                    f"The best pair is a <b>{pair[0]}-day and {pair[1]}-day</b> average, with a Sharpe ratio of {flat.max():.2f}.",
                    f"The typical pair scored {flat.median():.2f}, and {(flat > 0).mean():.0%} of pairs were above zero.",
                ],
                "A dark patch of neighbouring cells suggests a robust setting. One dark cell on its own is probably luck.",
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
            color_discrete_sequence=[INK, BASE],
        )
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        k1, k5 = list(data_by_period)
        gap = cg[k1] - cg[k5]
        insight(
            "",
            [
                f"<b>{int((gap > 0).sum())} of {len(cg)}</b> banks grew faster in the last year than their five-year average.",
                f"Biggest change: <b>{gap.abs().idxmax()}</b>, at {cg.loc[gap.abs().idxmax(), k1]:+.1%} over one year against {cg.loc[gap.abs().idxmax(), k5]:+.1%} a year over five.",
            ],
            "CAGR is compounded growth per year, which makes the two windows comparable.",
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
            color_discrete_sequence=[INK, BASE],
        )
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, 400)
        k1, k5 = list(data_by_period)
        shift = (ms[k1] - ms[k5]).abs()
        insight(
            "",
            [
                f"<b>{shift.sum() / 2:.0%}</b> of the Max Sharpe portfolio would change hands between the two windows.",
                f"Largest shift: <b>{shift.idxmax()}</b>, {ms.loc[shift.idxmax(), k5]:.0%} on five years of data and {ms.loc[shift.idxmax(), k1]:.0%} on one.",
            ],
            "Weights that swing a lot mean the optimiser is reacting to recent returns, so treat them with care.",
        )

    elif v == "ardl":
        rows = []
        with st.spinner("Fitting ARDL for every bank in both windows…"):
            for dep_b in BANKS:
                ex = tuple(b for b in BANKS if b != dep_b)
                for k, df in data_by_period.items():
                    try:
                        o = c_ardl(an.log_returns(df) * 100, dep_b, ex, 3, 3, "aic")
                        nsig = int(((o["coefs"]["p-value"] < 0.05) & (o["coefs"].index != "const")).sum())
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": str(o["order"]), "R²": o["r2"], "AIC": o["aic"], "Significant terms": nsig})
                    except Exception as e:
                        rows.append({"Dependent": dep_b, "Window": k, "ARDL order": f"error: {e}"})
        ac = pd.DataFrame(rows)
        st.dataframe(style(ac.set_index(["Dependent", "Window"]), num_cols=["R²", "AIC"]), width="stretch")
        if "R²" in ac and ac["R²"].notna().any():
            best = ac.loc[ac["R²"].idxmax()]
            means = ac.groupby("Window", sort=False)["R²"].mean()
            insight(
                "",
                [
                    f"<b>{best['Dependent']}</b> is best explained by the others: R² of {best['R²']:.0%} in the {best['Window'].lower()} window.",
                    "Average R²: " + ", ".join(f"{k} {x:.0%}" for k, x in means.items()) + ".",
                ],
                "Compare R² across windows, not AIC: AIC depends on the number of observations.",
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
            col.dataframe(shade(t, "{:.1%}"), width="stretch")
        wins = {k: int(t.drop(index="Buy & Hold").gt(t.loc["Buy & Hold"], axis=1).values.sum()) for k, t in tables.items()}
        n_ = len(an.STRATEGY_DEFAULTS) * len(BANKS)
        insight(
            "",
            ["Strategies that beat buy-and-hold: " + ", ".join(f"<b>{x} of {n_}</b> over {k.lower()}" for k, x in wins.items()) + "."],
            "Total return after a 15 bps cost per trade. Green is positive and purple is negative.",
        )


# ===========================================================================
# MARKET & NIFTY
# ===========================================================================
def quote_card(lab: str, name: str, row, spark: pd.Series | None, money: bool = True) -> str:
    up = row["pct"] >= 0
    rng = ""
    if np.isfinite(row.get("high", np.nan)) and np.isfinite(row.get("low", np.nan)) and row["high"] > row["low"]:
        pos = min(max((row["last"] - row["low"]) / (row["high"] - row["low"]) * 100, 0), 100)
        rng = (
            f'<div class="mk-range" title="Today’s low to high"><span>{row["low"]:,.1f}</span><div class="mk-rbar">'
            f'<i style="left:{pos:.0f}%"></i></div><span>{row["high"]:,.1f}</span></div>'
        )
    sp = sparkline(spark.dropna(), up) if spark is not None and spark.dropna().shape[0] > 3 else ""
    return (
        f'<div class="tick"><div class="tick-sym">{lab}</div><div class="tick-name">{name}</div>'
        f'<div class="tick-px">{"₹" if money else ""}{row["last"]:,.2f}</div>{_pct_span(row["pct"])} '
        f'<span class="tick-name">({row["chg"]:+,.2f})</span>{sp}{rng}</div>'
    )


def page_market(v: str):
    if v == "live":
        st.markdown(
            '<div class="sec-note">NSE trades 9:15 am to 3:30 pm IST, Monday to Friday. Prices refresh every minute.</div>',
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
                st.markdown(sec_title("Indices"), unsafe_allow_html=True)
                cols = st.columns(len(iq), gap="medium")
                for c, (lab, row) in zip(cols, iq.iterrows()):
                    c.markdown(quote_card(lab, "NSE index", row, spark_for(lab), money=False), unsafe_allow_html=True)
            if not bq.empty:
                st.markdown(sec_title("Your banks today"), unsafe_allow_html=True)
                cols = st.columns(len(bq), gap="medium")
                for c, (lab, row) in zip(cols, bq.iterrows()):
                    c.markdown(quote_card(lab, BANK_NAMES.get(lab, ""), row, spark_for(lab)), unsafe_allow_html=True)

        live_board()

        st.markdown(sec_title("How the whole sector moved"), unsafe_allow_html=True)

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
                color_continuous_scale=["#b91c1c", "#fca5a5", "#f1f5f9", "#86efac", "#15803d"],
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
            st.warning("NIFTY data isn't available right now. Try again in a few minutes.")
            return
        bname = st.radio("Compare with", BENCH_OPTS, key="p_bench", horizontal=True)
        b = bench[bname].dropna()
        common = prices.index.intersection(b.index)
        P, B = prices.loc[common], b.loc[common]

        if v == "vs_nifty":
            rb, bb = P / P.iloc[0] * 100, B / B.iloc[0] * 100
            fig = go.Figure()
            for c in BANKS:
                fig.add_trace(go.Scatter(x=rb.index, y=rb[c], name=c, mode="lines", line=dict(color=color_map[c], width=2)))
            fig.add_trace(go.Scatter(x=bb.index, y=bb, name=bname, mode="lines", line=dict(color=INK, width=3, dash="dash")))
            fig.update_layout(title=f"Growth of 100 against {bname}", hovermode="x unified")
            chart(fig, 460)
            end, bend = rb.iloc[-1].sort_values(ascending=False), float(bb.iloc[-1])
            insight("", [
                f"<b>{int((end > bend).sum())} of {len(BANKS)}</b> banks beat {bname}, which returned {bend / 100 - 1:+.1%}.",
                f"<b>{end.index[0]}</b> finished {end.iloc[0] - bend:+.0f} points against the index; <b>{end.index[-1]}</b> finished {end.iloc[-1] - bend:+.0f}.",
            ], f"Every line starts at 100. A bank above the dashed line has outgrown {bname}.")
        else:
            br, mr = P.pct_change().dropna(), B.pct_change().dropna()
            bt = an.beta_table(br, mr, rf)
            st.dataframe(
                bt.style.format({
                    "Beta": "{:.2f}", "Alpha (ann.)": "{:+.1%}", "Correlation": "{:.2f}", "R²": "{:.2f}", "Tracking error": "{:.1%}",
                    "Information ratio": "{:.2f}", "Upside capture": "{:.0%}", "Downside capture": "{:.0%}",
                }),
                width="stretch",
            )
            st.selectbox("Bank to plot", BANKS, key="p_beta_bank")
            bk = st.session_state.p_beta_bank
            pair = pd.concat({"m": mr, "b": br[bk]}, axis=1).dropna()
            slope, icpt = np.polyfit(pair["m"], pair["b"], 1)
            xs = np.array([pair["m"].min(), pair["m"].max()])
            fig = go.Figure(go.Scatter(x=pair["m"], y=pair["b"], mode="markers", name="One trading day", marker=dict(size=6, color=color_map[bk], opacity=0.45)))
            fig.add_trace(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", name=f"Slope (beta) {slope:.2f}", line=dict(color=INK, width=3)))
            fig.update_layout(title=f"{bk} daily return against {bname}", xaxis_title=bname, yaxis_title=bk, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            chart(fig, 420, zoom=False)
            hb, lb = bt["Beta"].idxmax(), bt["Beta"].idxmin()
            insight("", [
                f"<b>{hb}</b> reacts most to {bname}: a 1% index move has gone with a {bt.loc[hb, 'Beta']:.2f}% move in the share.",
                f"<b>{lb}</b> reacts least, with a beta of {bt.loc[lb, 'Beta']:.2f}." if hb != lb else "",
                f"Highest alpha: <b>{bt['Alpha (ann.)'].idxmax()}</b> at {bt['Alpha (ann.)'].max():+.1%} a year.",
            ], "Beta above 1 means bigger swings than the index. Alpha is the return left over after allowing for that market risk.")

    elif v == "returns":
        data = prices_all.copy()
        if "NIFTY 50" in BENCH_OPTS:
            data["NIFTY 50"] = bench_all["NIFTY 50"]
        t1, t2, t3 = st.tabs(["Calendar years", "Your own period", "Rolling returns"])
        with t1:
            cal = an.calendar_returns(data)
            yr_num = [int(str(i).rstrip("*")) for i in cal.index]
            if len(_years) > 1:
                st.select_slider("Years to show", options=_years, key="p_years")
            y0, y1 = st.session_state.p_years
            sel = cal[[y0 <= y <= y1 for y in yr_num]]
            fig = px.imshow(sel.T * 100, text_auto=".1f", aspect="auto", color_continuous_scale="PRGn", color_continuous_midpoint=0, title="Calendar-year returns (%)")
            fig.update_xaxes(type="category")
            chart(fig, 360)
            flat = sel[[c for c in sel.columns if c in BANKS]].stack().dropna()
            if len(flat):
                (yb, bb_), (yw, bw) = flat.idxmax(), flat.idxmin()
                insight("", [
                    f"The best bank-year was <b>{bb_} in {str(yb).rstrip('*')}</b> ({flat.max():+.1%}); the worst was <b>{bw} in {str(yw).rstrip('*')}</b> ({flat.min():+.1%}).",
                ], "Green is a gain and purple is a loss. A year marked * covers only part of the calendar year.")
        with t2:
            st.date_input("From and to", key="p_dates", min_value=_d0, max_value=_d1)
            d = st.session_state.p_dates
            if isinstance(d, (tuple, list)) and len(d) == 2 and d[0] < d[1]:
                s = data.loc[str(d[0]) : str(d[1])].ffill().bfill()
                if len(s) > 1:
                    total = s.iloc[-1] / s.iloc[0] - 1
                    yrs = (s.index[-1] - s.index[0]).days / 365.25
                    t = pd.DataFrame({"Total return": total})
                    if yrs >= 1:
                        t["Per year (CAGR)"] = (1 + total) ** (1 / yrs) - 1
                    t["₹1 lakh became"] = [inr(1e5 * (1 + x)) for x in total]
                    st.dataframe(style(t.sort_values("Total return", ascending=False), pct_cols=["Total return", "Per year (CAGR)"]), width="stretch")
                else:
                    st.info("That period has fewer than two trading days. Pick a longer one.")
            else:
                st.info("Pick an end date to see returns for the period.")
        with t3:
            ROLL = {"3 months": 63, "6 months": 126, "1 year": 252}
            st.radio("Holding period", list(ROLL), key="p_roll", horizontal=True)
            roll = data.pct_change(ROLL[st.session_state.p_roll], fill_method=None).dropna(how="all")
            if roll.empty:
                st.info("There isn't enough history for that holding period. Choose a shorter one.")
            else:
                fig = go.Figure()
                for c in roll.columns:
                    fig.add_trace(go.Scatter(x=roll.index, y=roll[c], name=c, mode="lines", line=dict(color=color_map.get(c, INK), width=2, dash=None if c in color_map else "dash")))
                fig.add_hline(y=0, line_color="#A79FC0")
                fig.update_layout(title=f"Return over the previous {st.session_state.p_roll}", yaxis_tickformat=".0%", hovermode="x unified")
                chart(fig, 440)
                loss = (roll[BANKS] < 0).mean()
                st.markdown(
                    f'<div class="how"><b>How to read it.</b> Each point is what you would have made by buying {st.session_state.p_roll} earlier. '
                    "Share of dates showing a loss: " + ", ".join(f"{b_} {x:.0%}" for b_, x in loss.items()) + ".</div>",
                    unsafe_allow_html=True,
                )

    elif v == "explorer":
        PER = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}
        c1, c2, c3 = st.columns([3, 1, 1])
        if len(st.session_state.p_exp_banks) > 6:
            st.session_state.p_exp_banks = st.session_state.p_exp_banks[:6]
        c1.multiselect("Banks to compare (up to 6)", list(BANK_UNIVERSE), key="p_exp_banks", max_selections=6)
        c2.selectbox("Benchmark", list(INDICES), key="p_exp_bench")
        c3.selectbox("Period", list(PER), key="p_exp_per")
        names = st.session_state.p_exp_banks
        if not names:
            st.info("Pick at least one bank.")
            return
        ben = st.session_state.p_exp_bench
        bsym = INDICES[ben]
        syms = tuple(BANK_UNIVERSE[n] for n in names) + (bsym,)
        period_txt = f"the last {st.session_state.p_exp_per}"
        try:
            cl = fetch_closes(syms, PER[st.session_state.p_exp_per])
        except Exception:
            cl = pd.DataFrame({s.replace(".NS", ""): prices_all[s.replace(".NS", "")] for s in syms if s.replace(".NS", "") in prices_all.columns})
            period_txt = "the saved history"
            st.caption("Live prices are unavailable, so this shows only the banks in your saved data.")
        if cl.empty:
            st.warning("None of these banks are in the saved data. Try again when Yahoo Finance is reachable.")
            return
        cl = cl.rename(columns=lambda c: ben if c == bsym else c.replace(".NS", ""))
        cl = cl.dropna()  # start every line on the first day all of them traded
        if cl.empty:
            st.warning("These shares have no trading days in common. Choose a shorter period.")
            return
        reb = cl / cl.iloc[0] * 100
        spare = [c for c in COLORS if c not in {color_map[b] for b in reb.columns if b in color_map}]
        fig = go.Figure()
        for c in reb.columns:
            col = INK if c == ben else color_map[c] if c in color_map else spare.pop(0) if spare else MUTED
            fig.add_trace(go.Scatter(x=reb.index, y=reb[c], name=c, mode="lines", line=dict(color=col, width=3 if c == ben else 2, dash="dash" if c == ben else None)))
        fig.update_layout(title=f"Growth of 100 over {period_txt}", hovermode="x unified")
        chart(fig, 470)
        end = reb.iloc[-1].drop(ben, errors="ignore").sort_values(ascending=False)
        lead = f"<b>{end.index[0]}</b> grew most over {period_txt}, turning 100 into {end.iloc[0]:,.0f}."
        insight("", [lead, f"{ben} turned 100 into {reb[ben].iloc[-1]:,.0f}; {int((end > reb[ben].iloc[-1]).sum())} of {len(end)} banks beat it." if ben in reb else ""],
                f"All lines start at 100 on {reb.index[0]:%d %b %Y}, the first day every selection has a price.")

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
        weekly = st.session_state.p_cs_int == "Weekly"
        try:
            df = fetch_ohlc(INDICES.get(name, BANK_UNIVERSE.get(name)), PER[st.session_state.p_cs_per], "1wk" if weekly else "1d")
        except Exception:
            df = None
        if df is None or len(df) < 5:
            st.warning("Yahoo Finance isn't returning price candles right now. Try again in a few minutes.")
            return
        has_vol = float(df["Volume"].fillna(0).sum()) > 0
        fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24] if has_vol else [1.0])
        fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=name,
                                     increasing_line_color=GAIN, increasing_fillcolor="#ffffff", decreasing_line_color=LOSS, decreasing_fillcolor=LOSS), 1, 1)
        unit = "week" if weekly else "day"
        ma = {n: df["Close"].rolling(n).mean() for n in (20, 50)}
        for (n, s), col in zip(ma.items(), ("#C27400", INK)):
            if s.notna().any():
                fig.add_trace(go.Scatter(x=s.index, y=s, name=f"{n}-{unit} average", mode="lines", line=dict(color=col, width=2)), 1, 1)
        if has_vol:
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color="#A79FC0"), 2, 1)
            fig.update_yaxes(title_text="Volume", row=2, col=1)
        fig.update_xaxes(rangeslider_visible=False)
        if not weekly:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        fig.update_layout(title=f"{name}, {'weekly' if weekly else 'daily'} candles", legend=dict(orientation="h", y=-0.1))
        chart(fig, 600, zoom=False)
        last, m50 = float(df["Close"].iloc[-1]), ma[50].iloc[-1]
        insight("", [
            f"<b>{name}</b> closed at {last:,.2f}" + (f", <b>{abs(last / m50 - 1):.1%} {'above' if last >= m50 else 'below'}</b> its 50-{unit} average." if pd.notna(m50) else "."),
            f"Its range over the last {st.session_state.p_cs_per} was {df['Low'].min():,.2f} to {df['High'].max():,.2f}.",
        ], "Hollow green candles closed higher than they opened; solid red candles closed lower. Bars below show shares traded.")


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
    return "".join(
        f'<div class="mv-row"><div><b>{r["Bank"]}</b><small>₹{r["last"]:,.2f}, {r["Sector"]}</small></div>'
        + (f'<b>₹{r["Value (₹ cr)"]:,.0f} cr</b>' if kind == "active" else _pct_span(r["pct"]))
        + "</div>"
        for _, r in df.iterrows()
    )


# ---- price alerts ----------------------------------------------------------
ALERT_CONDS = ["Price rises above (₹)", "Price falls below (₹)", "Day move up by at least (%)", "Day move down by at least (%)"]


def alert_state(a: dict, row) -> tuple[bool, str]:
    """Is the alert met by this quote, and how far away is it?"""
    last, pct, v, i = float(row["last"]), float(row["pct"]) * 100, a["value"], ALERT_CONDS.index(a["cond"])
    if i == 0:
        return last >= v, f"₹{last:,.2f} now" + ("" if last >= v else f", needs {v / last - 1:+.1%}")
    if i == 1:
        return last <= v, f"₹{last:,.2f} now" + ("" if last <= v else f", needs {v / last - 1:+.1%}")
    if i == 2:
        return pct >= v, f"{pct:+.2f}% today, target +{v:g}%"
    return pct <= -v, f"{pct:+.2f}% today, target −{v:g}%"


def evaluate_alerts():
    """Check every alert against current quotes; toast once when one is first met."""
    alerts = st.session_state.alerts
    if not alerts:
        return pd.DataFrame(), "live"
    q, src = get_quotes({a["name"]: BANK_UNIVERSE[a["name"]] for a in alerts})
    if src == "live":
        for a in alerts:
            if a["triggered"] is None and a["name"] in q.index and alert_state(a, q.loc[a["name"]])[0]:
                a["triggered"] = f"{market_status()[1]:%d %b, %H:%M} IST"
                st.toast(f"{a['name']}: {a['cond']} {a['value']:g}", icon="🔔")
    return q, src


@st.fragment(run_every=60)
def alert_watch():
    evaluate_alerts()


def remove_alert(aid: str):
    st.session_state.alerts = [a for a in st.session_state.alerts if a["id"] != aid]


@st.fragment(run_every=60)
def alert_board():
    names = st.session_state.p_watch
    if names:
        q, src = get_quotes({n: BANK_UNIVERSE[n] for n in names})
        st.markdown(status_html(src) + (strip_html(q) if not q.empty else ""), unsafe_allow_html=True)
    q, src = evaluate_alerts()
    alerts = st.session_state.alerts
    st.markdown(sec_title("Your alerts"), unsafe_allow_html=True)
    if not alerts:
        st.info("No alerts yet. Pick a bank, a condition and a value above, then choose Add alert.")
    for a in alerts:
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        dist = alert_state(a, q.loc[a["name"]])[1] if a["name"] in q.index else "No price available right now"
        state = f'<span class="up">Reached {a["triggered"]}</span>' if a["triggered"] else "Waiting"
        c1.markdown(f'<div class="al"><b>{a["name"]}</b>: {a["cond"]} {a["value"]:g}<small>{state}. {dist}</small></div>', unsafe_allow_html=True)
        c2.button("Remove", key=f"rm_{a['id']}", on_click=remove_alert, args=(a["id"],), width="stretch")


def _num(x, fmt="{:,.2f}") -> str:
    return fmt.format(x) if isinstance(x, (int, float, np.floating)) and np.isfinite(x) else "–"


def _statement(df, wanted) -> pd.DataFrame:
    """Selected rows of a Yahoo statement, in ₹ crore, newest year first."""
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame()
    t = df.loc[[r for r in wanted if r in df.index]].apply(pd.to_numeric, errors="coerce") / 1e7
    t.columns = [f"{pd.Timestamp(c):%b %Y}" for c in t.columns]
    return t.dropna(axis=1, how="all")


def _dates(x) -> str:
    xs = x if isinstance(x, (list, tuple)) else [x]
    out = [f"{pd.Timestamp(d):%d %b %Y}" for d in xs if d is not None and not pd.isna(d)]
    return " to ".join(out)


def page_research(v: str):
    if v == "movers":
        uq, src = _universe_quotes()
        if uq.empty:
            st.warning("Market movers need live data from Yahoo Finance. Try again in a minute.")
            return
        g = uq.sort_values("pct", ascending=False)
        act = uq.dropna(subset=["Value (₹ cr)"]).sort_values("Value (₹ cr)", ascending=False)
        c1, c2, c3 = st.columns(3, gap="large")
        c1.markdown(f'<div class="mv-h">Strongest today</div>{_mv_rows(g.head(5), "g")}', unsafe_allow_html=True)
        c2.markdown(f'<div class="mv-h">Weakest today</div>{_mv_rows(g.tail(5).iloc[::-1], "l")}', unsafe_allow_html=True)
        if len(act):
            c3.markdown(f'<div class="mv-h">Most traded by value</div>{_mv_rows(act.head(5), "active")}', unsafe_allow_html=True)
        sect = uq.groupby("Sector")["pct"].mean()
        insight("", [
            f"<b>{int((uq['pct'] > 0).sum())} of {len(uq)}</b> banks are up. <b>{g['Bank'].iloc[0]}</b> leads at {g['pct'].iloc[0]:+.2%}; "
            f"<b>{g['Bank'].iloc[-1]}</b> is weakest at {g['pct'].iloc[-1]:+.2%}.",
            "Average move: " + ", ".join(f"{k} banks {x:+.2%}" for k, x in sect.items()) + ".",
        ])

    elif v == "screener":
        try:
            info = fetch_info_many(tuple(BANK_UNIVERSE.values()))
        except Exception:
            info = {}
        rows = {BANK_UNIVERSE_SYM[s]: ratios(i) for s, i in info.items() if i}
        if not rows:
            st.warning("The screener needs fundamentals from Yahoo Finance. Try again in a few minutes.")
            return
        df = pd.DataFrame(rows).T
        for c in df.columns.drop("Name"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df.insert(0, "Sector", ["PSU" if b in PSU_BANKS else "Private" for b in df.index])
        init("p_scr_sector", "All banks")
        st.radio("Show", ["All banks", "PSU", "Private"], key="p_scr_sector", horizontal=True)
        c = st.columns(5)
        lim = dict(min_value=0.0, value=None, placeholder="Any")
        rules = [
            ("P/E", c[0].number_input("Max P/E", key="scr_pe", **lim), "max", 1),
            ("P/B", c[1].number_input("Max P/B", key="scr_pb", **lim), "max", 1),
            ("Mkt cap (₹ cr)", c[2].number_input("Min market cap (₹ cr)", key="scr_cap", **lim), "min", 1),
            ("Div. yield", c[3].number_input("Min dividend yield (%)", key="scr_dy", **lim), "min", 100),
            ("ROE", c[4].number_input("Min ROE (%)", key="scr_roe", **lim), "min", 100),
        ]
        out = df if st.session_state.p_scr_sector == "All banks" else df[df["Sector"] == st.session_state.p_scr_sector]
        for col, val, kind, div in rules:
            if val is not None:
                out = out[out[col] <= val / div] if kind == "max" else out[out[col] >= val / div]
        if out.empty:
            st.info("No bank passes every filter. Loosen or clear one of them.")
            return
        out = out.sort_values("Mkt cap (₹ cr)", ascending=False)
        pct, whole = ["Div. yield", "ROE", "ROA"], ["Mkt cap (₹ cr)", "Avg volume"]
        fmt = {k: "{:.1%}" for k in pct} | {k: "{:,.0f}" for k in whole}
        fmt |= {k: "{:,.2f}" for k in out.columns if k not in pct + whole + ["Name", "Sector"]}
        st.dataframe(out.style.format(fmt, na_rep="–"), width="stretch", height=460)
        pb = out["P/B"].dropna()
        insight("", [
            f"<b>{len(out)} of {len(df)}</b> banks pass your filters."
            + (f" <b>{pb.idxmin()}</b> is the cheapest on price-to-book at {pb.min():.2f}." if len(pb) else ""),
        ], "A bank with no figure from Yahoo Finance drops out when you filter on it. Select a column heading to sort.")

    elif v == "fundamentals":
        opts = list(BANK_UNIVERSE)
        init("p_fund_bank", SYM_TO_NAME.get(BANKS[0], opts[0]))
        st.selectbox("Company", opts, key="p_fund_bank")
        name = st.session_state.p_fund_bank
        try:
            co = fetch_company(BANK_UNIVERSE[name])
        except Exception:
            co = {}
        info = co.get("info") or {}
        if not info:
            st.warning("Yahoo Finance isn't returning company data right now. Try again in a few minutes.")
            return
        r = ratios(info)
        facts = [
            ("Share price", _num(r["Price"], "₹{:,.2f}")), ("Market cap", _num(r["Mkt cap (₹ cr)"], "₹{:,.0f} cr")),
            ("P/E", _num(r["P/E"])), ("Forward P/E", _num(r["Fwd P/E"])), ("P/B", _num(r["P/B"])),
            ("EPS", _num(r["EPS"], "₹{:,.2f}")), ("Book value", _num(r["Book value"], "₹{:,.2f}")),
            ("Dividend yield", _num(r["Div. yield"], "{:.2%}")), ("ROE", _num(r["ROE"], "{:.1%}")), ("ROA", _num(r["ROA"], "{:.2%}")),
            ("52-week low", _num(r["52W low"], "₹{:,.2f}")), ("52-week high", _num(r["52W high"], "₹{:,.2f}")),
        ]
        cal = co.get("calendar") if isinstance(co.get("calendar"), dict) else {}
        for lab, key in (("Next results", "Earnings Date"), ("Ex-dividend date", "Ex-Dividend Date")):
            if cal.get(key):
                facts.append((lab, _dates(cal[key])))
        st.markdown('<div class="facts">' + "".join(f"<div><span>{k}</span><b>{x}</b></div>" for k, x in facts) + "</div>", unsafe_allow_html=True)
        lead = f"<b>{_html.escape(r['Name'] or name)}</b> trades at {_num(r['P/B'])} times book value and {_num(r['P/E'])} times earnings."
        rng = r["52W high"] - r["52W low"]
        spot = (r["Price"] - r["52W low"]) / rng if np.isfinite(rng) and rng > 0 else np.nan
        insight("", [lead, f"The price sits {spot:.0%} of the way from its 52-week low to its high." if np.isfinite(spot) else ""],
                "For banks, price-to-book is usually read together with ROE: a higher ROE tends to support a higher P/B.")

        divs = co.get("divs")
        if divs is not None and len(divs):
            yearly = divs.groupby(divs.index.year).sum().tail(10)
            fig = go.Figure(go.Bar(x=[str(y) for y in yearly.index], y=yearly.values, marker_color=INK, text=[f"₹{x:.2f}" for x in yearly.values]))
            fig.update_layout(title="Dividend per share by calendar year", yaxis_title="₹")
            fig.update_xaxes(type="category")
            chart(fig, 320)
        else:
            st.caption("Yahoo Finance lists no dividends for this bank.")
        inc = _statement(co.get("income"), ["Total Revenue", "Net Interest Income", "Pretax Income", "Net Income"])
        bal = _statement(co.get("balance"), ["Total Assets", "Total Debt", "Stockholders Equity"])
        for col, (ttl, t) in zip(st.columns(2), (("Income statement, ₹ crore", inc), ("Balance sheet, ₹ crore", bal))):
            if len(t):
                col.markdown(f'<div class="input-heading">{ttl}</div>', unsafe_allow_html=True)
                col.dataframe(t.style.format("{:,.0f}", na_rep="–"), width="stretch")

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
                items.append({**it, "who": sym.replace(".NS", ""), "tag": sentiment(it["title"] + " " + it["summary"])[0]})
        if not items:
            st.info("No recent headlines for these banks. Try adding a larger bank such as State Bank of India.")
            return
        tags = pd.Series([i["tag"] for i in items]).value_counts()
        insight("", [f"<b>{tags.get('Positive', 0)}</b> positive, <b>{tags.get('Negative', 0)}</b> negative and <b>{tags.get('Neutral', 0)}</b> neutral headlines."])
        for n in items[:25]:
            t = _html.escape(n["title"])
            safe = n["link"].startswith(("https://", "http://"))
            link = f'<a href="{_html.escape(n["link"], quote=True)}" target="_blank" rel="noopener">{t}</a>' if safe else t
            st.markdown(
                f'<div class="nw"><div class="nw-top"><span class="nw-tag {n["tag"].lower()}">{n["tag"]}</span> for {n["who"]}, '
                f'{_html.escape(n["source"])}</div><div class="nw-title">{link}</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="how"><b>How to read it.</b> Tags come from counting positive and negative words, so they can miss context or sarcasm.</div>', unsafe_allow_html=True)

    elif v == "alerts":
        init("p_watch", [SYM_TO_NAME[b] for b in BANKS if b in SYM_TO_NAME] or ["State Bank of India"])
        with st.form("add_alert", clear_on_submit=True, border=False):
            c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1], vertical_alignment="bottom")
            a_name = c1.selectbox("Bank", list(BANK_UNIVERSE))
            a_cond = c2.selectbox("Condition", ALERT_CONDS)
            a_val = c3.number_input("Value", min_value=0.01, value=100.0, step=0.5)
            if c4.form_submit_button("Add alert", type="primary", width="stretch"):
                st.session_state.alerts.append(
                    {"id": f"{_dt.now().timestamp():.6f}", "name": a_name, "cond": a_cond, "value": float(a_val), "triggered": None}
                )
                st.toast("Alert added", icon="✅")
        st.multiselect("Watchlist", list(BANK_UNIVERSE), key="p_watch")
        alert_board()
        st.markdown('<div class="how">Alerts are checked every minute while this app is open, and are cleared when you close the tab.</div>', unsafe_allow_html=True)


# ===========================================================================
# ROUTER
# ===========================================================================
sec, view = st.session_state.section, st.session_state.view
alert_watch()
if sec in SECTIONS:
    page_header(sec, view)
    if sec == "market" and view != "live":
        live_market_bar()
    FINDING["slot"] = st.container()  # insight() fills this, above the chart
if sec == "home" or sec not in SECTIONS:
    page_home()
elif view is None:
    page_folder(sec)
else:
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
