"""
Bank Stocks – Financial Analytics App
Portfolio Optimisation · ARDL · Algorithmic Trading  (1-Year & 5-Year)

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

st.set_page_config(page_title="Bank Stocks Analytics", page_icon="🏦", layout="wide")

# ---------------------------------------------------------------------------
# CONFIG — change the default tickers to your group's four banks
# ---------------------------------------------------------------------------
DEFAULT_TICKERS = ["CENTRALBK.NS", "IOB.NS", "CANBK.NS", "UCOBANK.NS"]
PERIODS = {"1 Year": 1, "5 Years": 5}
BUNDLED = Path(__file__).parent / "data" / "prices_5y.csv"
COLORS = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#64748b"]

PCT = "{:.2%}"
NUM = "{:.3f}"


def style(df: pd.DataFrame, pct_cols=(), num_cols=(), money_cols=()):
    fmt = {c: PCT for c in pct_cols if c in df.columns}
    fmt.update({c: NUM for c in num_cols if c in df.columns})
    fmt.update({c: "₹{:,.2f}" for c in money_cols if c in df.columns})
    return df.style.format(fmt, na_rep="–")


def label(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "").strip()


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_yahoo(tickers: tuple) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(tickers), period="5y", interval="1d",
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    close = close.reindex(columns=list(tickers))
    missing = [t for t in tickers if close[t].isna().all()]
    if missing:
        raise ValueError(f"No data for: {', '.join(missing)}")
    return an.clean_prices(close)


@st.cache_data(show_spinner=False)
def c_portfolio(prices, rf, max_w, n_sims):
    return an.portfolio_analysis(prices, rf, max_w, n_sims)


@st.cache_data(show_spinner=False)
def c_scoreboard(prices, cost_bps, rf):
    return an.strategy_scoreboard(prices, cost_bps, rf)


@st.cache_data(show_spinner="Selecting lag order and fitting ARDL…")
def c_ardl(df, dep, exogs, maxlag, maxorder, ic):
    return an.run_ardl(df, dep, list(exogs), maxlag, maxorder, ic)


@st.cache_data(show_spinner=False)
def c_bounds(df, dep, exogs, order):
    return an.ardl_bounds_test(df, dep, list(exogs), order, case=3)


def load_csv(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime")), df.columns[0])
    df = df.set_index(date_col)
    return an.clean_prices(df)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏦 Bank Analytics")
    st.caption("Financial Analytics Project · NMIMS Bengaluru")

    tick_text = st.text_input(
        "Yahoo Finance tickers (4 banks)", ", ".join(DEFAULT_TICKERS),
        help="NSE tickers end in .NS (e.g. CENTRALBK.NS, IOB.NS, CANBK.NS, UCOBANK.NS).")
    tickers = tuple(t.strip().upper() for t in tick_text.split(",") if t.strip())

    source = st.radio("Data source", ["Live – Yahoo Finance", "Bundled CSV in repo", "Upload CSV"],
                      help="If Yahoo is blocked on the cloud server, the app falls back to the bundled CSV.")
    upload = None
    if source == "Upload CSV":
        upload = st.file_uploader("CSV: Date column + one close-price column per bank", type="csv")

    st.divider()
    period_label = st.radio("Analysis window", list(PERIODS), horizontal=True)
    years = PERIODS[period_label]
    rf = st.number_input("Risk-free rate (% p.a.)", 0.0, 15.0, 6.5, 0.25,
                         help="Use the current 91-day T-bill or 10-yr G-sec yield.") / 100
    st.divider()
    st.caption("Built with Streamlit · data from Yahoo Finance (adjusted close)")

# Load data (with automatic fallback)
prices_all, data_note = None, ""
try:
    if source == "Live – Yahoo Finance":
        if len(tickers) < 2:
            st.error("Enter at least two tickers.")
            st.stop()
        with st.spinner("Downloading 5 years of daily prices from Yahoo Finance…"):
            prices_all = load_yahoo(tickers)
        data_note = "Live data from Yahoo Finance (adjusted close)."
    elif source == "Bundled CSV in repo":
        prices_all = load_csv(BUNDLED)
        data_note = f"Bundled file `{BUNDLED.name}`."
    else:
        if upload is None:
            st.info("⬅️ Upload a CSV to continue.")
            st.stop()
        prices_all = load_csv(upload)
        data_note = "Uploaded CSV."
except Exception as e:
    if source == "Live – Yahoo Finance" and BUNDLED.exists():
        st.warning(f"Live download failed ({e}). Using the bundled CSV instead.")
        prices_all = load_csv(BUNDLED)
        data_note = f"Fallback: bundled file `{BUNDLED.name}`."
    else:
        st.error(f"Could not load data: {e}")
        st.stop()

prices_all = prices_all.rename(columns=label)
BANKS = list(prices_all.columns)
prices = an.slice_years(prices_all, years)
data_by_period = {k: an.slice_years(prices_all, v) for k, v in PERIODS.items()}
color_map = {b: COLORS[i % len(COLORS)] for i, b in enumerate(BANKS)}

# ---------------------------------------------------------------------------
# HEADER + TABS
# ---------------------------------------------------------------------------
st.title("Bank Stocks: Portfolio Optimisation, ARDL & Algorithmic Trading")
st.caption(f"{' · '.join(BANKS)}  |  Window: **{period_label}** "
           f"({prices.index.min():%d %b %Y} → {prices.index.max():%d %b %Y}, {len(prices)} trading days)  |  {data_note}")

tabs = st.tabs(["🏠 Overview", "📈 Data & EDA", "🧮 Portfolio Optimisation",
                "📉 ARDL Model", "🤖 Algorithmic Trading", "⚖️ 1Y vs 5Y Comparison"])

# ===========================================================================
# TAB 0 — OVERVIEW
# ===========================================================================
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Banks analysed", len(BANKS))
    c[1].metric("Window", period_label)
    c[2].metric("Trading days", len(prices))
    best = an.summary_stats(prices, rf)["Total return"]
    c[3].metric("Top performer", best.idxmax(), f"{best.max():.1%}")

    st.markdown("""
### What this app does
Use the **sidebar** to switch between the **1-Year** and **5-Year** windows — every tab recalculates instantly.

| Module | What it shows | Key output |
|---|---|---|
| 📈 **Data & EDA** | Prices, rebased performance, risk-return stats, correlations | Return, volatility, Sharpe, max drawdown |
| 🧮 **Portfolio Optimisation** | Markowitz mean-variance: Max Sharpe, Min Variance, Equal Weight | Optimal weights, efficient frontier, ₹1 growth |
| 📉 **ARDL Model** | Autoregressive Distributed Lag — how one bank's returns depend on its own past and on the other banks | Lag order (AIC), coefficients, diagnostics, bounds test |
| 🤖 **Algorithmic Trading** | 4 rule-based strategies backtested vs buy-and-hold with Indian delivery costs | Equity curve, trade log, Sharpe, drawdown |
| ⚖️ **1Y vs 5Y** | Side-by-side results for both windows | How conclusions change with horizon |

**Method notes**
- Prices are **adjusted close** (dividends & splits accounted for). The 1-Year window is the last 12 months of the 5-Year download.
- Annualisation uses 252 trading days. Sharpe uses the risk-free rate set in the sidebar.
- Backtests are **long-only** (delivery shorting isn't allowed in the Indian cash segment), trade at the **next day's** price to avoid look-ahead bias, and charge transaction costs on every buy and sell.
""")

    with st.expander("Raw data preview"):
        st.dataframe(prices.tail(10).style.format("₹{:,.2f}"), width="stretch")

# ===========================================================================
# TAB 1 — DATA & EDA
# ===========================================================================
with tabs[1]:
    st.subheader(f"Price history — {period_label}")
    view = st.radio("View", ["Rebased to 100", "Actual price (₹)"], horizontal=True, key="eda_view")
    plot_df = prices / prices.iloc[0] * 100 if view.startswith("Rebased") else prices
    fig = px.line(plot_df, color_discrete_map=color_map,
                  labels={"value": "Index (start = 100)" if view.startswith("Rebased") else "₹", "variable": "Bank"})
    fig.update_layout(height=420, hovermode="x unified", legend_title=None)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Risk–return summary")
    stats = an.summary_stats(prices, rf)
    st.dataframe(style(stats, pct_cols=["Total return", "CAGR", "Ann. return (mean)", "Ann. volatility", "Max drawdown"],
                       num_cols=["Sharpe ratio", "Skewness", "Excess kurtosis"],
                       money_cols=["Start price (₹)", "End price (₹)"]), width="stretch")

    rets = an.daily_returns(prices)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Correlation of daily returns**")
        corr = rets.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1, aspect="auto")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Distribution of daily returns**")
        fig = px.box(rets.melt(var_name="Bank", value_name="Daily return"), x="Bank", y="Daily return",
                     color="Bank", color_discrete_map=color_map)
        fig.update_layout(height=380, showlegend=False, yaxis_tickformat=".1%")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Drawdowns** (fall from previous peak)")
    dd = prices.apply(an.drawdown_series)
    fig = px.area(dd, color_discrete_map=color_map)
    fig.update_traces(stackgroup=None, fill="tozeroy")
    fig.update_layout(height=320, yaxis_tickformat=".0%", hovermode="x unified", legend_title=None)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    for col, (k, df) in zip((c1, c2), data_by_period.items()):
        col.download_button(f"⬇️ Download {k} prices (CSV)", df.to_csv().encode(),
                            f"bank_prices_{k.replace(' ', '').lower()}.csv", "text/csv")

# ===========================================================================
# TAB 2 — PORTFOLIO OPTIMISATION
# ===========================================================================
with tabs[2]:
    st.subheader(f"Markowitz portfolio optimisation — {period_label}")
    c1, c2 = st.columns(2)
    max_w = c1.slider("Maximum weight per bank", round(1 / len(BANKS), 2), 1.0, 1.0, 0.05,
                      help="Cap concentration, e.g. 0.40 = no bank above 40%.")
    n_sims = c2.select_slider("Random portfolios to simulate", [1000, 2500, 5000, 10000], 5000)

    po = c_portfolio(prices, rf, max_w, n_sims)
    perf, W = po["perf"], po["weights"]

    cols = st.columns(3)
    for col, name in zip(cols, perf.index):
        col.markdown(f"**{name}**")
        col.metric("Expected return", f"{perf.loc[name, 'Exp. return']:.2%}")
        col.metric("Volatility", f"{perf.loc[name, 'Volatility']:.2%}")
        col.metric("Sharpe ratio", f"{perf.loc[name, 'Sharpe']:.2f}")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Efficient frontier**")
        sims, fr = po["sims"], po["frontier"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sims["Volatility"], y=sims["Return"], mode="markers",
                                 marker=dict(size=4, color=sims["Sharpe"], colorscale="Viridis",
                                             showscale=True, colorbar=dict(title="Sharpe"), opacity=0.6),
                                 name="Random portfolios"))
        if len(fr):
            fig.add_trace(go.Scatter(x=fr["Volatility"], y=fr["Return"], mode="lines",
                                     line=dict(color="black", width=3), name="Efficient frontier"))
        sym = {"Max Sharpe": "star", "Min Variance": "diamond", "Equal Weight": "circle"}
        for name in perf.index:
            fig.add_trace(go.Scatter(x=[perf.loc[name, "Volatility"]], y=[perf.loc[name, "Exp. return"]],
                                     mode="markers", marker=dict(size=16, symbol=sym[name], color="red",
                                                                 line=dict(color="white", width=1)), name=name))
        for b in BANKS:
            vol_b = np.sqrt(po["cov"].loc[b, b])
            fig.add_trace(go.Scatter(x=[vol_b], y=[po["mu"][b]], mode="markers+text", text=[b],
                                     textposition="top center", marker=dict(size=10, color=color_map[b]),
                                     name=b, showlegend=False))
        fig.update_layout(height=480, xaxis_title="Annual volatility", yaxis_title="Expected annual return",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Optimal weights**")
        st.dataframe(style(W, pct_cols=W.columns), width="stretch")
        wl = W.reset_index(names="Bank").melt(id_vars="Bank", var_name="Portfolio", value_name="Weight")
        fig = px.bar(wl, x="Portfolio", y="Weight", color="Bank", color_discrete_map=color_map)
        fig.update_layout(height=320, yaxis_tickformat=".0%", legend_title=None)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Growth of ₹1 invested** (in-sample, daily rebalanced)")
    fig = px.line(po["growth"], labels={"value": "₹", "variable": "Portfolio"})
    fig.update_layout(height=350, hovermode="x unified", legend_title=None)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Inputs: annualised expected returns & covariance matrix"):
        st.dataframe(po["mu"].to_frame("Exp. annual return").style.format(PCT))
        st.dataframe(po["cov"].style.format("{:.4f}"))
    st.info("**Reading this:** Max Sharpe gives the best return per unit of risk; Min Variance is the "
            "lowest-risk mix. Weights are estimated from historical returns, so they are backward-looking — "
            "compare the 1Y and 5Y windows to see how stable they are.")

# ===========================================================================
# TAB 3 — ARDL
# ===========================================================================
with tabs[3]:
    st.subheader(f"ARDL model — {period_label}")
    st.caption("ARDL(p, q₁, q₂, …): the dependent bank is explained by p lags of itself and q lags of each other bank. "
               "Lag orders are chosen automatically by an information criterion.")

    c1, c2, c3 = st.columns(3)
    dep = c1.selectbox("Dependent variable (Y)", BANKS, key="ardl_dep")
    exogs = c2.multiselect("Explanatory variables (X)", [b for b in BANKS if b != dep],
                           default=[b for b in BANKS if b != dep], key="ardl_x")
    form = c3.radio("Variable form", ["Log returns (stationary)", "Log prices (levels) + bounds test"], key="ardl_form")
    c1, c2, c3 = st.columns(3)
    maxlag = c1.slider("Max lags of Y (p)", 1, 10, 5, key="ardl_p")
    maxorder = c2.slider("Max lags of X (q)", 0, 10, 5, key="ardl_q")
    ic = c3.selectbox("Selection criterion", ["aic", "bic", "hqic"], key="ardl_ic")

    if not exogs:
        st.warning("Pick at least one explanatory variable.")
    else:
        levels = np.log(prices[[dep] + exogs])
        returns = an.log_returns(prices[[dep] + exogs]) * 100  # in %
        data = returns if form.startswith("Log returns") else levels

        st.markdown("#### Step 1 · Stationarity check (ADF test)")
        series_map = {f"{c} – log price": levels[c] for c in levels.columns}
        series_map.update({f"{c} – log return": returns[c] for c in returns.columns})
        try:
            st.dataframe(style(an.adf_table(series_map), num_cols=["ADF stat", "p-value", "5% critical"]),
                         width="stretch")
        except Exception as e:
            st.error(f"ADF test failed: {e}")
        st.caption("Prices are usually non-stationary (I(1)) and returns stationary (I(0)). ARDL works with a mix "
                   "of I(0) and I(1) variables, but none may be I(2).")

        try:
            out = c_ardl(data, dep, tuple(exogs), maxlag, maxorder, ic)
            order_txt = ", ".join(str(o) for o in out["order"])
            st.markdown(f"#### Step 2 · Selected model: **ARDL({order_txt})**")
            m = st.columns(3)
            m[0].metric("R²", f"{out['r2']:.3f}")
            m[1].metric("AIC", f"{out['aic']:.1f}")
            m[2].metric("Observations", int(out["diag"].loc["Observations", "Value"]))

            coefs = out["coefs"].copy()
            coefs["Significant (5%)"] = np.where(coefs["p-value"] < 0.05, "✅", "")
            st.dataframe(style(coefs, num_cols=["Coefficient", "Std. error", "t-stat", "p-value"]),
                         width="stretch")
            sig = coefs[(coefs["p-value"] < 0.05) & (coefs.index != "const")].index.tolist()
            if sig:
                st.success("Significant at 5%: " + ", ".join(f"`{s}`" for s in sig))
            else:
                st.info("No lagged term is significant at 5% — consistent with weak-form market efficiency.")

            st.markdown("#### Step 3 · Actual vs fitted")
            fit = out["fit"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fit.index, y=fit["Actual"], name="Actual", line=dict(color="#94a3b8")))
            fig.add_trace(go.Scatter(x=fit.index, y=fit["Fitted"], name="Fitted", line=dict(color="#2563eb")))
            fig.update_layout(height=360, hovermode="x unified",
                              yaxis_title="Log return (%)" if form.startswith("Log returns") else "Log price")
            st.plotly_chart(fig, width="stretch")

            st.markdown("#### Step 4 · Residual diagnostics")
            c1, c2 = st.columns([2, 3])
            d = out["diag"].copy()
            d["Value"] = [f"{int(v):,}" if t == "Observations" else f"{v:,.4f}" for t, v in d["Value"].items()]
            c1.dataframe(d, width="stretch")
            fig = px.histogram(fit, x="Residual", nbins=50)
            fig.update_layout(height=300, title="Residual distribution")
            c2.plotly_chart(fig, width="stretch")

            if form.startswith("Log prices"):
                st.markdown("#### Step 5 · Bounds test for cointegration (Pesaran, Shin & Smith)")
                try:
                    bt = c_bounds(data, dep, tuple(exogs), out["order"])
                    st.metric("F-statistic", f"{bt['stat']:.3f}")
                    c1, c2 = st.columns(2)
                    c1.markdown("Critical values (I(0) lower / I(1) upper)")
                    c1.dataframe(bt["crit"], width="stretch")
                    c2.markdown("p-values")
                    c2.dataframe(bt["pvals"].to_frame("p-value"), width="stretch")
                    p_upper = float(bt["pvals"].iloc[-1])
                    if p_upper < 0.05:
                        st.success("F-stat is above the upper bound → evidence of a **long-run (cointegrating)** relationship.")
                    elif float(bt["pvals"].iloc[0]) >= 0.05:
                        st.info("F-stat is below the lower bound → **no long-run relationship**.")
                    else:
                        st.warning("F-stat falls between the bounds → **inconclusive**.")
                    if bt["long_run"] is not None:
                        st.markdown("Long-run coefficients")
                        st.dataframe(bt["long_run"], width="stretch")
                    with st.expander("UECM (error-correction form) full output"):
                        st.code(bt["summary"])
                except Exception as e:
                    st.warning(f"Bounds test could not be computed for this specification: {e}")

            with st.expander("Full statsmodels ARDL summary"):
                st.code(out["summary"])
        except Exception as e:
            st.error(f"ARDL estimation failed: {e}. Try fewer lags.")

# ===========================================================================
# TAB 4 — ALGORITHMIC TRADING
# ===========================================================================
with tabs[4]:
    st.subheader(f"Algorithmic trading backtest — {period_label}")
    c1, c2, c3, c4 = st.columns(4)
    bank = c1.selectbox("Bank", BANKS, key="algo_bank")
    strategy = c2.selectbox("Strategy", list(an.STRATEGY_DEFAULTS), key="algo_strat")
    cost_bps = c3.number_input("Cost per trade (bps)", 0.0, 100.0, 15.0, 1.0,
                               help="≈ brokerage + STT (0.1% on delivery) + exchange & GST charges, per side.")
    capital = c4.number_input("Starting capital (₹)", 10_000, 10_000_000, 100_000, 10_000)

    d = an.STRATEGY_DEFAULTS[strategy]
    pc = st.columns(3)
    if strategy == "SMA Crossover":
        params = {"short": pc[0].slider("Short SMA", 5, 100, d["short"]),
                  "long": pc[1].slider("Long SMA", 10, 250, d["long"])}
        if params["short"] >= params["long"]:
            st.warning("Short SMA should be smaller than long SMA.")
        rule = "Buy when the short moving average crosses above the long one; sell when it crosses below."
    elif strategy == "MACD":
        params = {"fast": pc[0].slider("Fast EMA", 5, 30, d["fast"]),
                  "slow": pc[1].slider("Slow EMA", 15, 60, d["slow"]),
                  "signal": pc[2].slider("Signal EMA", 3, 20, d["signal"])}
        rule = "Buy when the MACD line crosses above its signal line; sell when it crosses below."
    elif strategy == "RSI Mean Reversion":
        params = {"period": pc[0].slider("RSI period", 5, 30, d["period"]),
                  "lower": pc[1].slider("Buy below (oversold)", 10, 45, d["lower"]),
                  "upper": pc[2].slider("Sell above (overbought)", 55, 90, d["upper"])}
        rule = "Buy when RSI drops below the oversold level; sell when it rises above the overbought level."
    else:
        params = {"window": pc[0].slider("Window", 10, 50, d["window"]),
                  "k": pc[1].slider("Std-dev bands (k)", 1.0, 3.0, float(d["k"]), 0.25)}
        rule = "Buy when price closes below the lower band; sell when it recovers to the middle band."
    st.caption(f"**Rule:** {rule}")

    price = prices[bank]
    pos, ind = an.generate_signals(price, strategy, params)
    bt = an.backtest(price, pos, cost_bps, rf)
    mt = bt["metrics"]

    k = st.columns(5)
    k[0].metric("Strategy final value", f"₹{capital * bt['equity'].iloc[-1]:,.0f}",
                f"{mt.loc['Total return', 'Strategy']:.1%}")
    k[1].metric("Buy & hold final value", f"₹{capital * bt['bh'].iloc[-1]:,.0f}",
                f"{mt.loc['Total return', 'Buy & Hold']:.1%}")
    k[2].metric("Sharpe (strategy / B&H)", f"{mt.loc['Sharpe', 'Strategy']:.2f} / {mt.loc['Sharpe', 'Buy & Hold']:.2f}")
    k[3].metric("Max drawdown (strategy)", f"{mt.loc['Max drawdown', 'Strategy']:.1%}")
    k[4].metric("Trades · win rate", f"{int(mt.loc['Trades', 'Strategy'])} · "
                + ("–" if pd.isna(mt.loc['Win rate', 'Strategy']) else f"{mt.loc['Win rate', 'Strategy']:.0%}"))

    # Price + signals + indicator
    has_sub = strategy in ("MACD", "RSI Mean Reversion")
    fig = make_subplots(rows=2 if has_sub else 1, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3] if has_sub else [1.0], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=price.index, y=price, name=bank, line=dict(color="#334155")), 1, 1)
    if strategy in ("SMA Crossover", "Bollinger Bands"):
        for i, c in enumerate(ind.columns):
            fig.add_trace(go.Scatter(x=ind.index, y=ind[c], name=c,
                                     line=dict(width=1.3, dash="dot" if strategy == "Bollinger Bands" and c != "Middle" else None)), 1, 1)
    ch = pos.diff().fillna(pos)
    buys, sells = price[ch > 0], price[ch < 0]
    fig.add_trace(go.Scatter(x=buys.index, y=buys, mode="markers", name="Buy",
                             marker=dict(symbol="triangle-up", size=12, color="#16a34a")), 1, 1)
    fig.add_trace(go.Scatter(x=sells.index, y=sells, mode="markers", name="Sell",
                             marker=dict(symbol="triangle-down", size=12, color="#dc2626")), 1, 1)
    if strategy == "MACD":
        fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color="#2563eb")), 2, 1)
        fig.add_trace(go.Scatter(x=ind.index, y=ind["Signal"], name="Signal", line=dict(color="#f59e0b")), 2, 1)
    elif strategy == "RSI Mean Reversion":
        fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI", line=dict(color="#8b5cf6")), 2, 1)
        fig.add_hline(y=params["lower"], line_dash="dash", line_color="green", row=2, col=1)
        fig.add_hline(y=params["upper"], line_dash="dash", line_color="red", row=2, col=1)
    fig.update_layout(height=560 if has_sub else 450, hovermode="x unified", title="Price & trading signals",
                      legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        eq = pd.DataFrame({"Strategy": capital * bt["equity"], "Buy & Hold": capital * bt["bh"]})
        fig = px.line(eq, labels={"value": "Portfolio value (₹)", "variable": ""}, title="Equity curve")
        fig.update_layout(height=340, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
    with c2:
        ddf = pd.DataFrame({"Strategy": an.drawdown_series(bt["equity"]), "Buy & Hold": an.drawdown_series(bt["bh"])})
        fig = px.line(ddf, labels={"value": "Drawdown", "variable": ""}, title="Drawdown")
        fig.update_layout(height=340, yaxis_tickformat=".0%", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Performance metrics**")
        mt_disp = mt.copy().astype(object)
        for r in mt.index:
            for c in mt.columns:
                v = mt.loc[r, c]
                if pd.isna(v):
                    mt_disp.loc[r, c] = "–"
                elif r in ("Sharpe",):
                    mt_disp.loc[r, c] = f"{v:.2f}"
                elif r == "Trades":
                    mt_disp.loc[r, c] = f"{int(v)}"
                else:
                    mt_disp.loc[r, c] = f"{v:.2%}"
        st.dataframe(mt_disp, width="stretch")
    with c2:
        st.markdown("**Trade log**")
        if len(bt["trades"]):
            st.dataframe(style(bt["trades"], pct_cols=["Return"], money_cols=["Entry ₹", "Exit ₹"]),
                         width="stretch", height=300)
            st.download_button("⬇️ Download trade log", bt["trades"].to_csv(index=False).encode(),
                               f"trades_{bank}_{strategy.replace(' ', '_')}.csv", "text/csv")
        else:
            st.info("No trades were triggered with these parameters.")

    st.markdown("---")
    st.markdown("#### Scoreboard: all strategies × all banks (default parameters)")
    sb = c_scoreboard(prices, cost_bps, rf)
    metric_pick = st.radio("Compare by", ["Total return", "Sharpe", "Max drawdown", "CAGR"], horizontal=True, key="sb_m")
    piv = sb.pivot(index="Strategy", columns="Bank", values=metric_pick).reindex(
        ["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
    fmt_ = "{:.2f}" if metric_pick == "Sharpe" else "{:.1%}"
    st.dataframe(piv.style.format(fmt_).background_gradient(cmap="RdYlGn", axis=None), width="stretch")

    with st.expander("🔍 SMA parameter sensitivity (Sharpe heat-map)"):
        st.caption("Tests many short/long SMA pairs on the selected bank. Bright spots that are isolated usually mean "
                   "over-fitting — robust parameters sit in a broad 'warm' region.")
        if st.button("Run grid search", key="grid"):
            longs = range(20, 201, 20) if years == 5 else range(20, 121, 10)
            grid = an.sma_grid(price, range(5, 51, 5), longs, cost_bps, rf)
            fig = px.imshow(grid.astype(float), text_auto=".2f", color_continuous_scale="RdYlGn", aspect="auto",
                            labels=dict(color="Sharpe"))
            fig.update_layout(height=450)
            st.plotly_chart(fig, width="stretch")

# ===========================================================================
# TAB 5 — 1Y vs 5Y COMPARISON
# ===========================================================================
with tabs[5]:
    st.subheader("1-Year vs 5-Year: side-by-side")
    st.caption("All three analyses run on both windows, so you can see how conclusions change with the horizon.")

    st.markdown("#### 1 · Risk & return")
    stat_cols = ["CAGR", "Ann. volatility", "Sharpe ratio", "Max drawdown"]
    comp = pd.concat({k: an.summary_stats(v, rf)[stat_cols] for k, v in data_by_period.items()}, axis=1)
    st.dataframe(style(comp, pct_cols=[c for c in comp.columns if c[1] != "Sharpe ratio"],
                       num_cols=[c for c in comp.columns if c[1] == "Sharpe ratio"]), width="stretch")

    st.markdown("#### 2 · Optimal portfolio weights")
    pw, pp = {}, {}
    for k, v in data_by_period.items():
        r_ = c_portfolio(v, rf, 1.0, 1000)
        pw[k], pp[k] = r_["weights"], r_["perf"]
    wcomp = pd.concat(pw, axis=1)
    c1, c2 = st.columns([3, 2])
    c1.dataframe(style(wcomp, pct_cols=wcomp.columns), width="stretch")
    pcomp = pd.concat(pp, axis=1)
    c2.dataframe(style(pcomp, pct_cols=[c for c in pcomp.columns if c[1] != "Sharpe"],
                       num_cols=[c for c in pcomp.columns if c[1] == "Sharpe"]), width="stretch")
    wl = pd.concat({k: w["Max Sharpe"] for k, w in pw.items()}, axis=1).reset_index(names="Bank").melt(
        id_vars="Bank", var_name="Window", value_name="Weight")
    fig = px.bar(wl, x="Bank", y="Weight", color="Window", barmode="group", title="Max-Sharpe weights")
    fig.update_layout(height=320, yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### 3 · ARDL on log returns (lags chosen by AIC, max 3)")
    rows = []
    for dep_b in BANKS:
        ex = [b for b in BANKS if b != dep_b]
        for k, v in data_by_period.items():
            try:
                o = c_ardl(an.log_returns(v) * 100, dep_b, tuple(ex), 3, 3, "aic")
                nsig = int(((o["coefs"]["p-value"] < 0.05) & (o["coefs"].index != "const")).sum())
                rows.append({"Dependent": dep_b, "Window": k, "ARDL order": str(o["order"]),
                             "R²": o["r2"], "AIC": o["aic"], "Significant lag terms": nsig})
            except Exception as e:
                rows.append({"Dependent": dep_b, "Window": k, "ARDL order": f"error: {e}"})
    ac = pd.DataFrame(rows).set_index(["Dependent", "Window"])
    st.dataframe(style(ac, num_cols=["R²", "AIC"]), width="stretch")

    st.markdown("#### 4 · Algorithmic trading (total return, default parameters, 15 bps cost)")
    tables = {}
    for k, v in data_by_period.items():
        sbk = c_scoreboard(v, 15.0, rf)
        tables[k] = sbk.pivot(index="Strategy", columns="Bank", values="Total return").reindex(
            ["Buy & Hold"] + list(an.STRATEGY_DEFAULTS))
    c1, c2 = st.columns(2)
    for col, (k, t) in zip((c1, c2), tables.items()):
        col.markdown(f"**{k}**")
        col.dataframe(t.style.format("{:.1%}").background_gradient(cmap="RdYlGn", axis=None), width="stretch")
        best = t.drop("Buy & Hold").idxmax()
        beat = [b for b in t.columns if t.loc[best[b], b] > t.loc["Buy & Hold", b]]
        col.caption(f"Strategies beating buy-and-hold: **{', '.join(beat) if beat else 'none'}**")
