"""
Core analytics for the Bank Stocks Financial Analytics app.

Kept separate from the Streamlit UI (app.py) so every calculation can be
tested and explained on its own:
    1. Data helpers & descriptive stats
    2. Portfolio optimisation (Markowitz mean-variance)
    3. ARDL model (statsmodels)
    4. Algorithmic trading strategies + backtester
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


# ----------------------------------------------------------------------------
# 1. DATA HELPERS
# ----------------------------------------------------------------------------
def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Datetime index, sorted, no timezone, forward-filled, no empty rows."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(how="all").ffill().dropna()
    df.index.name = "Date"
    return df


def slice_years(prices: pd.DataFrame, years: int) -> pd.DataFrame:
    """Last `years` calendar years of data (1Y window is cut from the 5Y download)."""
    end = prices.index.max()
    return prices[prices.index > end - pd.DateOffset(years=years)]


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna()


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def summary_stats(prices: pd.DataFrame, rf: float) -> pd.DataFrame:
    r = daily_returns(prices)
    years = len(r) / TRADING_DAYS
    vol = r.std() * np.sqrt(TRADING_DAYS)
    out = pd.DataFrame(index=prices.columns)
    out["Start price (₹)"] = prices.iloc[0]
    out["End price (₹)"] = prices.iloc[-1]
    out["Total return"] = prices.iloc[-1] / prices.iloc[0] - 1
    out["CAGR"] = (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1
    out["Ann. return (mean)"] = r.mean() * TRADING_DAYS
    out["Ann. volatility"] = vol
    out["Sharpe ratio"] = (r.mean() * TRADING_DAYS - rf) / vol
    out["Max drawdown"] = [max_drawdown(prices[c]) for c in prices.columns]
    out["Skewness"] = r.skew()
    out["Excess kurtosis"] = r.kurt()
    return out


# ----------------------------------------------------------------------------
# 2. PORTFOLIO OPTIMISATION (Markowitz)
# ----------------------------------------------------------------------------
def port_perf(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float):
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def optimise_weights(mu, cov, rf, objective="sharpe", max_w=1.0, target=None):
    """Long-only, fully-invested optimiser (SLSQP).
    objective: 'sharpe' (maximise Sharpe) or 'min_vol' (minimise volatility).
    target: optional required annual return (used to trace the frontier)."""
    n = len(mu)
    x0 = np.repeat(1 / n, n)
    bounds = [(0.0, max_w)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - target})

    if objective == "sharpe":
        def f(w):
            v = np.sqrt(w @ cov @ w)
            return -(w @ mu - rf) / v
    else:
        def f(w):
            return np.sqrt(w @ cov @ w)

    res = minimize(f, x0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    w = w / w.sum()
    return w, bool(res.success)


def portfolio_analysis(prices: pd.DataFrame, rf: float, max_w: float = 1.0,
                       n_sims: int = 5000, seed: int = 42) -> dict:
    r = daily_returns(prices)
    names = list(prices.columns)
    mu = r.mean().values * TRADING_DAYS
    cov = r.cov().values * TRADING_DAYS
    n = len(names)

    w_sharpe, _ = optimise_weights(mu, cov, rf, "sharpe", max_w)
    w_minvol, _ = optimise_weights(mu, cov, rf, "min_vol", max_w)
    w_equal = np.repeat(1 / n, n)

    portfolios = {"Max Sharpe": w_sharpe, "Min Variance": w_minvol, "Equal Weight": w_equal}

    perf_rows = []
    for k, w in portfolios.items():
        ret, vol, sh = port_perf(w, mu, cov, rf)
        perf_rows.append({"Portfolio": k, "Exp. return": ret, "Volatility": vol, "Sharpe": sh})
    perf = pd.DataFrame(perf_rows).set_index("Portfolio")
    weights = pd.DataFrame(portfolios, index=names)

    # Monte Carlo random portfolios (respecting the max-weight cap)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(n), size=n_sims * 3)
    W = W[(W <= max_w + 1e-9).all(axis=1)][:n_sims]
    sim_ret = W @ mu
    sim_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    sims = pd.DataFrame({"Return": sim_ret, "Volatility": sim_vol,
                         "Sharpe": (sim_ret - rf) / sim_vol})

    # Efficient frontier
    r_min = port_perf(w_minvol, mu, cov, rf)[0]
    r_max = float(sims["Return"].max()) if len(sims) else float(mu.max())
    frontier = []
    for t in np.linspace(r_min, max(r_max, r_min + 1e-6), 40):
        w, ok = optimise_weights(mu, cov, rf, "min_vol", max_w, target=t)
        if ok and abs(w @ mu - t) < 1e-4:
            ret, vol, _ = port_perf(w, mu, cov, rf)
            frontier.append({"Return": ret, "Volatility": vol})
    frontier = pd.DataFrame(frontier)

    # Growth of ₹1 (in-sample) for each portfolio, daily rebalanced
    growth = pd.DataFrame({k: (1 + r @ w).cumprod() for k, w in portfolios.items()})

    return {"mu": pd.Series(mu, index=names), "cov": pd.DataFrame(cov, index=names, columns=names),
            "weights": weights, "perf": perf, "sims": sims, "frontier": frontier,
            "growth": growth}


# ----------------------------------------------------------------------------
# 3. ARDL MODEL
# ----------------------------------------------------------------------------
def adf_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Augmented Dickey-Fuller test for each series. H0: series has a unit root."""
    from statsmodels.tsa.stattools import adfuller
    rows = []
    for name, s in series_map.items():
        s = s.dropna()
        stat, p, lags, nobs, crit, _ = adfuller(s, autolag="AIC")
        rows.append({"Series": name, "ADF stat": stat, "p-value": p, "Lags used": lags,
                     "5% critical": crit["5%"],
                     "Conclusion": "Stationary (I(0))" if p < 0.05 else "Non-stationary"})
    return pd.DataFrame(rows).set_index("Series")


def run_ardl(data: pd.DataFrame, dep: str, exogs: list[str], maxlag: int = 5,
             maxorder: int = 5, ic: str = "aic", trend: str = "c") -> dict:
    """Select lag orders by information criterion, then fit the ARDL."""
    from statsmodels.stats.stattools import durbin_watson, jarque_bera
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.ardl import ardl_select_order

    dates = data.index
    y = data[dep].reset_index(drop=True)
    X = data[exogs].reset_index(drop=True)

    sel = ardl_select_order(y, maxlag, X, maxorder, trend=trend, ic=ic)
    res = sel.model.fit()

    try:
        order = tuple(int(v) for v in sel.model.ardl_order)
    except Exception:  # fallback
        order = (maxlag,) + tuple(maxorder for _ in exogs)

    fitted = res.fittedvalues
    actual = y.loc[fitted.index]
    resid = actual - fitted
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    k = len(res.params)
    n = len(actual)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n - k - 1 > 0 else np.nan

    jb_stat, jb_p, _, _ = jarque_bera(resid)
    lb = acorr_ljungbox(resid, lags=[10], return_df=True)

    coefs = pd.DataFrame({"Coefficient": res.params, "Std. error": res.bse,
                          "t-stat": res.tvalues, "p-value": res.pvalues})

    fit_df = pd.DataFrame({"Date": dates[fitted.index], "Actual": actual.values,
                           "Fitted": fitted.values, "Residual": resid.values}).set_index("Date")

    diag = pd.DataFrame({
        "Test": ["R-squared", "Adj. R-squared", "AIC", "BIC", "Durbin-Watson",
                 "Jarque-Bera p-value", "Ljung-Box (10) p-value", "Observations"],
        "Value": [r2, adj_r2, res.aic, res.bic, durbin_watson(resid), jb_p,
                  float(lb["lb_pvalue"].iloc[0]), n],
        "How to read": ["Share of variation explained", "R² penalised for extra terms",
                        "Lower = better", "Lower = better",
                        "≈2 means no first-order autocorrelation",
                        ">0.05 → residuals look normal",
                        ">0.05 → no leftover autocorrelation", ""],
    }).set_index("Test")

    return {"order": order, "bic": res.bic, "summary": res.summary().as_text(),
            "coefs": coefs, "fit": fit_df, "diag": diag, "r2": r2, "aic": res.aic}


def ardl_bounds_test(data: pd.DataFrame, dep: str, exogs: list[str], order: tuple,
                     case: int = 3) -> dict:
    """Pesaran-Shin-Smith bounds test for a long-run (cointegrating) relationship,
    using the UECM form of the selected ARDL. Variables should be in levels."""
    from statsmodels.tsa.ardl import UECM
    y = data[dep].reset_index(drop=True)
    X = data[exogs].reset_index(drop=True)
    p = max(int(order[0]), 1)
    q = {c: max(int(o), 1) for c, o in zip(exogs, order[1:])}
    uecm_res = UECM(y, p, X, q, trend="c").fit()
    bt = uecm_res.bounds_test(case=case)

    out = {"stat": float(bt.stat), "crit": pd.DataFrame(bt.crit_vals),
           "pvals": pd.Series(bt.p_values), "summary": uecm_res.summary().as_text()}
    try:
        out["long_run"] = pd.DataFrame(uecm_res.ci_params).rename(columns={0: "Coefficient"})
    except Exception:
        out["long_run"] = None
    return out


# ----------------------------------------------------------------------------
# 4. ALGORITHMIC TRADING
# ----------------------------------------------------------------------------
STRATEGY_DEFAULTS = {
    "SMA Crossover": {"short": 20, "long": 50},
    "MACD": {"fast": 12, "slow": 26, "signal": 9},
    "RSI Mean Reversion": {"period": 14, "lower": 30, "upper": 70},
    "Bollinger Bands": {"window": 20, "k": 2.0},
}


def rsi(price: pd.Series, n: int = 14) -> pd.Series:
    d = price.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def _stateful(enter: pd.Series, exit_: pd.Series) -> pd.Series:
    pos, state = [], 0.0
    for e, x in zip(enter.values, exit_.values):
        if state == 0 and e:
            state = 1.0
        elif state == 1 and x:
            state = 0.0
        pos.append(state)
    return pd.Series(pos, index=enter.index)


def generate_signals(price: pd.Series, strategy: str, params: dict) -> tuple[pd.Series, pd.DataFrame]:
    """Returns (position 0/1 decided at close of each day, indicator DataFrame)."""
    ind = pd.DataFrame(index=price.index)
    if strategy == "SMA Crossover":
        s = price.rolling(params["short"]).mean()
        l = price.rolling(params["long"]).mean()
        ind[f"SMA {params['short']}"] = s
        ind[f"SMA {params['long']}"] = l
        pos = (s > l).astype(float).where(l.notna(), 0.0)
    elif strategy == "MACD":
        macd = price.ewm(span=params["fast"], adjust=False).mean() - \
            price.ewm(span=params["slow"], adjust=False).mean()
        sig = macd.ewm(span=params["signal"], adjust=False).mean()
        ind["MACD"], ind["Signal"] = macd, sig
        pos = (macd > sig).astype(float)
        pos.iloc[:params["slow"]] = 0.0
    elif strategy == "RSI Mean Reversion":
        r = rsi(price, params["period"])
        ind["RSI"] = r
        pos = _stateful(r < params["lower"], r > params["upper"])
        pos.iloc[:params["period"]] = 0.0
    elif strategy == "Bollinger Bands":
        mid = price.rolling(params["window"]).mean()
        sd = price.rolling(params["window"]).std()
        upper, lower = mid + params["k"] * sd, mid - params["k"] * sd
        ind["Middle"], ind["Upper"], ind["Lower"] = mid, upper, lower
        pos = _stateful(price < lower, price >= mid)
    else:
        raise ValueError(strategy)
    return pos, ind


def backtest(price: pd.Series, pos: pd.Series, cost_bps: float = 15.0, rf: float = 0.0) -> dict:
    """Long-only backtest. Signal at today's close → position held from tomorrow
    (no look-ahead). Costs charged on every buy and sell, in basis points."""
    ret = price.pct_change().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    strat_ret = held * ret - turnover * cost_bps / 1e4

    equity = (1 + strat_ret).cumprod()
    bh = (1 + ret).cumprod()

    # Round-trip trades
    trades, entry_px, entry_dt = [], None, None
    changes = pos.diff().fillna(pos)
    for dt, ch in changes.items():
        if ch > 0:
            entry_px, entry_dt = price[dt], dt
        elif ch < 0 and entry_px is not None:
            trades.append({"Entry date": entry_dt.date(), "Entry ₹": entry_px,
                           "Exit date": dt.date(), "Exit ₹": price[dt],
                           "Return": price[dt] / entry_px - 1 - 2 * cost_bps / 1e4,
                           "Days held": (dt - entry_dt).days})
            entry_px = None
    if entry_px is not None:  # still open
        dt = price.index[-1]
        trades.append({"Entry date": entry_dt.date(), "Entry ₹": entry_px,
                       "Exit date": "Open", "Exit ₹": price.iloc[-1],
                       "Return": price.iloc[-1] / entry_px - 1 - cost_bps / 1e4,
                       "Days held": (dt - entry_dt).days})
    trades = pd.DataFrame(trades)

    def metrics(r: pd.Series, eq: pd.Series) -> dict:
        yrs = len(r) / TRADING_DAYS
        vol = r.std() * np.sqrt(TRADING_DAYS)
        return {"Total return": eq.iloc[-1] - 1,
                "CAGR": eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
                "Ann. volatility": vol,
                "Sharpe": (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan,
                "Max drawdown": max_drawdown(eq)}

    m_s, m_b = metrics(strat_ret, equity), metrics(ret, bh)
    m_s["Trades"] = len(trades)
    m_s["Win rate"] = float((trades["Return"] > 0).mean()) if len(trades) else np.nan
    m_s["Time in market"] = float(held.mean())
    m_b["Trades"], m_b["Win rate"], m_b["Time in market"] = 1, np.nan, 1.0

    return {"equity": equity, "bh": bh, "strat_ret": strat_ret, "held": held,
            "trades": trades, "metrics": pd.DataFrame({"Strategy": m_s, "Buy & Hold": m_b})}


def sma_grid(price: pd.Series, shorts, longs, cost_bps: float, rf: float) -> pd.DataFrame:
    """Sharpe ratio for every (short, long) SMA pair — shows parameter sensitivity."""
    out = pd.DataFrame(index=list(shorts), columns=list(longs), dtype=float)
    for s in shorts:
        for l in longs:
            if s >= l:
                continue
            pos, _ = generate_signals(price, "SMA Crossover", {"short": s, "long": l})
            out.loc[s, l] = backtest(price, pos, cost_bps, rf)["metrics"].loc["Sharpe", "Strategy"]
    out.index.name, out.columns.name = "Short SMA", "Long SMA"
    return out


def strategy_scoreboard(prices: pd.DataFrame, cost_bps: float, rf: float,
                        params: dict | None = None) -> pd.DataFrame:
    """Every strategy (default parameters) on every bank vs buy-and-hold."""
    params = params or STRATEGY_DEFAULTS
    rows = []
    for bank in prices.columns:
        p = prices[bank]
        bh_done = False
        for strat, prm in params.items():
            bt = backtest(p, generate_signals(p, strat, prm)[0], cost_bps, rf)
            m = bt["metrics"]
            if not bh_done:
                rows.append({"Bank": bank, "Strategy": "Buy & Hold", **m["Buy & Hold"].to_dict()})
                bh_done = True
            rows.append({"Bank": bank, "Strategy": strat, **m["Strategy"].to_dict()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. PORTFOLIO FORECAST (Monte Carlo)
# ----------------------------------------------------------------------------
def portfolio_forecast(prices: pd.DataFrame, weights, horizon: int = 252, n_sims: int = 5000,
                       method: str = "bootstrap", drift: str = "historical", rf: float = 0.0,
                       seed: int = 7) -> dict:
    """Simulate future value of ₹1 in a daily-rebalanced portfolio.

    method  'bootstrap': resample actual historical portfolio daily returns (keeps fat tails
                         and the banks' co-movement, no distribution assumption)
            'normal'   : geometric Brownian motion with the historical mean and volatility
    drift   'historical': assume the past average return continues
            'riskfree'  : conservative — keep the historical volatility but set the expected
                          return equal to the risk-free rate
    """
    w = np.asarray(weights, dtype=float)
    rp = prices.pct_change().dropna().to_numpy() @ w          # portfolio simple daily returns
    lr = np.log1p(rp)
    rng = np.random.default_rng(seed)
    daily_rf = np.log1p(rf) / TRADING_DAYS

    if method == "bootstrap":
        if drift == "riskfree":
            lr = lr - lr.mean() + daily_rf
        draws = rng.choice(lr, size=(n_sims, horizon), replace=True)
    else:
        mu = daily_rf if drift == "riskfree" else lr.mean()
        draws = rng.normal(mu, lr.std(), size=(n_sims, horizon))

    paths = np.exp(np.cumsum(draws, axis=1))                 # growth of ₹1
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0).T
    terminal = paths[:, -1]
    return {
        "bands": pd.DataFrame(pct, columns=["p5", "p25", "p50", "p75", "p95"]),
        "terminal": terminal,
        "mean": float(terminal.mean()),
        "median": float(np.median(terminal)),
        "p5": float(np.percentile(terminal, 5)),
        "p95": float(np.percentile(terminal, 95)),
        "prob_loss": float((terminal < 1).mean()),
        "hist_ann_return": float(np.expm1(lr.mean() * TRADING_DAYS)),
        "hist_ann_vol": float(lr.std() * np.sqrt(TRADING_DAYS)),
    }


# ----------------------------------------------------------------------------
# 6. MARKET / BENCHMARK ANALYTICS
# ----------------------------------------------------------------------------
def beta_table(rets: pd.DataFrame, mkt: pd.Series, rf: float = 0.0) -> pd.DataFrame:
    """CAPM statistics of each stock against a market index (daily returns)."""
    rf_d = (1 + rf) ** (1 / TRADING_DAYS) - 1
    rows = {}
    for c in rets.columns:
        d = pd.concat([rets[c], mkt], axis=1, keys=["r", "m"]).dropna()
        if len(d) < 30:
            continue
        x, y = d["m"] - rf_d, d["r"] - rf_d
        beta = float(np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1))
        alpha = float((y.mean() - beta * x.mean()) * TRADING_DAYS)
        corr = float(d["r"].corr(d["m"]))
        act = d["r"] - d["m"]
        te = float(act.std() * np.sqrt(TRADING_DAYS))
        up, dn = d["m"] > 0, d["m"] < 0
        rows[c] = {"Beta": beta, "Alpha (ann.)": alpha, "Correlation": corr, "R²": corr ** 2,
                   "Tracking error": te,
                   "Information ratio": float(act.mean() * TRADING_DAYS / te) if te > 0 else np.nan,
                   "Upside capture": float(d.loc[up, "r"].mean() / d.loc[up, "m"].mean()),
                   "Downside capture": float(d.loc[dn, "r"].mean() / d.loc[dn, "m"].mean())}
    return pd.DataFrame(rows).T


def calendar_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return for each calendar year. Years not fully covered by the data are marked with *."""
    p = prices.dropna(how="all").ffill()
    last = p.groupby(p.index.year).last()
    prev = last.shift(1)
    prev.iloc[0] = p.bfill().iloc[0]
    out = last / prev - 1
    first_part = p.index[0] > pd.Timestamp(p.index[0].year, 1, 10)
    last_part = p.index[-1] < pd.Timestamp(p.index[-1].year, 12, 20)
    out.index = [f"{y}*" if (i == 0 and first_part) or (i == len(out) - 1 and last_part) else str(y)
                 for i, y in enumerate(out.index)]
    return out


def period_stats(prices: pd.DataFrame, start, end, rf: float = 0.0) -> pd.DataFrame:
    """Point-to-point statistics between two dates."""
    p = prices.loc[pd.Timestamp(start):pd.Timestamp(end)]
    rows = {}
    for c in p.columns:
        s = p[c].dropna()
        if len(s) < 5:
            continue
        r = s.pct_change().dropna()
        yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1 / 365.25)
        vol = r.std() * np.sqrt(TRADING_DAYS)
        rows[c] = {"Start": s.iloc[0], "End": s.iloc[-1], "Total return": s.iloc[-1] / s.iloc[0] - 1,
                   "CAGR": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1, "Volatility": vol,
                   "Sharpe": (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan,
                   "Max drawdown": max_drawdown(s)}
    return pd.DataFrame(rows).T


def explorer_metrics(closes: pd.DataFrame, bench: pd.Series | None, rf: float = 0.0) -> pd.DataFrame:
    """Snapshot metrics for any set of stocks, including 52-week range and beta to a benchmark."""
    rows = {}
    bret = bench.pct_change() if bench is not None else None
    for c in closes.columns:
        s = closes[c].dropna()
        if len(s) < 30:
            continue
        r = s.pct_change().dropna()
        yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1 / 365.25)
        vol = r.std() * np.sqrt(TRADING_DAYS)
        last_yr = s[s.index > s.index[-1] - pd.DateOffset(years=1)]
        hi, lo = last_yr.max(), last_yr.min()
        beta = np.nan
        if bret is not None:
            d = pd.concat([r, bret], axis=1).dropna()
            if len(d) > 30:
                beta = float(np.cov(d.iloc[:, 0], d.iloc[:, 1])[0, 1] / d.iloc[:, 1].var())
        rows[c] = {"Last price": s.iloc[-1], "Return": s.iloc[-1] / s.iloc[0] - 1,
                   "CAGR": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1, "Volatility": vol,
                   "Sharpe": (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan,
                   "Beta": beta, "Max drawdown": max_drawdown(s),
                   "52W high": hi, "52W low": lo, "From 52W high": s.iloc[-1] / hi - 1}
    return pd.DataFrame(rows).T
