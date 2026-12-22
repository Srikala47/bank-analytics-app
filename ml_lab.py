"""
Machine learning and suggestions for FINLYTIX.

Kept separate from the Streamlit pages (app.py) so every step can be tested and explained on its own:
    1. The data      yearly bank accounts (data/bank_fundamentals.csv) and daily share prices
    2. The questions what the models are asked to predict
    3. The models    logistic regression, decision tree and random forest
    4. The test      walk-forward: learn from the past, predict the next period, compare with plain guessing
    5. The advice    five signals turned into one suggestion, plus how much money is at risk
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FUND_CSV = Path(__file__).parent / "data" / "bank_fundamentals.csv"
MODELS = ["Logistic regression", "Decision tree", "Random forest"]
MONTH = 21  # trading days in a month

# ----------------------------------------------------------------------------
# 1. FEATURES — the clues each model is given: (name on screen, how to print it)
# ----------------------------------------------------------------------------
FEATURES = {
    "roa": ("Profit on assets (ROA)", "{:.2f}%"),
    "nim": ("Net interest margin", "{:.2f}%"),
    "cost_income": ("Cost-to-income", "{:.0f}%"),
    "gnpa": ("Bad loans (gross NPA)", "{:.1f}%"),
    "crar": ("Safety capital (CRAR)", "{:.1f}%"),
    "ldr": ("Loan-to-deposit", "{:.0f}%"),
    "pb": ("Price-to-book (P/B)", "{:.2f}"),
    "ret_1m": ("Last month's return", "{:+.1%}"),
    "ret_3m": ("Last 3 months' return", "{:+.1%}"),
    "ret_6m": ("Last 6 months' return", "{:+.1%}"),
    "vol_1m": ("Last month's volatility", "{:.0%}"),
    "vol_ratio": ("Volatility vs its usual level", "{:.2f}×"),
    "rsi": ("RSI (14 days)", "{:.0f}"),
    "sma_gap": ("Gap from 50-day average", "{:+.1%}"),
    "from_high": ("Fall from 6-month high", "{:.1%}"),
}
_YEARLY = ["roa", "nim", "cost_income", "gnpa", "crar", "ldr"]
_DAILY = ["ret_1m", "ret_3m", "ret_6m", "vol_1m", "vol_ratio", "rsi", "sma_gap", "from_high"]

# ----------------------------------------------------------------------------
# 2. QUESTIONS
# ----------------------------------------------------------------------------
QUESTIONS = {
    "month_up": dict(ask="Will the share price rise next month?", yes="rise", no="fall", kind="daily", feats=_DAILY),
    "month_wild": dict(ask="Will next month be bumpier than usual?", yes="be bumpy", no="be calm", kind="daily", feats=_DAILY),
    "year_up": dict(ask="Will the share price rise next financial year?", yes="rise", no="fall", kind="yearly", feats=_YEARLY + ["pb"]),
    "year_roa": dict(ask="Will the bank become more profitable next year?", yes="improve", no="slip", kind="yearly", feats=_YEARLY),
}


def load_fundamentals(path=FUND_CSV) -> pd.DataFrame:
    return pd.read_csv(path).sort_values(["bank", "fy"]).reset_index(drop=True)


def yearly_table(fund: pd.DataFrame, q: str) -> pd.DataFrame:
    """One row per bank per year. The clues are this year's; the answer is what happened the year after."""
    d = fund.copy()
    g = d.groupby("bank")
    after = g["ret"].shift(-1) if q == "year_up" else g["roa"].shift(-1) - d["roa"]
    d["target"] = (after > 0).astype(float).where(after.notna())
    d["when"] = d["fy"]
    return d.dropna(subset=QUESTIONS[q]["feats"])[["bank", "when", "target"] + QUESTIONS[q]["feats"]]


def price_features(p: pd.Series) -> pd.DataFrame:
    """Clues for each day, using only prices up to that day."""
    r = p.pct_change()
    up = r.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-r.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    vol = r.rolling(MONTH).std() * np.sqrt(252)
    return pd.DataFrame({
        "ret_1m": p.pct_change(MONTH), "ret_3m": p.pct_change(3 * MONTH), "ret_6m": p.pct_change(6 * MONTH),
        "vol_1m": vol, "vol_ratio": vol / vol.rolling(252, min_periods=126).median(),
        "rsi": 100 - 100 / (1 + up / dn.replace(0, np.nan)),
        "sma_gap": p / p.rolling(50).mean() - 1, "from_high": p / p.rolling(6 * MONTH).max() - 1,
    })


def daily_table(prices: pd.DataFrame, q: str) -> pd.DataFrame:
    """One row per bank per trading day. The answer looks exactly one month (21 trading days) ahead."""
    out = []
    for b in prices.columns:
        p = prices[b].dropna()
        f = price_features(p)
        if q == "month_up":
            ahead = p.shift(-MONTH) / p - 1
            y = (ahead > 0).astype(float).where(ahead.notna())
        else:
            vol = p.pct_change().rolling(MONTH).std() * np.sqrt(252)
            ahead, usual = vol.shift(-MONTH), vol.rolling(252, min_periods=126).median()
            y = (ahead > usual).astype(float).where(ahead.notna())
        f["target"], f["bank"], f["when"] = y, b, f.index
        out.append(f.dropna(subset=_DAILY))
    return pd.concat(out, ignore_index=True)[["bank", "when", "target"] + _DAILY]


# ----------------------------------------------------------------------------
# 3. MODELS — kept small on purpose, because big models memorise small data
# ----------------------------------------------------------------------------
def make_model(name: str, kind: str):
    big = kind == "daily"
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if name == "Decision tree":
        return DecisionTreeClassifier(max_depth=3 if big else 2, min_samples_leaf=100 if big else 4, random_state=0)
    return RandomForestClassifier(n_estimators=150 if big else 300, max_depth=5 if big else 3,
                                  min_samples_leaf=40 if big else 3, random_state=0, n_jobs=1)


# ----------------------------------------------------------------------------
# 4. WALK-FORWARD TEST
# ----------------------------------------------------------------------------
def _folds(when: pd.Series, kind: str):
    """(rows to learn from, rows to predict). The past always comes before the future."""
    if kind == "yearly":
        for y in sorted(when.unique()):
            yield when < y, when == y
        return
    days = np.sort(when.unique())
    cuts = np.linspace(len(days) * 0.4, len(days), 6).astype(int)
    for a, b in zip(cuts[:-1], cuts[1:]):
        # Skip a month between learning and testing: those answers would overlap with the test period
        yield when < days[max(a - MONTH, 0)], (when >= days[a]) & (when <= days[b - 1])


def _tree_nodes(tree, feats) -> list:
    t, out = tree.tree_, []

    def walk(i, depth, lo, hi, parent, side):
        share = float(t.value[i][0][-1] / t.value[i][0].sum())
        leaf = t.children_left[i] == -1
        out.append(dict(id=int(i), depth=depth, x=(lo + hi) / 2, parent=parent, side=side, leaf=bool(leaf), yes=share,
                        n=int(t.n_node_samples[i]), feat=None if leaf else feats[t.feature[i]], cut=float(t.threshold[i])))
        if not leaf:
            walk(t.children_left[i], depth + 1, lo, (lo + hi) / 2, int(i), "yes")
            walk(t.children_right[i], depth + 1, (lo + hi) / 2, hi, int(i), "no")

    walk(0, 0, 0.0, 1.0, None, None)
    return out


def answer(q: str, fund: pd.DataFrame, prices: pd.DataFrame | None = None) -> dict | None:
    """Test all three models on one question, then ask each of them about today.

    Returns None when there isn't enough history to learn from."""
    spec = QUESTIONS[q]
    kind, feats = spec["kind"], spec["feats"]
    d = yearly_table(fund, q) if kind == "yearly" else daily_table(prices, q)
    if d.empty:
        return None
    known = d.dropna(subset=["target"]).reset_index(drop=True)
    X, y = known[feats], known["target"].astype(int)
    need = 8 if kind == "yearly" else 300
    if len(known) < need * 2 or y.nunique() < 2:
        return None

    guess = {m: pd.Series(np.nan, known.index) for m in MODELS}
    for learn, test in _folds(known["when"], kind):
        if learn.sum() < need or y[learn].nunique() < 2 or not test.any():
            continue
        for m in MODELS:
            guess[m][test] = make_model(m, kind).fit(X[learn], y[learn]).predict_proba(X[test])[:, 1]
    done = guess[MODELS[0]].notna()
    if done.sum() < 10:
        return None
    yt = y[done]
    # The bar to clear is strict: always giving whichever single answer turned out to be right more often
    base = float(max(yt.mean(), 1 - yt.mean()))
    rows = {}
    for m in MODELS:
        p = guess[m][done]
        hit = (p >= 0.5).astype(int)
        acc = float((hit == yt).mean())
        auc = float(roc_auc_score(yt, p)) if yt.nunique() > 1 else np.nan
        rows[m] = {"accuracy": acc, "base": base, "auc": auc,
                   "tp": int(((hit == 1) & (yt == 1)).sum()), "fp": int(((hit == 1) & (yt == 0)).sum()),
                   "fn": int(((hit == 0) & (yt == 1)).sum()), "tn": int(((hit == 0) & (yt == 0)).sum()),
                   "passed": bool(acc - base >= 0.03 and auc >= 0.55)}

    # Learn from everything that is known, then predict the period that hasn't finished yet
    latest = d.sort_values("when").groupby("bank").tail(1).set_index("bank")
    fit = {m: make_model(m, kind).fit(X, y) for m in MODELS}
    probs = pd.DataFrame({m: fit[m].predict_proba(latest[feats])[:, 1] for m in MODELS}, index=latest.index)
    path = {b: [int(i) for i in fit["Decision tree"].decision_path(latest.loc[[b], feats]).indices] for b in latest.index}
    tests = pd.DataFrame(rows).T
    return {
        "tests": tests, "trusted": bool(tests["passed"].sum() >= 2), "probs": probs, "latest": latest,
        "n_learn": len(known), "n_test": int(done.sum()), "share_yes": float(y.mean()),
        "test_from": known["when"][done].min(), "test_to": known["when"][done].max(),
        "importance": pd.Series(fit["Random forest"].feature_importances_, feats),
        "coef": pd.Series(fit["Logistic regression"][-1].coef_[0], feats),
        "tree": _tree_nodes(fit["Decision tree"], feats), "path": path,
    }


# ----------------------------------------------------------------------------
# 5. ADVICE
# ----------------------------------------------------------------------------
BUY_AT, SELL_AT = 0.25, -0.25
STYLES = {
    "A balance of everything": {},
    "Safety first": {"Bank health": 2.0},
    "Finding a bargain": {"Price tag": 2.0},
    "Riding the trend": {"Trend": 2.0},
}


def health_checks(h: pd.DataFrame) -> list:
    """Four yes/no style checks on the latest accounts: (what, score, sentence)."""
    a, prev = h.iloc[-1], h.iloc[-2]
    grade = lambda good, bad: 1 if good else -1 if bad else 0
    grew = a["net_profit"] > prev["net_profit"]
    return [
        ("Bad loans", grade(a["gnpa"] < 3, a["gnpa"] > 6), f"{a['gnpa']:.1f} of every 100 rupees lent is a bad loan"),
        ("Safety capital", grade(a["crar"] > 14, a["crar"] < 11.5), f"CRAR is {a['crar']:.1f}%, against the 11.5% banks need"),
        ("Profitability", grade(a["roa"] >= 1, a["roa"] < 0.5), f"it earns {a['roa']:.2f}% a year on its assets"),
        ("Profit growth", 1 if grew else -1, f"profit {'grew' if grew else 'fell'} in FY{int(a['fy'])}"),
    ]


def price_rank(pb_now: float, history: pd.Series) -> float:
    """Share of past years when this bank was cheaper than it is now. 0 = never cheaper, 1 = never dearer."""
    h = history.dropna()
    return float((h < pb_now).mean()) if len(h) >= 4 and np.isfinite(pb_now) else np.nan


def signals(p: pd.Series, h: pd.DataFrame | None, pb_now: float, year: dict | None, month: dict | None, bank: str) -> list:
    """Five signals from -1 (against buying) to +1 (for buying). A signal with no data has score None."""
    out = []
    rank = price_rank(pb_now, h["pb"]) if h is not None else np.nan
    if np.isfinite(rank):
        n = int(h["pb"].notna().sum())
        out.append(dict(name="Price tag", score=1 - 2 * rank, weight=1.0,
                        why=f"You pay ₹{pb_now:.2f} for each ₹1 of net assets. It was cheaper than this at {round(rank * n)} of the last {n} year-ends."))
    else:
        out.append(dict(name="Price tag", score=None, weight=0.0, why="No valuation history for this bank."))
    if h is not None and len(h) > 1:
        c = health_checks(h)
        good, bad = [s for _, k, s in c if k > 0], [s for _, k, s in c if k < 0]
        why = ("Good: " + "; ".join(good) + ". " if good else "") + ("Weak: " + "; ".join(bad) + "." if bad else "")
        out.append(dict(name="Bank health", score=float(np.mean([k for _, k, _ in c])), weight=1.0, why=why or "Nothing stands out either way."))
    else:
        out.append(dict(name="Bank health", score=None, weight=0.0, why="This bank isn't in the uploaded accounts."))
    p = p.dropna()
    long_, six = p.rolling(200, min_periods=120).mean().iloc[-1], p.iloc[-1] / p.iloc[-min(126, len(p))] - 1
    if np.isfinite(long_):
        above = p.iloc[-1] > long_
        out.append(dict(name="Trend", score=(0.5 if above else -0.5) + (0.5 if six > 0 else -0.5), weight=1.0,
                        why=f"The price is {'above' if above else 'below'} its 200-day average and {'up' if six > 0 else 'down'} {abs(six):.0%} in six months."))
    else:
        out.append(dict(name="Trend", score=None, weight=0.0, why="Not enough price history yet."))
    # Ten years of accounts is little evidence, so even a passed yearly model gets half a vote
    for name, res, w, span in (("ML: next year", year, 0.5, "this financial year"), ("ML: next month", month, 1.0, "the next month")):
        if res is None or bank not in res["probs"].index:
            out.append(dict(name=name, score=None, weight=0.0, why="Not enough data for the models to learn from."))
            continue
        pr = float(res["probs"].loc[bank].mean())
        ok = res["trusted"]
        out.append(dict(name=name, score=float(np.clip((pr - 0.5) / 0.2, -1, 1)), weight=w if ok else 0.0, prob=pr,
                        why=f"The three models average a {pr:.0%} chance of a rise over {span}. "
                            + ("At least two of them beat plain guessing in testing, so this counts." if ok
                               else "They did not beat plain guessing in testing, so this is shown but not counted.")))
    return out


def verdict(sig: list, owns: bool, style: str, horizon: str) -> dict:
    """Weighted average of the signals, then a plain-language call."""
    boost = STYLES.get(style, {})
    used = [(s["score"], s["weight"] * boost.get(s["name"], 1.0)) for s in sig if s["score"] is not None and s["weight"] > 0]
    total = sum(w for _, w in used)
    raw = sum(s * w for s, w in used) / total if total else 0.0
    soon = horizon == "Under 1 year"
    score = raw - (0.25 if soon else 0.0)
    call = "good" if score >= BUY_AT else "bad" if score <= SELL_AT else "mid"
    text = {
        (False, "good"): ("Buy, but in parts", "More signals are for this share than against it."),
        (False, "mid"): ("Wait and watch", "The signals disagree, so there is no hurry to buy."),
        (False, "bad"): ("Stay away for now", "More signals are against this share than for it."),
        (True, "good"): ("Keep it", "More signals are for this share than against it."),
        (True, "mid"): ("Keep it, don't add more", "The signals disagree, so there is no strong reason to buy more or sell."),
        (True, "bad"): ("Think about selling a part", "More signals are against this share than for it."),
    }[(owns, call)]
    return dict(call=call, title=text[0], line=text[1], score=score, raw=raw, soon=soon, total=total,
                weights={s["name"]: s["weight"] * boost.get(s["name"], 1.0) for s in sig})


def risk_facts(p: pd.Series) -> dict:
    p = p.dropna()
    m = p.pct_change(MONTH).dropna()
    return dict(worst=float((p / p.cummax() - 1).min()), bad_month=float(m.quantile(0.05)),
                vol=float(p.pct_change().std() * np.sqrt(252)), years=(p.index[-1] - p.index[0]).days / 365.25)


# ----------------------------------------------------------------------------
# 6. NUMBERS THAT MATTER — which figures were good clues for each goal
# ----------------------------------------------------------------------------
# column: (name, how to print it, which way is better for you: 1 high, -1 low, 0 neither, what it means)
CLUES = {
    "gnpa": ("Bad loans (gross NPA)", "{:.1f}%", -1, "Share of all loans that borrowers have stopped repaying."),
    "nnpa": ("Bad loans not yet covered (net NPA)", "{:.2f}%", -1, "Bad loans left after the money already set aside for them."),
    "crar": ("Safety capital (CRAR)", "{:.1f}%", 1, "The bank's own money kept to absorb losses. Banks need about 11.5%."),
    "roa": ("Profit on assets (ROA)", "{:.2f}%", 1, "Profit for each ₹100 of everything the bank holds. About 1% is good."),
    "roe": ("Profit on owners' money (ROE)", "{:.1f}%", 1, "Profit for each ₹100 that belongs to shareholders."),
    "nim": ("Net interest margin", "{:.2f}%", 1, "The gap between interest earned on loans and interest paid on deposits."),
    "cost_income": ("Cost-to-income", "{:.0f}%", -1, "What the bank spends to earn each ₹100. Lower means it is run more tightly."),
    "growth": ("Loan growth", "{:+.0f}%", 1, "How fast lending grew over the year. Very fast growth can bring bad loans later."),
    "ldr": ("Loan-to-deposit", "{:.0f}%", 0, "How much of its deposits the bank has lent out. Both very high and very low can be a problem."),
    "lcr": ("Cash cushion (LCR)", "{:.0f}%", 0, "Cash-like assets against a month of heavy withdrawals. It must stay above 100%."),
    "pb": ("Price-to-book (P/B)", "{:.2f}", -1, "The price you pay for each ₹1 of net assets. Lower is cheaper."),
    "ret": ("Share return, last year", "{:+.0f}%", 0, "How the share did over the past year. A big rise can also mean it is now expensive."),
    "vol": ("Price swings (volatility)", "{:.0f}%", -1, "How much the share price jumps around in a year."),
}
# goal: (column to predict, what a high value means, what a low value means)
GOALS = {
    "Higher returns": ("ret", "a higher share return", "a lower share return"),
    "Safety first": ("roa", "a healthier, more profitable bank", "a weaker bank"),
    "A smoother ride": ("vol", "bigger price swings", "calmer prices"),
}
TIERS = ["Look here first", "Check these too", "Less important"]


def clue_strength(fund: pd.DataFrame, goal: str) -> pd.DataFrame:
    """How closely each figure in one year went with the goal in the next year.

    Spearman rank correlation: 0 means no link, 1 or -1 means a perfect one. low/high show the
    range when any single year is left out, so one unusual year can't create a clue unnoticed."""
    d = fund.copy()
    g = d.groupby("bank")
    d["growth"] = (d["advances"] / g["advances"].shift(1) - 1) * 100
    d["_next"] = g[GOALS[goal][0]].shift(-1)
    rows = {}
    for c in CLUES:
        x = d[["fy", c, "_next"]].dropna()
        link = lambda t: float(t[c].corr(t["_next"], method="spearman"))
        r, each = link(x), [link(x[x["fy"] != y]) for y in x["fy"].unique()]
        size = round(abs(r), 2)
        rows[c] = {"link": r, "size": size, "n": len(x), "low": min(each), "high": max(each),
                   "tier": 0 if size >= 0.5 else 1 if size >= 0.3 else 2}
    return pd.DataFrame(rows).T.sort_values(["tier", "size"], ascending=[True, False])
