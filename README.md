# 🏦 Bank Stocks – Financial Analytics App

Streamlit app for the Financial Analytics project: **Portfolio Optimisation, ARDL and Algorithmic Trading** on four Indian bank stocks, for both **1-year and 5-year** daily price data.

## Features
| Tab | Contents |
|---|---|
| 🏠 Overview | Project summary, key metrics, method notes |
| 📈 Data & EDA | Price charts (rebased/actual), risk-return table, correlation heat-map, return distribution, drawdowns, CSV download |
| 🧮 Portfolio Optimisation | Max Sharpe, Min Variance, Equal Weight · efficient frontier + Monte Carlo · weight caps · growth of ₹1 |
| 📉 ARDL Model | ADF stationarity tests · automatic lag selection (AIC/BIC/HQIC) · coefficients · actual vs fitted · diagnostics · bounds test for cointegration |
| 🤖 Algorithmic Trading | SMA crossover, MACD, RSI, Bollinger Bands · buy/sell signals · equity & drawdown curves · trade log · strategy × bank scoreboard · SMA parameter grid |
| ⚖️ 1Y vs 5Y | All three analyses side by side for both windows |

Switch between **1 Year** and **5 Years** in the sidebar; every tab recalculates.

## Files
```
app.py            Streamlit user interface
analytics.py      All calculations (portfolio, ARDL, backtests)
fetch_data.py     Saves 5Y prices to data/prices_5y.csv (backup data)
requirements.txt  Python packages for Streamlit Cloud
.streamlit/       Theme settings
data/             Bundled price CSV
```

## Run locally
```bash
pip install -r requirements.txt
python fetch_data.py        # creates data/prices_5y.csv
streamlit run app.py
```

## Change the banks
Edit `DEFAULT_TICKERS` in `app.py` and `TICKERS` in `fetch_data.py` (NSE tickers end in `.NS`), or type them in the sidebar.
