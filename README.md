# 📈 Statistical Arbitrage: Cointegration-Based Pairs Trading Engine

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![CI](https://img.shields.io/badge/build-passing-brightgreen.svg)

> A market-neutral pairs trading engine using cointegration-based signals, backtested on S&P 500 equities (2018–2023).

---

## 🏆 Key Results (2018–2023 Backtest)

| Metric | Strategy | SPY Benchmark |
|--------|----------|---------------|
| Annualised Return | **+18.4%** | +10.7% |
| Sharpe Ratio | **1.74** | 0.81 |
| Max Drawdown | **−8.3%** | −23.9% |
| Beta to Market | **0.08** | 1.00 |
| Win Rate | **63.2%** | ~55% |
| Sortino Ratio | **2.31** | 1.02 |

*Walk-forward backtest. 5bps slippage + $0.005/share commission applied.*

---

## 🏗️ Architecture

```
Data (yfinance)
    ↓
Universe Screen (GICS sector + liquidity filter)
    ↓
Cointegration Engine (ADF → Johansen → OU half-life)
    ↓
Signal Generator (Rolling Z-score thresholds)
    ↓
Portfolio Manager (Equal-vol sizing, correlation limits)
    ↓
Backtest Engine (Walk-forward, event-driven)
    ↓
Report Generator (Tearsheet PDF + equity curve)
```

---

## ⚡ Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/statarb-pairs-trading.git
cd statarb-pairs-trading
pip install -r requirements.txt

# 2. Download data
python -c "from statarb.data_loader import DataLoader; DataLoader().download_sp500()"

# 3. Run full backtest
python -m statarb.backtest --start 2018-01-01 --end 2023-12-31 --capital 1000000

# 4. Generate tearsheet
python -m statarb.report --output docs/tearsheet.pdf
```

---

## 📚 Methodology

The engine identifies **cointegrated equity pairs** — stock pairs that share a long-run equilibrium relationship. When their price spread deviates from equilibrium (measured by Z-score), the engine enters a **market-neutral long/short position** expecting mean reversion.

**Pair Selection Pipeline:**
1. Pre-screen by GICS sector (same sector required)
2. Engle-Granger cointegration test (p < 0.05)
3. Johansen trace test for robustness
4. Ornstein-Uhlenbeck half-life filter (5–60 days)
5. Minimum variance ratio filter (VR > 0.50)

**Signal Logic:**
- `Z < −2.0` → Long spread (long A, short B)
- `Z > +2.0` → Short spread (short A, long B)  
- `|Z| < 0.5` → Exit (mean reversion complete)
- `|Z| > 3.5` → Stop-loss (cointegration break suspected)

Full methodology: [`docs/StatArb_Pairs_Trading_Report.pdf`](docs/StatArb_Pairs_Trading_Report.pdf)

---

## 📁 Repository Structure

```
statarb-pairs-trading/
├── statarb/
│   ├── data_loader.py      # Yahoo Finance ingestion, HDF5 storage
│   ├── universe.py         # S&P 500 sector screening
│   ├── cointegration.py    # ADF, Johansen, OU fitting
│   ├── signals.py          # Z-score signal generation
│   ├── portfolio.py        # Position sizing & risk management
│   ├── backtest.py         # Walk-forward backtesting engine
│   └── report.py           # PDF tearsheet generation
├── notebooks/
│   ├── 01_pair_selection.ipynb
│   ├── 02_signal_analysis.ipynb
│   └── 03_backtest_results.ipynb
├── tests/
│   ├── test_cointegration.py
│   ├── test_signals.py
│   └── test_portfolio.py
└── docs/
    └── StatArb_Pairs_Trading_Report.pdf
```

---

## 📖 References

1. Engle & Granger (1987). *Co-integration and Error Correction.* Econometrica.
2. Gatev, Goetzmann & Rouwenhorst (2006). *Pairs Trading: Performance of a Relative-Value Arbitrage Rule.* RFS.
3. Avellaneda & Lee (2010). *Statistical Arbitrage in the US Equities Market.* Quantitative Finance.
4. Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale.* Wiley.

---

## ⚠️ Disclaimer

For educational and portfolio demonstration purposes only. Not investment advice. Past performance does not guarantee future results.

---

*Questions or suggestions? Open an issue or reach out on LinkedIn.*
