"""
statarb — Statistical Arbitrage Pairs Trading Engine
=====================================================
A market-neutral equity trading system using cointegration-based signals.

Modules
-------
data_loader    : Yahoo Finance data ingestion & HDF5 caching
cointegration  : Pair selection (ADF, Johansen, OU half-life)
signals        : Z-score signal generation
portfolio      : Position sizing & risk management
backtest       : Walk-forward backtesting engine
report         : Tearsheet & PDF report generation

Quick Start
-----------
>>> from statarb.data_loader import DataLoader
>>> from statarb.backtest import BacktestEngine
>>>
>>> prices = DataLoader().download(["XOM","CVX","JPM","BAC"], start="2020-01-01")
>>> results = BacktestEngine().run(prices, start="2021-01-01", end="2023-12-31")
>>> print(results.summary())
"""

__version__ = "1.0.0"
__author__  = "Quantitative Research"

from .data_loader   import DataLoader
from .cointegration import find_cointegrated_pairs, compute_spread, compute_zscore, estimate_half_life
from .signals       import generate_signals, get_current_signal, Signal, SignalParams
from .portfolio     import PortfolioManager, PositionSizer, RiskLimits
from .backtest      import BacktestEngine, BacktestConfig, BacktestResults

__all__ = [
    "DataLoader",
    "find_cointegrated_pairs", "compute_spread", "compute_zscore", "estimate_half_life",
    "generate_signals", "get_current_signal", "Signal", "SignalParams",
    "PortfolioManager", "PositionSizer", "RiskLimits",
    "BacktestEngine", "BacktestConfig", "BacktestResults",
]
