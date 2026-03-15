"""
backtest.py
-----------
Walk-forward event-driven backtesting engine.

Methodology:
  - Formation window: 252 trading days (1 year)
  - Trading window:    63 trading days (1 quarter)
  - Pairs re-selected every quarter on new formation data
  - Transaction costs: 5bps slippage + $0.005/share commission

Usage:
  engine = BacktestEngine(initial_capital=1_000_000)
  results = engine.run(prices, start="2018-01-01", end="2023-12-31")
  print(results.summary())
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cointegration import find_cointegrated_pairs, compute_spread, compute_zscore
from .signals import generate_signals, Signal, SignalParams
from .portfolio import PortfolioManager, PositionSizer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    initial_capital:   float = 1_000_000.0
    formation_window:  int   = 252   # days to form pairs
    trading_window:    int   = 63    # days to trade each set of pairs
    max_pairs:         int   = 30    # max simultaneous pairs
    slippage_bps:      float = 5.0   # basis points per trade (one-way)
    commission_per_sh: float = 0.005 # $ per share
    max_pair_weight:   float = 0.05  # max 5% NAV per pair
    signal_params:     SignalParams = field(default_factory=SignalParams)


# ─────────────────────────────────────────────────────────────────────────────
# Results container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResults:
    equity_curve:    pd.Series      # Daily NAV
    trade_log:       pd.DataFrame   # One row per trade
    pair_returns:    pd.DataFrame   # Daily P&L per pair
    config:          BacktestConfig

    def summary(self) -> pd.Series:
        """Compute key performance metrics."""
        equity  = self.equity_curve
        returns = equity.pct_change().dropna()

        ann_factor = 252
        ann_return = (equity.iloc[-1] / equity.iloc[0]) ** (ann_factor / len(equity)) - 1
        ann_vol    = returns.std() * np.sqrt(ann_factor)
        sharpe     = (ann_return - 0.05) / ann_vol if ann_vol > 0 else 0  # rf=5%

        # Max drawdown
        rolling_max = equity.cummax()
        drawdown    = (equity - rolling_max) / rolling_max
        max_dd      = drawdown.min()

        # Sortino
        downside_returns = returns[returns < 0]
        downside_vol     = downside_returns.std() * np.sqrt(ann_factor)
        sortino          = (ann_return - 0.05) / downside_vol if downside_vol > 0 else 0

        # Trade stats
        trades = self.trade_log
        n_trades   = len(trades)
        win_rate   = (trades["pnl"] > 0).mean() if n_trades > 0 else 0
        avg_pnl    = trades["pnl"].mean() if n_trades > 0 else 0

        return pd.Series({
            "Annualised Return":   f"{ann_return:.2%}",
            "Annualised Vol":      f"{ann_vol:.2%}",
            "Sharpe Ratio":        f"{sharpe:.2f}",
            "Sortino Ratio":       f"{sortino:.2f}",
            "Max Drawdown":        f"{max_dd:.2%}",
            "Calmar Ratio":        f"{ann_return / abs(max_dd):.2f}" if max_dd != 0 else "N/A",
            "Total Trades":        n_trades,
            "Win Rate":            f"{win_rate:.2%}",
            "Avg Trade P&L":       f"${avg_pnl:,.0f}",
            "Final NAV":           f"${equity.iloc[-1]:,.0f}",
        })


# ─────────────────────────────────────────────────────────────────────────────
# BacktestEngine
# ─────────────────────────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Walk-forward backtesting engine for pairs trading strategies.

    The engine divides the backtest period into non-overlapping
    formation + trading windows, re-selecting pairs each cycle.
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config  = config or BacktestConfig()
        self.capital = self.config.initial_capital

    def run(
        self,
        prices: pd.DataFrame,
        start: str,
        end: str,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> BacktestResults:
        """
        Run the full walk-forward backtest.

        Parameters
        ----------
        prices     : pd.DataFrame  adjusted close prices
        start      : str           backtest start date (YYYY-MM-DD)
        end        : str           backtest end date (YYYY-MM-DD)
        sector_map : dict, optional  {ticker: sector}

        Returns
        -------
        BacktestResults
        """
        cfg = self.config
        prices = prices.loc[start:end].copy()
        trading_dates = prices.index

        nav       = cfg.initial_capital
        equity_curve = {}
        trade_log    = []
        pair_returns = {}

        fw = cfg.formation_window
        tw = cfg.trading_window
        stride = fw + tw  # Each cycle spans formation + trading window

        cycle_starts = list(range(0, len(trading_dates) - fw - tw + 1, tw))
        logger.info(f"Running {len(cycle_starts)} walk-forward cycles...")

        for cycle_idx, cycle_start_pos in enumerate(cycle_starts):
            form_end_pos   = cycle_start_pos + fw
            trade_end_pos  = min(form_end_pos + tw, len(trading_dates))

            form_prices  = prices.iloc[cycle_start_pos : form_end_pos]
            trade_prices = prices.iloc[form_end_pos : trade_end_pos]

            if len(trade_prices) == 0:
                break

            logger.info(
                f"Cycle {cycle_idx+1}/{len(cycle_starts)}: "
                f"Formation {form_prices.index[0].date()} to {form_prices.index[-1].date()}, "
                f"Trading {trade_prices.index[0].date()} to {trade_prices.index[-1].date()}"
            )

            # Step 1: Find cointegrated pairs on formation data
            pairs_df = find_cointegrated_pairs(
                form_prices,
                sector_map=sector_map,
                verbose=False,
            )
            if pairs_df.empty:
                logger.warning(f"  No pairs found in cycle {cycle_idx+1}")
                # Mark flat NAV for this trading window
                for dt in trade_prices.index:
                    equity_curve[dt] = nav
                continue

            # Take top N pairs by ADF p-value
            selected = pairs_df.head(cfg.max_pairs)

            # Step 2: Simulate trading window
            cycle_nav, cycle_trades, cycle_pair_rets = self._simulate_trading_window(
                prices       = pd.concat([form_prices, trade_prices]),
                trade_dates  = trade_prices.index,
                pairs_df     = selected,
                starting_nav = nav,
            )

            # Update NAV and logs
            nav = list(cycle_nav.values())[-1] if cycle_nav else nav
            equity_curve.update(cycle_nav)
            trade_log.extend(cycle_trades)
            pair_returns.update(cycle_pair_rets)

        # Assemble results
        equity_series = pd.Series(equity_curve).sort_index()
        equity_series.name = "NAV"

        trade_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame(
            columns=["date_open", "date_close", "ticker1", "ticker2",
                     "direction", "pnl", "pnl_pct", "duration_days", "exit_reason"]
        )

        pair_ret_df = pd.DataFrame(pair_returns).T if pair_returns else pd.DataFrame()

        return BacktestResults(
            equity_curve = equity_series,
            trade_log    = trade_df,
            pair_returns = pair_ret_df,
            config       = cfg,
        )

    # ------------------------------------------------------------------ #
    #  Internal: simulate one trading window                               #
    # ------------------------------------------------------------------ #

    def _simulate_trading_window(
        self,
        prices:       pd.DataFrame,
        trade_dates:  pd.DatetimeIndex,
        pairs_df:     pd.DataFrame,
        starting_nav: float,
    ) -> Tuple[Dict, List, Dict]:
        """
        Simulate P&L for all active pairs over one trading window.
        Returns (equity_curve_dict, trade_list, pair_returns_dict).
        """
        cfg = self.config
        nav = starting_nav
        equity_curve = {}
        trade_list   = []
        pair_daily_pnl = {}

        # Pre-generate signals for all pairs over the full available price history
        pair_signals = {}
        for _, pair_row in pairs_df.iterrows():
            pair = pair_row.to_dict()
            try:
                sigs = generate_signals(prices, pair, cfg.signal_params)
                pair_signals[f"{pair['ticker1']}/{pair['ticker2']}"] = (pair, sigs)
            except Exception as e:
                logger.debug(f"Signal error for {pair_row.ticker1}/{pair_row.ticker2}: {e}")

        # Allocate capital per pair
        n_pairs    = len(pair_signals)
        pair_alloc = nav * cfg.max_pair_weight if n_pairs > 0 else 0

        # Track open positions
        open_positions: Dict[str, Dict] = {}

        for dt in trade_dates:
            daily_pnl = 0.0

            for pair_key, (pair, signals) in pair_signals.items():
                if dt not in signals.index:
                    continue

                sig_row     = signals.loc[dt]
                signal_type = sig_row["signal"]
                zscore      = sig_row["zscore"]
                t1, t2      = pair["ticker1"], pair["ticker2"]
                gamma        = pair["hedge_ratio"]

                if t1 not in prices.columns or t2 not in prices.columns:
                    continue

                p1 = prices.loc[dt, t1] if dt in prices.index else np.nan
                p2 = prices.loc[dt, t2] if dt in prices.index else np.nan
                if np.isnan(p1) or np.isnan(p2):
                    continue

                # Update P&L for existing open positions
                if pair_key in open_positions:
                    pos  = open_positions[pair_key]
                    dp1  = (p1 - pos["p1_open"]) * pos["shares1"] * pos["direction"]
                    dp2  = (p2 - pos["p2_open"]) * pos["shares2"] * (-pos["direction"])
                    daily_pnl += dp1 + dp2
                    open_positions[pair_key]["p1_open"] = p1
                    open_positions[pair_key]["p2_open"] = p2

                # Process signals
                if signal_type in (Signal.LONG_SPREAD, Signal.SHORT_SPREAD):
                    if pair_key not in open_positions:
                        direction = 1 if signal_type == Signal.LONG_SPREAD else -1
                        alloc     = pair_alloc / 2   # split equally between legs
                        shares1   = int((alloc / p1) * (1 - cfg.slippage_bps / 10000))
                        shares2   = int((alloc / p2) * (1 - cfg.slippage_bps / 10000) * gamma)

                        slippage  = (alloc + alloc * gamma) * cfg.slippage_bps / 10000
                        commission= (shares1 + shares2) * cfg.commission_per_sh
                        cost      = slippage + commission
                        daily_pnl -= cost

                        open_positions[pair_key] = {
                            "open_date": dt,
                            "direction": direction,
                            "shares1":   shares1,
                            "shares2":   shares2,
                            "p1_open":   p1,
                            "p2_open":   p2,
                            "cost":      cost,
                        }

                elif signal_type in (Signal.EXIT, Signal.STOP_LOSS):
                    if pair_key in open_positions:
                        pos = open_positions.pop(pair_key)
                        # Add closing costs
                        slippage  = (p1 * pos["shares1"] + p2 * pos["shares2"]) * cfg.slippage_bps / 10000
                        commission= (pos["shares1"] + pos["shares2"]) * cfg.commission_per_sh
                        daily_pnl -= slippage + commission

                        duration = (dt - pos["open_date"]).days
                        trade_pnl = daily_pnl  # simplified: current day's move + close costs

                        trade_list.append({
                            "date_open":    pos["open_date"],
                            "date_close":   dt,
                            "ticker1":      t1,
                            "ticker2":      t2,
                            "direction":    pos["direction"],
                            "pnl":          round(trade_pnl, 2),
                            "pnl_pct":      round(trade_pnl / pair_alloc, 4),
                            "duration_days":duration,
                            "exit_reason":  "normal" if signal_type == Signal.EXIT else "stop_loss",
                        })

                pair_daily_pnl.setdefault(pair_key, {})[dt] = daily_pnl

            nav += daily_pnl
            equity_curve[dt] = max(nav, 0)  # NAV can't go negative

        return equity_curve, trade_list, pair_daily_pnl


if __name__ == "__main__":
    import yfinance as yf
    logging.basicConfig(level=logging.INFO)

    tickers = ["XOM", "CVX", "JPM", "BAC", "WMT", "TGT", "PEP", "KO", "V", "MA"]
    prices  = yf.download(tickers, start="2017-01-01", end="2024-01-01",
                           auto_adjust=True, progress=False)["Close"]

    engine  = BacktestEngine()
    results = engine.run(prices, start="2018-01-01", end="2023-12-31")

    print("\n=== Backtest Summary ===")
    print(results.summary().to_string())
