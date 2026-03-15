"""
signals.py
----------
Z-score based signal generator for pairs trading.

Generates entry/exit signals from rolling Z-score of the spread:
  - Entry Long  (buy spread): Z < -ENTRY_THRESHOLD
  - Entry Short (sell spread): Z > +ENTRY_THRESHOLD
  - Exit: |Z| < EXIT_THRESHOLD
  - Stop-Loss: |Z| > STOP_THRESHOLD
"""

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cointegration import compute_spread, compute_zscore

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Signal types & parameters
# ─────────────────────────────────────────────────────────────────────────────

class Signal(Enum):
    LONG_SPREAD  = auto()   # Long A, Short B  (spread is cheap)
    SHORT_SPREAD = auto()   # Short A, Long B  (spread is expensive)
    EXIT         = auto()   # Close position
    STOP_LOSS    = auto()   # Emergency exit
    HOLD         = auto()   # No action
    NO_POSITION  = auto()   # Flat, no signal


@dataclass
class SignalParams:
    entry_threshold:  float = 2.0    # |Z| to enter trade
    exit_threshold:   float = 0.5    # |Z| to exit (mean reversion complete)
    stop_threshold:   float = 3.5    # |Z| to stop-loss (regime break)
    zscore_window:    int   = 60     # Rolling window for Z-score calculation
    min_periods:      int   = 30     # Minimum periods before generating signals
    vol_filter:       bool  = True   # Require spread vol to be in normal range
    vol_window:       int   = 20     # Window for vol filter


@dataclass
class PairSignal:
    """Holds the current signal state for a single pair."""
    ticker1:    str
    ticker2:    str
    signal:     Signal
    zscore:     float
    spread:     float
    hedge_ratio:float
    timestamp:  pd.Timestamp
    confidence: float = 1.0   # Optional: signal quality score 0-1


# ─────────────────────────────────────────────────────────────────────────────
# Signal generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_signals(
    prices: pd.DataFrame,
    pair: Dict,
    params: Optional[SignalParams] = None,
) -> pd.DataFrame:
    """
    Generate full time-series of trading signals for one pair.

    Parameters
    ----------
    prices : pd.DataFrame   OHLCV prices, indexed by date
    pair   : dict           from cointegration.find_cointegrated_pairs()
                            must contain: ticker1, ticker2, hedge_ratio
    params : SignalParams   signal parameters

    Returns
    -------
    pd.DataFrame  columns: spread, zscore, signal, position
                  index: DatetimeIndex
    """
    if params is None:
        params = SignalParams()

    t1  = pair["ticker1"]
    t2  = pair["ticker2"]
    gamma = pair["hedge_ratio"]

    if t1 not in prices.columns or t2 not in prices.columns:
        raise ValueError(f"Tickers {t1}, {t2} not found in prices DataFrame.")

    # Compute spread and Z-score
    spread = compute_spread(prices, t1, t2, gamma)
    zscore = compute_zscore(spread, window=params.zscore_window)

    # Build signal DataFrame
    signals = pd.DataFrame({
        "spread": spread,
        "zscore": zscore,
    }, index=spread.index)

    signals["signal"]   = Signal.NO_POSITION
    signals["position"] = 0  # +1 = long spread, -1 = short spread, 0 = flat

    # State machine: track current position
    current_position = 0

    for i, (ts, row) in enumerate(signals.iterrows()):
        if i < params.min_periods:
            continue
        z = row["zscore"]
        if np.isnan(z):
            continue

        # Determine new signal based on current position
        if current_position == 0:
            # Flat — look for entry
            if z < -params.entry_threshold:
                signals.at[ts, "signal"]   = Signal.LONG_SPREAD
                signals.at[ts, "position"] = 1
                current_position = 1
            elif z > params.entry_threshold:
                signals.at[ts, "signal"]   = Signal.SHORT_SPREAD
                signals.at[ts, "position"] = -1
                current_position = -1
            else:
                signals.at[ts, "signal"]   = Signal.NO_POSITION
                signals.at[ts, "position"] = 0

        elif current_position == 1:
            # Long spread — look for exit or stop
            if z > -params.exit_threshold:
                signals.at[ts, "signal"]   = Signal.EXIT
                signals.at[ts, "position"] = 0
                current_position = 0
            elif z < -params.stop_threshold:
                signals.at[ts, "signal"]   = Signal.STOP_LOSS
                signals.at[ts, "position"] = 0
                current_position = 0
            else:
                signals.at[ts, "signal"]   = Signal.HOLD
                signals.at[ts, "position"] = 1

        elif current_position == -1:
            # Short spread — look for exit or stop
            if z < params.exit_threshold:
                signals.at[ts, "signal"]   = Signal.EXIT
                signals.at[ts, "position"] = 0
                current_position = 0
            elif z > params.stop_threshold:
                signals.at[ts, "signal"]   = Signal.STOP_LOSS
                signals.at[ts, "position"] = 0
                current_position = 0
            else:
                signals.at[ts, "signal"]   = Signal.HOLD
                signals.at[ts, "position"] = -1

    return signals


def get_current_signal(
    prices: pd.DataFrame,
    pair: Dict,
    params: Optional[SignalParams] = None,
) -> PairSignal:
    """
    Get the most recent signal for a pair (for live trading).

    Returns
    -------
    PairSignal dataclass with latest signal state
    """
    signals = generate_signals(prices, pair, params)
    latest  = signals.dropna().iloc[-1]

    return PairSignal(
        ticker1     = pair["ticker1"],
        ticker2     = pair["ticker2"],
        signal      = latest["signal"],
        zscore      = float(latest["zscore"]),
        spread      = float(latest["spread"]),
        hedge_ratio = pair["hedge_ratio"],
        timestamp   = latest.name,
    )


def summarise_signals(
    prices: pd.DataFrame,
    pairs_df: pd.DataFrame,
    params: Optional[SignalParams] = None,
) -> List[PairSignal]:
    """
    Get current signals for all pairs in pairs_df.
    Useful for a daily 'morning report' of active trade ideas.

    Returns
    -------
    list of PairSignal, sorted by |zscore| descending
    """
    results = []
    for _, row in pairs_df.iterrows():
        try:
            sig = get_current_signal(prices, row.to_dict(), params)
            results.append(sig)
        except Exception as e:
            logger.warning(f"Error getting signal for {row.ticker1}/{row.ticker2}: {e}")

    results.sort(key=lambda x: abs(x.zscore), reverse=True)
    return results


if __name__ == "__main__":
    import yfinance as yf
    from .cointegration import find_cointegrated_pairs

    logging.basicConfig(level=logging.INFO)

    tickers = ["XOM", "CVX", "JPM", "BAC", "WMT", "TGT"]
    prices  = yf.download(tickers, start="2020-01-01", end="2023-12-31",
                           auto_adjust=True, progress=False)["Close"]

    pairs_df = find_cointegrated_pairs(prices, same_sector_only=False)
    if not pairs_df.empty:
        pair   = pairs_df.iloc[0].to_dict()
        sigs   = generate_signals(prices, pair)
        trades = sigs[sigs["signal"].isin([Signal.LONG_SPREAD, Signal.SHORT_SPREAD,
                                           Signal.EXIT, Signal.STOP_LOSS])]
        print(f"\nTop pair: {pair['ticker1']} / {pair['ticker2']}")
        print(f"Total signals: {len(trades)}")
        print(trades[["spread", "zscore", "signal"]].tail(10))
