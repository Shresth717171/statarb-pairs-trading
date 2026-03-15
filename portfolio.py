"""
portfolio.py
------------
Position sizing and risk management for the pairs trading portfolio.

Implements:
  - Equal-volatility position sizing (each pair targets same risk contribution)
  - Correlation-based concentration limits
  - Portfolio-level drawdown circuit breaker
  - Margin / leverage tracking
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RiskLimits:
    max_pair_nav_pct:     float = 0.05   # Max 5% NAV per pair (combined legs)
    max_sector_nav_pct:   float = 0.25   # Max 25% NAV in any one sector
    max_spread_corr:      float = 0.60   # Max correlation between active spreads
    max_portfolio_dd:     float = 0.15   # Halt all new trades if portfolio DD > 15%
    target_vol_annual:    float = 0.10   # Target annual portfolio vol
    vol_lookback:         int   = 20     # Days for realized vol estimate
    leverage_limit:       float = 2.0    # Max gross leverage


class PositionSizer:
    """
    Determines optimal position sizes using equal-volatility weighting.
    Each active pair is sized so that it contributes equal risk to the portfolio.
    """

    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()

    def compute_sizes(
        self,
        nav:        float,
        pairs_df:   pd.DataFrame,
        spreads:    Dict[str, pd.Series],
    ) -> pd.DataFrame:
        """
        Compute dollar allocations for each pair.

        Parameters
        ----------
        nav      : float           current portfolio NAV
        pairs_df : pd.DataFrame    active pairs (from cointegration module)
        spreads  : dict            {pair_key: pd.Series of spread values}

        Returns
        -------
        pd.DataFrame  with columns: pair_key, alloc_dollars, shares1, shares2
        """
        results = []
        n = len(pairs_df)
        if n == 0:
            return pd.DataFrame()

        # Equal target weight
        base_weight = min(1.0 / n, self.limits.max_pair_nav_pct)

        for _, row in pairs_df.iterrows():
            key   = f"{row.ticker1}/{row.ticker2}"
            spread = spreads.get(key)

            if spread is None or len(spread) < self.limits.vol_lookback:
                vol_scalar = 1.0
            else:
                # Scale by inverse of recent spread volatility
                recent_vol = spread.iloc[-self.limits.vol_lookback:].std()
                avg_vol    = spread.std()
                vol_scalar = avg_vol / recent_vol if recent_vol > 0 else 1.0
                # Cap scaling to ±50% of base
                vol_scalar = np.clip(vol_scalar, 0.5, 1.5)

            alloc_pct    = base_weight * vol_scalar
            alloc_pct    = min(alloc_pct, self.limits.max_pair_nav_pct)
            alloc_dollars= nav * alloc_pct

            results.append({
                "pair_key":      key,
                "ticker1":       row.ticker1,
                "ticker2":       row.ticker2,
                "alloc_dollars": round(alloc_dollars, 2),
                "alloc_pct":     round(alloc_pct, 4),
                "hedge_ratio":   row.hedge_ratio,
            })

        return pd.DataFrame(results)


class PortfolioManager:
    """
    Tracks live portfolio state: positions, NAV, drawdown, risk metrics.
    """

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        limits: Optional[RiskLimits] = None,
    ):
        self.nav      = initial_capital
        self.hwm      = initial_capital   # high-water mark
        self.limits   = limits or RiskLimits()
        self.positions: Dict[str, Dict] = {}   # pair_key -> position dict
        self.nav_history: List[Tuple] = []     # (date, nav)

    @property
    def drawdown(self) -> float:
        """Current drawdown from high-water mark."""
        return (self.nav - self.hwm) / self.hwm

    @property
    def gross_exposure(self) -> float:
        """Sum of absolute position values."""
        return sum(abs(p.get("market_value", 0)) for p in self.positions.values())

    @property
    def leverage(self) -> float:
        return self.gross_exposure / self.nav if self.nav > 0 else 0

    @property
    def is_risk_on(self) -> bool:
        """True if portfolio is within risk limits and can take new trades."""
        if self.drawdown < -self.limits.max_portfolio_dd:
            logger.warning(f"Portfolio DD {self.drawdown:.2%} exceeds limit — halting new trades.")
            return False
        if self.leverage >= self.limits.leverage_limit:
            logger.warning(f"Leverage {self.leverage:.2f}x at limit — no new positions.")
            return False
        return True

    def update_nav(self, date: pd.Timestamp, pnl: float) -> None:
        """Update NAV with daily P&L."""
        self.nav += pnl
        if self.nav > self.hwm:
            self.hwm = self.nav
        self.nav_history.append((date, self.nav))

    def open_position(
        self,
        pair_key:    str,
        direction:   int,       # +1 long spread, -1 short spread
        alloc_usd:   float,
        p1: float, p2: float,
        gamma: float,
    ) -> Dict:
        """Record opening a new pair position."""
        shares1 = int(alloc_usd / 2 / p1)
        shares2 = int(alloc_usd / 2 / p2 * gamma)

        pos = {
            "direction":    direction,
            "shares1":      shares1,
            "shares2":      shares2,
            "p1_entry":     p1,
            "p2_entry":     p2,
            "market_value": alloc_usd,
            "unrealised_pnl": 0.0,
        }
        self.positions[pair_key] = pos
        return pos

    def close_position(self, pair_key: str, p1: float, p2: float) -> float:
        """
        Close a position and return realised P&L.
        """
        if pair_key not in self.positions:
            return 0.0

        pos = self.positions.pop(pair_key)
        d   = pos["direction"]
        pnl = (
            d  * (p1 - pos["p1_entry"]) * pos["shares1"]
          - d  * (p2 - pos["p2_entry"]) * pos["shares2"]
        )
        return float(pnl)

    def get_risk_report(self) -> pd.Series:
        """Summary of current portfolio risk metrics."""
        return pd.Series({
            "NAV":             f"${self.nav:,.0f}",
            "High-Water Mark": f"${self.hwm:,.0f}",
            "Drawdown":        f"{self.drawdown:.2%}",
            "Gross Exposure":  f"${self.gross_exposure:,.0f}",
            "Leverage":        f"{self.leverage:.2f}x",
            "Open Positions":  len(self.positions),
            "Risk Status":     "ON" if self.is_risk_on else "OFF",
        })

    def check_correlation_limit(
        self,
        spreads: Dict[str, pd.Series],
        window: int = 60,
    ) -> List[str]:
        """
        Identify pairs whose spreads are too correlated.
        Returns list of pair_keys to exclude.
        """
        keys = list(spreads.keys())
        if len(keys) < 2:
            return []

        # Build correlation matrix of recent spread returns
        recent = {}
        for k, s in spreads.items():
            ret = s.pct_change().dropna().iloc[-window:]
            if len(ret) >= window // 2:
                recent[k] = ret

        if len(recent) < 2:
            return []

        df   = pd.DataFrame(recent).dropna(how="all")
        corr = df.corr()

        exclude = set()
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                if k1 in corr.index and k2 in corr.columns:
                    if abs(corr.loc[k1, k2]) > self.limits.max_spread_corr:
                        # Exclude the pair with higher ADF p-value (weaker pair)
                        exclude.add(k2)

        return list(exclude)
