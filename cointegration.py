"""
cointegration.py
----------------
Core cointegration analysis engine.

Implements the full pair selection pipeline:
  1. Engle-Granger two-step cointegration test (OLS + ADF on residuals)
  2. Johansen trace / max-eigenvalue test for robustness
  3. Ornstein-Uhlenbeck process fitting (half-life estimation)
  4. Variance ratio test filter

Returns a ranked DataFrame of valid cointegrated pairs with all
diagnostic statistics needed for signal generation.
"""

import logging
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
ADF_PVAL_THRESHOLD    = 0.05
MIN_HALF_LIFE_DAYS    = 5
MAX_HALF_LIFE_DAYS    = 60
MIN_VARIANCE_RATIO    = 0.50
MIN_R_SQUARED         = 0.70


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def find_cointegrated_pairs(
    prices: pd.DataFrame,
    formation_window: int = 252,
    sector_map: Optional[Dict[str, str]] = None,
    same_sector_only: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Main entry point. Screen all pairs in the universe for cointegration.

    Parameters
    ----------
    prices          : pd.DataFrame  shape (n_days, n_tickers) — adjusted closes
    formation_window: int           number of trading days to use for formation
    sector_map      : dict          {ticker: sector_string}, optional
    same_sector_only: bool          if True, only test pairs in the same sector
    verbose         : bool          log progress

    Returns
    -------
    pd.DataFrame  sorted by adf_pval ascending.
    Columns: ticker1, ticker2, hedge_ratio, adf_pval, johansen_pass,
             half_life, variance_ratio, r_squared, spread_mean, spread_std
    """
    # Slice to formation window
    data = prices.iloc[-formation_window:].copy()
    tickers = list(data.columns)

    results = []
    total_pairs = 0
    tested_pairs = 0

    for t1, t2 in combinations(tickers, 2):
        total_pairs += 1

        # Sector filter
        if same_sector_only and sector_map is not None:
            if sector_map.get(t1) != sector_map.get(t2):
                continue

        s1 = data[t1].dropna()
        s2 = data[t2].dropna()

        # Align series
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < formation_window * 0.8:
            continue  # Too few overlapping days

        s1 = s1[common_idx]
        s2 = s2[common_idx]

        tested_pairs += 1

        try:
            result = _test_pair(s1, s2, t1, t2)
            if result is not None:
                results.append(result)
        except Exception as e:
            logger.debug(f"Error testing {t1}/{t2}: {e}")

    if verbose:
        logger.info(
            f"Tested {tested_pairs}/{total_pairs} pairs → "
            f"{len(results)} cointegrated pairs found."
        )

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values("adf_pval").reset_index(drop=True)
    return df


def compute_spread(
    prices: pd.DataFrame,
    ticker1: str,
    ticker2: str,
    hedge_ratio: float,
) -> pd.Series:
    """
    Compute the spread: S_t = P1_t - gamma * P2_t

    Parameters
    ----------
    prices      : pd.DataFrame
    ticker1     : str   long leg
    ticker2     : str   short leg
    hedge_ratio : float OLS-estimated gamma

    Returns
    -------
    pd.Series  named 'spread'
    """
    spread = prices[ticker1] - hedge_ratio * prices[ticker2]
    spread.name = "spread"
    return spread.dropna()


def compute_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """
    Rolling Z-score of the spread.

    Parameters
    ----------
    spread : pd.Series
    window : int   rolling window in trading days

    Returns
    -------
    pd.Series  named 'zscore'
    """
    mean = spread.rolling(window).mean()
    std  = spread.rolling(window).std()
    zscore = (spread - mean) / std
    zscore.name = "zscore"
    return zscore


def estimate_half_life(spread: pd.Series) -> float:
    """
    Estimate the Ornstein-Uhlenbeck half-life of mean reversion.

    Fits the AR(1) model: ΔS_t = a + b*S_{t-1} + ε_t
    Half-life = -ln(2) / b

    Parameters
    ----------
    spread : pd.Series

    Returns
    -------
    float  half-life in trading days (np.inf if b >= 0)
    """
    spread_lag  = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()

    # Align
    idx = spread_lag.index.intersection(spread_diff.index)
    y = spread_diff[idx].values
    X = add_constant(spread_lag[idx].values)

    model = OLS(y, X).fit()
    b = model.params[1]  # coefficient on lagged spread

    if b >= 0:
        return np.inf  # No mean reversion

    half_life = -np.log(2) / b
    return float(half_life)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _test_pair(
    s1: pd.Series,
    s2: pd.Series,
    t1: str,
    t2: str,
) -> Optional[Dict]:
    """
    Run the full 4-step test pipeline on a single pair.
    Returns dict of statistics if pair passes all filters, else None.
    """
    # Step 1: OLS regression — estimate hedge ratio
    X = add_constant(s2.values)
    model = OLS(s1.values, X).fit()
    hedge_ratio = model.params[1]
    r_squared   = model.rsquared

    if r_squared < MIN_R_SQUARED:
        return None

    # Step 2: ADF test on residuals (spread)
    spread = s1 - hedge_ratio * s2
    adf_stat, adf_pval, _, _, _, _ = adfuller(spread, autolag="AIC")

    if adf_pval > ADF_PVAL_THRESHOLD:
        return None

    # Step 3: Half-life filter
    half_life = estimate_half_life(spread)
    if not (MIN_HALF_LIFE_DAYS <= half_life <= MAX_HALF_LIFE_DAYS):
        return None

    # Step 4: Variance ratio test
    vr = _variance_ratio(spread)
    if vr < MIN_VARIANCE_RATIO:
        return None

    # Step 5: Johansen test (robustness check, non-blocking)
    johansen_pass = _johansen_test(s1, s2)

    return {
        "ticker1":       t1,
        "ticker2":       t2,
        "hedge_ratio":   round(hedge_ratio, 4),
        "adf_pval":      round(adf_pval, 4),
        "adf_stat":      round(adf_stat, 4),
        "johansen_pass": johansen_pass,
        "half_life":     round(half_life, 1),
        "variance_ratio":round(vr, 4),
        "r_squared":     round(r_squared, 4),
        "spread_mean":   round(float(spread.mean()), 4),
        "spread_std":    round(float(spread.std()), 4),
    }


def _variance_ratio(spread: pd.Series, periods: int = 2) -> float:
    """
    Variance ratio test statistic.
    VR = Var(k-period return) / (k * Var(1-period return))
    VR < 1 indicates mean reversion.
    """
    try:
        var_1 = spread.diff(1).var()
        var_k = spread.diff(periods).var()
        if var_1 == 0:
            return 0.0
        vr = var_k / (periods * var_1)
        return float(vr)
    except Exception:
        return 0.0


def _johansen_test(s1: pd.Series, s2: pd.Series, significance: str = "5%") -> bool:
    """
    Run Johansen cointegration test.
    Returns True if at least one cointegrating vector found at given significance.
    """
    try:
        df_combined = pd.concat([s1, s2], axis=1).dropna()
        result = coint_johansen(df_combined.values, det_order=0, k_ar_diff=1)

        # Critical values: columns = [90%, 95%, 99%]
        crit_col = {"10%": 0, "5%": 1, "1%": 2}.get(significance, 1)
        trace_stat = result.lr1[0]  # trace statistic for r=0
        crit_val   = result.cvt[0, crit_col]

        return bool(trace_stat > crit_val)
    except Exception:
        return False


if __name__ == "__main__":
    import yfinance as yf
    logging.basicConfig(level=logging.INFO)

    # Quick demo with 10 energy/financial tickers
    demo_tickers = ["XOM", "CVX", "COP", "EOG", "JPM", "BAC", "WFC", "GS", "MS", "BLK"]
    prices = yf.download(demo_tickers, start="2020-01-01", end="2023-12-31",
                          auto_adjust=True, progress=False)["Close"]

    sector_map = {t: "Energy" for t in demo_tickers[:4]}
    sector_map.update({t: "Financials" for t in demo_tickers[4:]})

    pairs_df = find_cointegrated_pairs(prices, sector_map=sector_map, verbose=True)
    print("\nCointegrated pairs found:")
    print(pairs_df.to_string(index=False))
