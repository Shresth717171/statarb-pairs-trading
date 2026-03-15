"""
data_loader.py
--------------
Downloads and caches OHLCV price data from Yahoo Finance for S&P 500 constituents.
Handles stock splits, dividends, and stores data in HDF5 format for fast I/O.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd
import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Downloads adjusted close prices for a list of tickers and caches to HDF5.

    Parameters
    ----------
    cache_path : str
        Path to HDF5 cache file. Created if it doesn't exist.
    start_date : str
        Default start date for downloads (YYYY-MM-DD).
    end_date : str
        Default end date for downloads (YYYY-MM-DD).
    """

    DEFAULT_START = "2017-01-01"
    DEFAULT_END   = "2024-01-01"

    def __init__(self,
                 cache_path: str = "data/prices.h5",
                 start_date: str = DEFAULT_START,
                 end_date: str   = DEFAULT_END):
        self.cache_path = cache_path
        self.start_date = start_date
        self.end_date   = end_date
        os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def download_sp500(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Convenience: fetch current S&P 500 tickers from Wikipedia and download prices.

        Returns
        -------
        pd.DataFrame  shape (n_days, n_tickers)  — adjusted close prices
        """
        tickers = self._get_sp500_tickers()
        return self.download(tickers, force_refresh=force_refresh)

    def download(self,
                 tickers: List[str],
                 start: Optional[str] = None,
                 end: Optional[str]   = None,
                 force_refresh: bool  = False) -> pd.DataFrame:
        """
        Download (or load from cache) adjusted close prices.

        Parameters
        ----------
        tickers : list of str
        start   : str, optional   YYYY-MM-DD
        end     : str, optional   YYYY-MM-DD
        force_refresh : bool      if True, bypass cache and re-download

        Returns
        -------
        pd.DataFrame  index=DatetimeIndex, columns=tickers
        """
        start = start or self.start_date
        end   = end   or self.end_date

        cache_key = f"prices_{start}_{end}"

        # Load from cache if available
        if not force_refresh and os.path.exists(self.cache_path):
            try:
                cached = pd.read_hdf(self.cache_path, key=cache_key)
                cached_tickers = set(cached.columns)
                missing = [t for t in tickers if t not in cached_tickers]
                if not missing:
                    logger.info(f"Loaded {len(tickers)} tickers from cache.")
                    return cached[tickers].dropna(how="all")
            except KeyError:
                pass  # Key not in cache, fall through to download

        # Download from Yahoo Finance in batches of 100
        logger.info(f"Downloading {len(tickers)} tickers from {start} to {end}...")
        all_prices = []

        batch_size = 100
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            try:
                raw = yf.download(
                    batch,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
                # yf returns MultiIndex columns when multiple tickers
                if isinstance(raw.columns, pd.MultiIndex):
                    closes = raw["Close"]
                else:
                    closes = raw[["Close"]].rename(columns={"Close": batch[0]})
                all_prices.append(closes)
                logger.info(f"  Downloaded batch {i // batch_size + 1} ({len(batch)} tickers)")
            except Exception as e:
                logger.warning(f"Batch download failed: {e}")

        if not all_prices:
            raise RuntimeError("No data downloaded. Check internet connection.")

        prices = pd.concat(all_prices, axis=1)
        prices.index = pd.to_datetime(prices.index)
        prices = prices.sort_index()

        # Drop columns with >10% missing data
        threshold = 0.10
        prices = prices.loc[:, prices.isnull().mean() < threshold]

        # Forward-fill up to 5 days (handles public holidays), then drop remaining NaN
        prices = prices.ffill(limit=5).dropna(how="all")

        # Cache to HDF5
        try:
            prices.to_hdf(self.cache_path, key=cache_key, mode="a", complevel=5)
            logger.info(f"Cached {prices.shape[1]} tickers to {self.cache_path}")
        except Exception as e:
            logger.warning(f"Could not write cache: {e}")

        return prices

    def get_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns from price DataFrame."""
        return np.log(prices / prices.shift(1)).dropna()

    def load_cached(self, cache_key: str = None) -> Optional[pd.DataFrame]:
        """Load a specific key from the HDF5 cache."""
        if not os.path.exists(self.cache_path):
            return None
        try:
            key = cache_key or f"prices_{self.start_date}_{self.end_date}"
            return pd.read_hdf(self.cache_path, key=key)
        except KeyError:
            return None

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_sp500_tickers() -> List[str]:
        """
        Scrape current S&P 500 constituent list from Wikipedia.
        Falls back to a hardcoded sample if scraping fails.
        """
        try:
            import requests
            from bs4 import BeautifulSoup

            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            resp = requests.get(url, timeout=10)
            soup = BeautifulSoup(resp.text, "html.parser")
            table = soup.find("table", {"id": "constituents"})
            tickers = [row.find("td").text.strip() for row in table.findAll("tr")[1:]]
            # Clean tickers (replace . with - for Yahoo Finance)
            tickers = [t.replace(".", "-") for t in tickers if t]
            logger.info(f"Scraped {len(tickers)} S&P 500 tickers from Wikipedia.")
            return tickers
        except Exception as e:
            logger.warning(f"Could not scrape S&P 500 tickers: {e}. Using fallback list.")
            return _FALLBACK_SP500_SAMPLE


# Fallback sample of 50 liquid S&P 500 tickers across sectors
_FALLBACK_SP500_SAMPLE = [
    # Technology
    "AAPL", "MSFT", "NVDA", "GOOG", "META", "AVGO", "ORCL", "CRM", "ADBE", "AMD",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "BLK", "AXP", "COF", "USB", "TFC",
    # Healthcare
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "ABT", "TMO", "DHR", "MDT", "BMY",
    # Consumer Staples
    "PG", "KO", "PEP", "WMT", "COST", "CL", "MO", "KHC", "GIS", "HSY",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "HES",
]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    loader = DataLoader()
    prices = loader.download(_FALLBACK_SP500_SAMPLE[:10])
    print(f"\nDownloaded prices shape: {prices.shape}")
    print(prices.tail())
