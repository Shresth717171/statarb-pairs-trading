"""
Tests for signal generation module.
Run with: pytest tests/test_signals.py -v
"""

import numpy as np
import pandas as pd
import pytest

from statarb.signals import generate_signals, Signal, SignalParams


def make_synthetic_prices(n=500, seed=42):
    """Create synthetic price data with known cointegrated structure."""
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0, 0.01, n)) + 50.0
    p1 = common + rng.normal(0, 0.02, n)
    p2 = common / 1.2 + rng.normal(0, 0.02, n)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"A": p1, "B": p2}, index=dates)


SAMPLE_PAIR = {
    "ticker1":    "A",
    "ticker2":    "B",
    "hedge_ratio": 1.2,
}


class TestGenerateSignals:
    def test_returns_dataframe(self):
        prices = make_synthetic_prices()
        result = generate_signals(prices, SAMPLE_PAIR)
        assert isinstance(result, pd.DataFrame)

    def test_correct_columns(self):
        prices = make_synthetic_prices()
        result = generate_signals(prices, SAMPLE_PAIR)
        assert "spread" in result.columns
        assert "zscore" in result.columns
        assert "signal" in result.columns
        assert "position" in result.columns

    def test_position_values(self):
        prices = make_synthetic_prices()
        result = generate_signals(prices, SAMPLE_PAIR)
        valid_positions = {-1, 0, 1}
        assert set(result["position"].unique()).issubset(valid_positions)

    def test_entry_at_high_zscore(self):
        """When Z < -2.0, should generate LONG_SPREAD; when Z > +2.0, SHORT_SPREAD."""
        prices = make_synthetic_prices(n=300)
        params = SignalParams(entry_threshold=2.0, exit_threshold=0.5, stop_threshold=3.5)
        result = generate_signals(prices, SAMPLE_PAIR, params)

        long_entries  = result[result["signal"] == Signal.LONG_SPREAD]
        short_entries = result[result["signal"] == Signal.SHORT_SPREAD]

        for _, row in long_entries.iterrows():
            assert row["zscore"] < -params.entry_threshold or pd.isna(row["zscore"])

        for _, row in short_entries.iterrows():
            assert row["zscore"] > params.entry_threshold or pd.isna(row["zscore"])

    def test_no_double_entry(self):
        """Position should never jump from +1 to -1 without passing through 0."""
        prices = make_synthetic_prices(n=500)
        result = generate_signals(prices, SAMPLE_PAIR)
        positions = result["position"].values

        for i in range(1, len(positions)):
            assert abs(positions[i] - positions[i-1]) <= 1, \
                f"Invalid position jump: {positions[i-1]} -> {positions[i]} at index {i}"

    def test_missing_ticker_raises(self):
        prices = make_synthetic_prices()
        bad_pair = {"ticker1": "X", "ticker2": "Y", "hedge_ratio": 1.0}
        with pytest.raises(ValueError):
            generate_signals(prices, bad_pair)

    def test_custom_params(self):
        prices = make_synthetic_prices(n=400)
        # Very wide thresholds — should generate fewer signals
        wide_params  = SignalParams(entry_threshold=3.0)
        tight_params = SignalParams(entry_threshold=1.0)

        wide_result  = generate_signals(prices, SAMPLE_PAIR, wide_params)
        tight_result = generate_signals(prices, SAMPLE_PAIR, tight_params)

        wide_entries  = wide_result["signal"].isin([Signal.LONG_SPREAD, Signal.SHORT_SPREAD]).sum()
        tight_entries = tight_result["signal"].isin([Signal.LONG_SPREAD, Signal.SHORT_SPREAD]).sum()

        assert tight_entries >= wide_entries, \
            "Tighter entry threshold should generate at least as many entries as wide threshold"
