import numpy as np
import pytest
from src.iv_solver import implied_vol, implied_vol_array
from src.bs import bs_call


class TestImpliedVol:
    """Tests for implied volatility solver."""

    def test_round_trip_atm(self):
        """Price with sigma=0.3, invert, get 0.3 back."""
        S, K, r, tau = 100, 100, 0.05, 1.0
        sigma = 0.3
        price = bs_call(S, K, r, sigma, tau)
        iv = implied_vol(price, S, K, r, tau)
        assert abs(iv - sigma) < 1e-6

    def test_round_trip_otm(self):
        S, K, r, tau = 100, 120, 0.05, 0.5
        sigma = 0.25
        price = bs_call(S, K, r, sigma, tau)
        iv = implied_vol(price, S, K, r, tau)
        assert abs(iv - sigma) < 1e-6

    def test_round_trip_itm(self):
        S, K, r, tau = 100, 85, 0.05, 0.5
        sigma = 0.2
        price = bs_call(S, K, r, sigma, tau)
        iv = implied_vol(price, S, K, r, tau)
        assert abs(iv - sigma) < 1e-6

    def test_brent_method(self):
        S, K, r, tau = 100, 100, 0.05, 1.0
        sigma = 0.3
        price = bs_call(S, K, r, sigma, tau)
        iv = implied_vol(price, S, K, r, tau, method='brent')
        assert abs(iv - sigma) < 1e-6

    def test_array_solver(self):
        S = 100
        K = np.array([85, 90, 95, 100, 105, 110, 115])
        r, tau, sigma = 0.05, 0.5, 0.2
        prices = np.array([bs_call(S, k, r, sigma, tau) for k in K])
        ivs = implied_vol_array(prices, S, K, r, tau)
        np.testing.assert_allclose(ivs, sigma, atol=1e-5)
