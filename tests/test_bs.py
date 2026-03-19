import numpy as np
import pytest
from src.bs import bs_call, bs_put, bs_vega, d1, d2


class TestBlackScholes:
    """Tests for standard Black-Scholes pricer."""

    def test_known_call_price(self):
        # S=100, K=100, r=0.05, sigma=0.2, tau=1 => ~10.4506
        price = bs_call(100, 100, 0.05, 0.2, 1.0)
        assert abs(price - 10.4506) < 0.01

    def test_put_call_parity(self):
        S, K, r, sigma, tau = 100, 110, 0.05, 0.25, 0.5
        call = bs_call(S, K, r, sigma, tau)
        put = bs_put(S, K, r, sigma, tau)
        parity = call - put - (S - K * np.exp(-r * tau))
        assert abs(parity) < 1e-10

    def test_put_call_parity_array(self):
        S = 100
        K = np.array([80, 90, 100, 110, 120])
        r, sigma, tau = 0.05, 0.2, 0.5
        calls = bs_call(S, K, r, sigma, tau)
        puts = bs_put(S, K, r, sigma, tau)
        parity = calls - puts - (S - K * np.exp(-r * tau))
        np.testing.assert_allclose(parity, 0.0, atol=1e-10)

    def test_intrinsic_at_expiry(self):
        price = bs_call(110, 100, 0.05, 0.2, 0.0)
        assert abs(price - 10.0) < 1e-10

    def test_otm_at_expiry(self):
        price = bs_call(90, 100, 0.05, 0.2, 0.0)
        assert abs(price) < 1e-10

    def test_deep_itm(self):
        # Deep ITM call ~ S - K*exp(-r*tau)
        price = bs_call(200, 50, 0.05, 0.2, 1.0)
        intrinsic = 200 - 50 * np.exp(-0.05)
        assert abs(price - intrinsic) < 0.5

    def test_vega_positive(self):
        v = bs_vega(100, 100, 0.05, 0.2, 1.0)
        assert v > 0

    def test_vega_atm_maximum(self):
        # Vega is highest near ATM
        K_array = [80, 90, 100, 110, 120]
        vegas = [bs_vega(100, k, 0.05, 0.2, 0.5) for k in K_array]
        assert vegas[2] == max(vegas)
