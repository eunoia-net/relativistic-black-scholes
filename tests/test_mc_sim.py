import numpy as np
import pytest
from src.mc_sim import simulate_telegrapher_position, mc_call_price
from src.bs import bs_call


class TestMonteCarlo:
    """Tests for Monte Carlo telegrapher process."""

    def test_position_mean_near_zero(self):
        """Symmetric telegrapher position should have mean near 0."""
        X = simulate_telegrapher_position(c_m=5, sigma=0.15, T=0.5, n_paths=100_000, seed=42)
        assert abs(np.mean(X)) < 0.01

    def test_position_variance_approaches_sigma2T(self):
        """For large c_m, Var[X(T)] -> sigma^2 * T."""
        sigma, T = 0.15, 0.5
        X = simulate_telegrapher_position(c_m=50, sigma=sigma, T=T, n_paths=200_000, seed=42)
        expected_var = sigma**2 * T
        actual_var = np.var(X)
        assert abs(actual_var - expected_var) / expected_var < 0.05

    def test_large_cm_recovers_bs(self):
        """With large c_m, MC call price should approach BS."""
        S0, K, r, sigma, T = 100, 100, 0.05, 0.15, 0.5
        mc_price, mc_se = mc_call_price(S0, K, r, sigma, c_m=50, T=T, n_paths=200_000, seed=42)
        bs_price = bs_call(S0, K, r, sigma, T)
        assert abs(mc_price - bs_price) < 3 * mc_se + 0.1

    def test_mc_price_positive(self):
        """MC price should always be positive and finite."""
        price, se = mc_call_price(100, 100, 0.05, 0.15, c_m=5, T=0.5, n_paths=50_000, seed=42)
        assert price > 0
        assert np.isfinite(price)
        assert se > 0

    def test_convergence_with_paths(self):
        """Standard error should decrease with more paths."""
        args = (100, 100, 0.05, 0.15, 5, 0.5)
        _, se1 = mc_call_price(*args, n_paths=10_000, seed=42)
        _, se2 = mc_call_price(*args, n_paths=40_000, seed=42)
        assert se2 < se1
