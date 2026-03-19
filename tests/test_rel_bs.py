import numpy as np
import pytest
from src.rel_bs import M, rel_correction_v, v_bar, rel_bs_call, rel_implied_vol
from src.bs import bs_call


class TestRelativisticBS:
    """Tests for relativistic Black-Scholes correction."""

    def test_M_at_zero(self):
        assert abs(M(0.0)) < 1e-12

    def test_M_positive_for_positive_z(self):
        assert M(1.0) > 0
        assert M(2.0) > 0

    def test_correction_vanishes_large_cm(self):
        """As c_m -> inf, rel_bs_call -> bs_call."""
        S, K, r, sigma, tau = 100, 100, 0.05, 0.15, 0.5
        bs = bs_call(S, K, r, sigma, tau)
        rel = rel_bs_call(S, K, r, sigma, tau, c_m=1000)
        assert abs(rel - bs) < 1e-6

    def test_correction_scales_as_cm_squared(self):
        """Correction should scale as 1/c_m^2."""
        S, K, r, sigma, tau = 100, 100, 0.05, 0.15, 0.5
        bs = bs_call(S, K, r, sigma, tau)

        diff1 = rel_bs_call(S, K, r, sigma, tau, c_m=5) - bs
        diff2 = rel_bs_call(S, K, r, sigma, tau, c_m=10) - bs

        # diff1/diff2 should be ~ (10/5)^2 = 4
        ratio = diff1 / diff2
        assert abs(ratio - 4.0) < 0.1

    def test_implied_vol_near_sigma_large_cm(self):
        """Analytical IV correction -> sigma as c_m -> inf."""
        S, K, r, sigma, tau = 100, 100, 0.05, 0.15, 0.5
        iv = rel_implied_vol(S, K, r, sigma, tau, c_m=1000)
        assert abs(iv - sigma) < 1e-5

    def test_implied_vol_array(self):
        """IV correction works across strike array."""
        S = 100
        K = np.linspace(80, 120, 20)
        r, sigma, tau, c_m = 0.05, 0.15, 0.5, 5.0
        ivs = rel_implied_vol(S, K, r, sigma, tau, c_m)
        assert ivs.shape == K.shape
        assert np.all(np.isfinite(ivs))

    def test_v_bar_always_positive(self):
        """v_bar = sigma * vega is always positive."""
        K_arr = np.linspace(70, 130, 50)
        for K in K_arr:
            vb = v_bar(100, K, 0.05, 0.15, 0.5)
            assert vb > 0, f"v_bar should be positive at K={K}, got {vb}"

    def test_implied_vol_smooth_across_strikes(self):
        """No spikes in implied vol curve."""
        K = np.linspace(85, 115, 100)
        ivs = rel_implied_vol(100, K, 0.05, 0.15, 0.5, c_m=3)
        # Max change between adjacent strikes should be small
        diffs = np.abs(np.diff(ivs))
        assert np.max(diffs) < 0.01, f"Implied vol has spike: max diff = {np.max(diffs)}"
