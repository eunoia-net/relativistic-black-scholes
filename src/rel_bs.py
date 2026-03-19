import numpy as np
from scipy.stats import norm

from src.bs import bs_call, bs_vega, d1, d2
from src.iv_solver import implied_vol


def M(z):
    """M(z) = N(z) * z^2 * (z^2 + 2)"""
    return norm.cdf(z) * z**2 * (z**2 + 2)


def rel_correction_v(S, K, r, sigma, tau):
    """
    Correction term v from equation 18.
    V_rel = V_BS + (1/c_m^2) * v
    """
    _d1 = d1(S, K, r, sigma, tau)
    _d2 = d2(S, K, r, sigma, tau)
    discount = np.exp(-r * tau)

    term1 = -(sigma**2 / (8 * tau)) * (S * M(_d1) - K * discount * M(_d2))

    term2 = -(S * sigma**2 / (8 * np.sqrt(2 * np.pi * tau))) * np.exp(-_d1**2 / 2) * (
        1 + 1.5 * _d1**2 + 1.5 * _d2**2 - 0.5 * sigma**2 * tau
    )

    return term1 + term2


def v_bar(S, K, r, sigma, tau):
    """
    Equation 19: denominator for implied vol correction.
    v_bar = sigma * vega, where vega = S * sqrt(tau) * n(d1).
    Always positive, ensuring smooth implied vol curves.
    """
    return sigma * bs_vega(S, K, r, sigma, tau)


def rel_bs_call(S, K, r, sigma, tau, c_m):
    """
    Relativistic BS call price (equation 18).
    V_rel = V_BS + (1/c_m^2) * v
    """
    return bs_call(S, K, r, sigma, tau) + rel_correction_v(S, K, r, sigma, tau) / c_m**2


def rel_implied_vol(S, K, r, sigma, tau, c_m):
    """
    Equation 20: first-order analytical implied vol correction.
    sigma_I = sigma * (1 + v / (c_m^2 * v_bar))
    """
    v = rel_correction_v(S, K, r, sigma, tau)
    vb = v_bar(S, K, r, sigma, tau)

    # Guard against division by near-zero v_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        correction = np.where(np.abs(vb) > 1e-12, v / (c_m**2 * vb), 0.0)

    return sigma * (1 + correction)


def rel_implied_vol_numeric(S, K, r, sigma, tau, c_m):
    """
    Compute implied vol by numerically inverting the corrected price
    through the BS formula. More robust than the first-order analytical
    approximation (equation 20), especially for small c_m or deep ITM/OTM.
    """
    K = np.asarray(K, dtype=float)
    scalar = K.ndim == 0
    K = np.atleast_1d(K)

    prices = rel_bs_call(S, K, r, sigma, tau, c_m)
    discount = np.exp(-r * tau)

    ivs = np.full_like(K, np.nan)
    for i, (p, k) in enumerate(zip(prices, K)):
        # No-arbitrage bounds for a call price
        lower = max(S - k * discount, 0.0)
        upper = S
        if p < lower or p > upper:
            continue
        ivs[i] = implied_vol(float(p), S, float(k), r, tau)

    return float(ivs[0]) if scalar else ivs
