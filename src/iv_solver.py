import numpy as np
from scipy.optimize import brentq

from src.bs import bs_call, bs_vega


def implied_vol_newton(price, S, K, r, tau, sigma0=0.2, tol=1e-8, max_iter=100):
    """Newton-Raphson implied vol solver."""
    sigma = sigma0
    for _ in range(max_iter):
        diff = bs_call(S, K, r, sigma, tau) - price
        vega = bs_vega(S, K, r, sigma, tau)
        if vega < 1e-12:
            break
        sigma -= diff / vega
        if sigma <= 0:
            break
        if abs(diff) < tol:
            return sigma
    return np.nan


def implied_vol_brentq(price, S, K, r, tau, sigma_low=1e-4, sigma_high=5.0):
    """Brent's method fallback IV solver."""
    def objective(sigma):
        return bs_call(S, K, r, sigma, tau) - price

    try:
        return brentq(objective, sigma_low, sigma_high, xtol=1e-10)
    except ValueError:
        return np.nan


def implied_vol(price, S, K, r, tau, method='newton'):
    """
    Compute Black-Scholes implied volatility.
    Tries Newton first, falls back to Brent.
    """
    if method == 'brent':
        return implied_vol_brentq(price, S, K, r, tau)

    result = implied_vol_newton(price, S, K, r, tau)
    if np.isnan(result):
        result = implied_vol_brentq(price, S, K, r, tau)
    return result


def implied_vol_array(prices, S, K_array, r, tau):
    """Compute IV for an array of strikes and corresponding prices."""
    return np.array([implied_vol(p, S, k, r, tau) for p, k in zip(prices, K_array)])
