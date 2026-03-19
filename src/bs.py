import numpy as np
from scipy.stats import norm


def d1(S, K, r, sigma, tau):
    x = np.log(S / K) + (r - 0.5 * sigma**2) * tau
    return (sigma**2 * tau + x) / (sigma * np.sqrt(tau))


def d2(S, K, r, sigma, tau):
    x = np.log(S / K) + (r - 0.5 * sigma**2) * tau
    return x / (sigma * np.sqrt(tau))


def bs_call(S, K, r, sigma, tau):
    if np.any(tau <= 0):
        return np.maximum(S - K, 0.0)
    _d1 = d1(S, K, r, sigma, tau)
    _d2 = d2(S, K, r, sigma, tau)
    return S * norm.cdf(_d1) - K * np.exp(-r * tau) * norm.cdf(_d2)


def bs_put(S, K, r, sigma, tau):
    return bs_call(S, K, r, sigma, tau) - S + K * np.exp(-r * tau)


def bs_vega(S, K, r, sigma, tau):
    _d1 = d1(S, K, r, sigma, tau)
    return S * np.sqrt(tau) * norm.pdf(_d1)
