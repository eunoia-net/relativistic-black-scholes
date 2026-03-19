import numpy as np


def simulate_telegrapher_position(c_m, sigma, T, n_paths, seed=None):
    """
    Exact event-driven simulation of the telegrapher process position X(T).

    The telegrapher process (eq 8 in the paper):
        X(t) = integral_0^t c_m * (-1)^{N(s)} ds
    where N(s) is Poisson with rate lambda = c_m^2 / sigma^2.

    Uses random initial sign (symmetric density matching eq 9).
    Returns X(T) array of shape (n_paths,).
    """
    rng = np.random.default_rng(seed)
    lam = c_m**2 / sigma**2

    X = np.zeros(n_paths)
    sign = rng.choice([-1.0, 1.0], size=n_paths)
    t = np.zeros(n_paths)
    active = np.ones(n_paths, dtype=bool)

    while np.any(active):
        dt_event = rng.exponential(1.0 / lam, size=n_paths)
        remaining = T - t
        done = dt_event >= remaining

        move_time = np.where(done, remaining, dt_event)
        X += c_m * sign * move_time
        t += move_time

        sign = np.where(done, sign, -sign)
        active = ~done & active

    return X


def mc_call_price(S0, K, r, sigma, c_m, T, n_paths=100_000, seed=42):
    """
    Price a European call via Monte Carlo on the telegrapher process.

    Uses numerical martingale correction so that E[e^{-rT} S_T] = S_0
    under the simulated law, rather than assuming the GBM drift -sigma^2/2
    which is only valid for Gaussian increments.

    Returns (price, standard_error).
    """
    X_T = simulate_telegrapher_position(c_m, sigma, T, n_paths, seed)

    # Numerical martingale correction: force E[S_T] = S_0 * e^{rT}
    drift_correction = np.log(np.mean(np.exp(X_T)))
    S_T = S0 * np.exp(r * T - drift_correction + X_T)

    payoffs = np.maximum(S_T - K, 0.0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(n_paths)

    return price, se
