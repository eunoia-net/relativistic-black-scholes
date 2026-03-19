"""
Relativistic Black-Scholes experiments.
Reproduces Figure 2 from the paper and generates comparison plots.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from src.bs import bs_call
from src.rel_bs import rel_bs_call, rel_implied_vol, rel_implied_vol_numeric, rel_correction_v
from src.iv_solver import implied_vol
from src.mc_sim import mc_call_price


# Default parameters (from the paper's Figure 2)
S = 100.0
r = 0.05
sigma = 0.15
tau = 0.5
K_range = np.linspace(50, 200, 200)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot1_implied_vol_frown():
    """Plot 1: Reproduce Figure 2 — sigma_I/sigma for various c_m.
    Uses numerical IV inversion of corrected prices (robust),
    with eq 20 analytical approximation shown as dashed comparison.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Paper's c_m values from Figure 2
    c_m_values = [0.5, 2.5, 5, 10]

    for ax, c_m in zip(axes.flat, c_m_values):
        # Primary: numeric IV from corrected prices
        iv_numeric = rel_implied_vol_numeric(S, K_range, r, sigma, tau, c_m)
        ratio_numeric = iv_numeric / sigma

        # Secondary: eq 20 analytical approximation
        iv_analytical = rel_implied_vol(S, K_range, r, sigma, tau, c_m)
        ratio_analytical = iv_analytical / sigma

        ax.plot(K_range, ratio_numeric, 'b-', linewidth=2, label='Numeric IV')
        ax.plot(K_range, ratio_analytical, 'r--', linewidth=1, alpha=0.7, label='Eq. 20 approx')
        ax.axhline(y=1.0, color='black', linestyle=':', linewidth=0.8)
        ax.set_xlabel('Strike $K$', fontsize=11)
        ax.set_ylabel('$\\sigma_I / \\sigma$', fontsize=11)
        ax.set_title(f'$c_m = {c_m}$', fontsize=12)
        ax.set_ylim(0.0, 1.3)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Relativistic Implied Volatility Frown (Figure 2)', fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'implied_vol_frown.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Plot 1: implied_vol_frown.png")


def plot2_price_correction():
    """Plot 2: Price correction (V_rel - V_BS) vs strike."""
    K_near = np.linspace(85, 115, 100)
    fig, ax = plt.subplots(figsize=(10, 6))

    c_m_values = [0.5, 2.5, 5, 10]
    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']

    bs_prices = bs_call(S, K_near, r, sigma, tau)

    for c_m, color in zip(c_m_values, colors):
        rel_prices = rel_bs_call(S, K_near, r, sigma, tau, c_m)
        correction = rel_prices - bs_prices
        ax.plot(K_near, correction, color=color, linewidth=2, label=f'$c_m = {c_m}$')

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Strike $K$', fontsize=13)
    ax.set_ylabel('Price Correction $(V_{rel} - V_{BS})$', fontsize=13)
    ax.set_title('Relativistic Price Correction vs Strike', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'price_correction.png'), dpi=150)
    plt.close(fig)
    print("Plot 2: price_correction.png")


def plot3_mc_vs_analytical():
    """Plot 3: MC vs analytical vs BS for a single c_m."""
    c_m = 2.5
    K_mc = np.linspace(80, 120, 15)
    K_fine = np.linspace(80, 120, 100)

    bs_prices = bs_call(S, K_fine, r, sigma, tau)
    rel_prices = rel_bs_call(S, K_fine, r, sigma, tau, c_m)

    print("Plot 3: Running Monte Carlo (this may take a minute)...")
    mc_prices = []
    mc_errors = []
    for k in K_mc:
        price, se = mc_call_price(S, k, r, sigma, c_m, tau, n_paths=200_000, seed=42)
        mc_prices.append(price)
        mc_errors.append(se)
    mc_prices = np.array(mc_prices)
    mc_errors = np.array(mc_errors)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(K_fine, bs_prices, 'k--', linewidth=2, label='Black-Scholes')
    ax.plot(K_fine, rel_prices, 'b-', linewidth=2, label=f'Relativistic (analytical, $c_m={c_m}$)')
    ax.errorbar(K_mc, mc_prices, yerr=2*mc_errors, fmt='ro', markersize=5, capsize=3,
                label=f'Monte Carlo ($c_m={c_m}$)')

    ax.set_xlabel('Strike $K$', fontsize=13)
    ax.set_ylabel('Call Price', fontsize=13)
    ax.set_title('MC vs Analytical vs Black-Scholes', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'mc_vs_analytical.png'), dpi=150)
    plt.close(fig)
    print("Plot 3: mc_vs_analytical.png")


def plot4_convergence_to_bs():
    """Plot 4: Absolute correction vs c_m, showing 1/c_m^2 decay."""
    K_vals = [90, 100, 110]
    c_m_range = np.linspace(2, 30, 60)
    colors = ['#e41a1c', '#377eb8', '#4daf4a']

    fig, ax = plt.subplots(figsize=(10, 6))
    for K, color in zip(K_vals, colors):
        corrections = np.array([
            abs(rel_bs_call(S, K, r, sigma, tau, c_m) - bs_call(S, K, r, sigma, tau))
            for c_m in c_m_range
        ])
        ax.plot(c_m_range, corrections, color=color, linewidth=2, label=f'$K = {K}$')

    ax.set_xlabel('$c_m$', fontsize=13)
    ax.set_ylabel('$|V_{rel} - V_{BS}|$', fontsize=13)
    ax.set_title('Correction Decays as $1/c_m^2$ (Convergence to BS)', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'convergence_to_bs.png'), dpi=150)
    plt.close(fig)
    print("Plot 4: convergence_to_bs.png")


def plot5_mc_implied_vol():
    """Plot 5: MC-derived implied vol vs analytical and BS."""
    c_m = 2.5
    K_mc = np.linspace(85, 115, 12)
    K_fine = np.linspace(85, 115, 100)

    print("Plot 5: Running Monte Carlo for implied vol (this may take a minute)...")
    mc_ivs = []
    for k in K_mc:
        price, _ = mc_call_price(S, k, r, sigma, c_m, tau, n_paths=200_000, seed=42)
        iv = implied_vol(price, S, k, r, tau)
        mc_ivs.append(iv)
    mc_ivs = np.array(mc_ivs)

    analytical_iv = rel_implied_vol_numeric(S, K_fine, r, sigma, tau, c_m)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(K_fine, analytical_iv, 'b-', linewidth=2, label=f'Analytical (numeric IV, $c_m={c_m}$)')
    ax.plot(K_mc, mc_ivs, 'ro', markersize=6, label=f'MC implied vol ($c_m={c_m}$)')
    ax.axhline(y=sigma, color='black', linestyle='--', linewidth=1, label=f'BS flat vol ($\\sigma = {sigma}$)')

    ax.set_xlabel('Strike $K$', fontsize=13)
    ax.set_ylabel('Implied Volatility', fontsize=13)
    ax.set_title('MC vs Analytical Implied Volatility', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'mc_implied_vol.png'), dpi=150)
    plt.close(fig)
    print("Plot 5: mc_implied_vol.png")


if __name__ == '__main__':
    print(f"Parameters: S={S}, r={r}, sigma={sigma}, tau={tau}")
    print(f"Saving plots to {os.path.abspath(OUTPUT_DIR)}/\n")

    plot1_implied_vol_frown()
    plot2_price_correction()
    plot3_mc_vs_analytical()
    plot4_convergence_to_bs()
    plot5_mc_implied_vol()

    print("\nAll plots generated.")
