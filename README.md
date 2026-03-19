# Relativistic Black-Scholes Option Pricing

Implementation of the first-order relativistic correction to Black-Scholes from *Relativistic Black-Scholes model* (arXiv:1307.5122), with implied-volatility analysis, convergence tests, and Monte Carlo comparison.

## Overview

This project explores a finite-speed correction to the classical Black-Scholes framework.

In standard Black-Scholes, log-returns are driven by a Gaussian process with unbounded propagation. The paper replaces that intuition with a relativistic / telegrapher-process-inspired framework, introducing a parameter `c_m` that controls the strength of the finite-speed correction.

The main implementation target in this repo is the paper's **first-order `1/c_m^2` asymptotic correction** to European call prices, not a full exact relativistic pricing engine.

## What this repo implements

- Black-Scholes call/put pricing
- Black-Scholes vega
- Implied volatility inversion
- First-order relativistic correction to Black-Scholes call prices
- Strike-by-strike implied volatility from corrected prices
- Convergence analysis as `c_m -> infinity`
- Exploratory Monte Carlo comparison using a telegrapher-style process

## Main formulas

The corrected call price is implemented as

```
V_rel = V_BS + (1 / c_m^2) * v
```

where `V_BS` is the standard Black-Scholes call price and `v` is the first-order correction term derived in the paper.

The project also studies the implied volatility induced by the corrected price by numerically inverting the Black-Scholes formula.

## Key results

### 1. Convergence back to Black-Scholes
As `c_m` increases, the correction decays and the model approaches standard Black-Scholes.

### 2. Strike-dependent price distortion
The relativistic correction is not flat across strike, producing nontrivial changes in option prices.

### 3. Implied-volatility deformation
The corrected prices induce a strike-dependent implied-volatility effect relative to flat-vol Black-Scholes.

### 4. Monte Carlo comparison
An exploratory Monte Carlo implementation of the telegrapher-style process produces prices that are reasonably close to the first-order analytical correction in the moderate-`c_m` regime.

## Important caveats

This repo should be read as an **analytical + numerical exploration** of the paper, not as a production pricing library.

A few important limitations:

- The main pricing formula used here is a **first-order asymptotic expansion** in `1/c_m^2`.
- Very small `c_m` values can push the asymptotic correction outside its numerically reliable regime.
- The telegrapher-process Monte Carlo component is **exploratory**, not a definitive exact validation of the asymptotic formula.
- For implied-volatility plots, numerical inversion of corrected prices is more reliable than using the explicit first-order implied-volatility approximation directly.

## Repository structure

```text
.
├── src/
│   ├── bs.py             Standard Black-Scholes pricer (call, put, vega)
│   ├── rel_bs.py         Relativistic correction (equations 18-20 from the paper)
│   ├── iv_solver.py      Implied volatility solver (Newton + Brent fallback)
│   └── mc_sim.py         Monte Carlo telegrapher process simulator
├── tests/                Unit tests for all modules
├── experiments/
│   └── run_experiments.py   Strike sweeps, MC comparison, 5 publication-quality plots
├── plots/                Generated plot output
├── README.md
└── requirements.txt
```  

## Setup

```bash
pip install numpy scipy matplotlib pytest
```

## Usage

Run all experiments and generate plots:

```bash
python -m experiments.run_experiments
```

Run tests:

```bash
python -m pytest tests/ -v
```

## What does c_m do?

`c_m` is the maximum speed of log-return propagation. Think of it as a "speed of light" for the market:

- **Small c_m** (e.g., 3): Strong relativistic effects. Large correction to BS. Pronounced implied vol frown.
- **Large c_m** (e.g., 20+): Weak effects. The correction shrinks as `1/c_m^2`. Approaches flat BS implied vol.
- **c_m -> infinity**: No speed limit. The telegrapher process converges to Brownian motion. Standard Black-Scholes is recovered exactly.

## Plots

The experiments produce 5 plots:

1. **Implied vol frown** -- The paper's main result. Relativistic correction creates a strike-dependent implied vol, even though the true vol is flat.
2. **Price correction vs strike** -- Shows how the correction varies with moneyness for different `c_m`.
3. **MC vs analytical** -- Compares the first-order analytical formula to full Monte Carlo simulation.
4. **Convergence to BS** -- Log-scale plot confirming the correction decays as `1/c_m^2`.
5. **MC implied vol** -- Monte Carlo-derived implied vols vs the analytical approximation.

### Plot Gallery

![Implied Vol Frown](plots/implied_vol_frown.png)

![Price Correction vs Strike](plots/price_correction.png)

![MC vs Analytical](plots/mc_vs_analytical.png)

![Convergence to BS](plots/convergence_to_bs.png)

![MC Implied Vol](plots/mc_implied_vol.png)

## References

Trzetrzelewski, M. (2013). *Relativistic Black-Scholes model*. arXiv:1307.5122