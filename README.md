# ST4237: Simulation-Based Inference for an Adaptive-Network Epidemic Model

**Chia Han Sheng Jeremy | A0258834R | National University of Singapore**

---

## Overview

This repository contains code for inferring the parameters (β, γ, ρ) of an adaptive-network SIR epidemic model from observed data, using Simulation-Based Inference (ABC) methods. The likelihood of this model is intractable due to the hidden, evolving contact network — SBI bypasses this by simulating epidemics and comparing to observed data through summary statistics.

The three unknown parameters are:

| Parameter | Meaning | Prior |
|-----------|---------|-------|
| β | Infection probability per S–I edge per step | Uniform(0.05, 0.50) |
| γ | Recovery probability per infected agent per step | Uniform(0.02, 0.20) |
| ρ | Rewiring probability per S–I edge per step | Uniform(0.00, 0.80) |

**Final estimates (SMC-ABC):** β = 0.160 [0.142, 0.180], γ = 0.081 [0.071, 0.093], ρ = 0.303 [0.260, 0.343]

---

## Repository Structure

```
simulator.py                    # Original simulator (provided, unchanged)
simulator_fast.py               # Numba JIT version (29x speedup)
summary_stats.py                # Shared utilities: data loading, summary statistics

abc_rejection.py                # Part 2: Rejection ABC
summary_stats_analysis.py       # Part 3: Summary statistics sensitivity analysis

smc_abc.py                      # Part 4: SMC-ABC (primary advanced method)
regression_adjustment.py        # Part 4: Regression adjustment ABC
part4_comparison.py             # Part 4: Comparison plots across all methods
synthetic_truth_recovery.py     # Part 4: Synthetic truth recovery validation
budget_matched_comparison.py    # Part 4: Budget-matched comparison
robustness_checks.py            # Part 4: Robustness checks (seed, tolerance)

setup.sh                        # Environment setup script

data/
  infected_timeseries.csv       # Dataset 1: fraction infected over time (40 replicates)
  rewiring_timeseries.csv       # Dataset 2: rewiring events over time (40 replicates)
  final_degree_histograms.csv   # Dataset 3: degree distribution at t=200 (40 replicates)
```

---

## Setup

```bash
bash setup.sh
source venv/bin/activate
```

This creates a virtual environment, installs all dependencies, pre-compiles the Numba JIT simulator (~5s), and runs a smoke test.

**Requirements:** Python 3.9+, NumPy, SciPy, Pandas, Matplotlib, Numba, tqdm

---

## Running the Pipeline

Run scripts in this order. Each script saves its outputs (`.npz`, `.npy`, `.png`) for use by subsequent scripts.

### Part 2 — Rejection ABC (~15 min)

```bash
python abc_rejection.py
```

Outputs: `abc_accepted.npz`, `abc_scales.npy`, `abc_posteriors.png`, `abc_fit_check.png`

### Part 3 — Summary Statistics Analysis (~20 min)

```bash
python summary_stats_analysis.py
```

Outputs: `sensitivity_heatmap.png`, `stat_set_comparison.png`, `beta_rho_identifiability.png`

### Part 4 — Advanced Methods

**Regression adjustment** (~15 min, requires `abc_accepted.npz`):
```bash
python regression_adjustment.py
```
Outputs: `regression_adjusted.npz`, `regression_adjustment_posteriors.png`

**SMC-ABC** (~80 min, requires `abc_scales.npy`):
```bash
python smc_abc.py
```
Outputs: `smc_accepted.npz`, `smc_tolerance_schedule.png`, `smc_posteriors.png`, `smc_joint_beta_rho.png`

**Comparison plots** (instant, requires both above):
```bash
python part4_comparison.py
```
Outputs: `comparison_marginals.png`, `comparison_joint_beta_rho.png`, `comparison_ci_widths.png`

**Validation scripts** (each ~30-60 min, require `abc_accepted.npz`, `smc_accepted.npz`, `abc_scales.npy`):
```bash
python synthetic_truth_recovery.py     # Checks whether 90% CI covers a known truth
python budget_matched_comparison.py    # Isolates algorithmic vs budget contribution
python robustness_checks.py            # Tests sensitivity to seed and tolerance
```

---

## Key Design Choices

**Summary statistics (14 total):** drawn from all three datasets. The infected time-series alone cannot separate β from ρ — total rewiring events (B1, Spearman 0.65 for ρ) and std of final degree (C2, Spearman 0.83 for ρ) provide two independent probes of ρ through Dataset 2 and Dataset 3.

**Distance:** normalised Euclidean, with each statistic divided by its standard deviation across 200 pilot simulations. This prevents high-scale statistics (e.g. total rewires ~545) from dominating low-scale ones (e.g. final infected fraction ~0.00).

**Tolerance ε:** set as the 5th percentile of 300 pilot distances, targeting ~5% acceptance (area ratio interpretation).

**SMC-ABC kernel:** multivariate Gaussian with covariance = 2 × weighted empirical covariance of the current particle population. This adapts to the β–ρ correlation structure, proposing along the confounding ridge.

---

## Simulator

The original `simulator.py` (provided by the course) implements the adaptive-network SIR model. `simulator_fast.py` is a Numba JIT-compiled drop-in replacement with identical inputs and outputs:

```python
from simulator_fast import simulate   # or: from simulator import simulate

rng = np.random.default_rng(42)
infected_fraction, rewire_counts, degree_histogram = simulate(
    beta=0.16, gamma=0.08, rho=0.30, rng=rng
)
```

The JIT compiles on first call (~5s) and is then reused from cache.

---

## References

- Beaumont, M. A., Zhang, W., and Balding, D. J. (2002). Approximate Bayesian Computation in Population Genetics. *Genetics*, 162(4), 2025–2035.
- Beaumont, M. A., Cornuet, J., Marin, J., and Robert, C. P. (2009). Adaptive Approximate Bayesian Computation. *Biometrika*, 96(4), 983–990.
- Gross, T., D'Lima, C. J. D., and Blasius, B. (2006). Epidemic dynamics on an adaptive network. *Physical Review Letters*, 96(20), 208701.
- Toni, T., Welch, D., Strelkowa, N., Ipsen, A., and Stumpf, M. P. H. (2009). Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems. *J. Royal Society Interface*, 6(31), 187–202.
