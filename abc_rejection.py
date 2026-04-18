"""
abc_rejection.py
----------------
Part 2: Basic Rejection ABC for the adaptive-network SIR model.

Algorithm
---------
1. Draw (beta, gamma, rho) from the prior (all Uniform).
2. Simulate n_reps replicates with those parameters.
3. Compute summary statistics on the simulated data.
4. Accept if the distance to the observed summary stats is <= epsilon.
5. Repeat until n_accepted samples are collected.

Choices documented here:
  - Summary statistics: see summary_stats.py (14 statistics from all 3 data sources)
  - Distance: weighted Euclidean, normalised by pilot-sample standard deviations
  - Tolerance epsilon: chosen so ~1-5% of proposals are accepted
  - n_reps: 40 (same as observed data, to match variability)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product

from summary_stats import (
    load_observed_data,
    compute_summary_stats,
    run_replicates,
    STAT_NAMES,
)


# ─────────────────────────────────────────────────────────────────────────────
# PRIOR SAMPLING
# ─────────────────────────────────────────────────────────────────────────────

PRIOR_BOUNDS = {
    "beta":  (0.05, 0.50),
    "gamma": (0.02, 0.20),
    "rho":   (0.00, 0.80),
}

def sample_prior(rng):
    beta  = rng.uniform(*PRIOR_BOUNDS["beta"])
    gamma = rng.uniform(*PRIOR_BOUNDS["gamma"])
    rho   = rng.uniform(*PRIOR_BOUNDS["rho"])
    return beta, gamma, rho


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISATION WEIGHTS (from pilot run)
# ─────────────────────────────────────────────────────────────────────────────

def estimate_normalisation_scales(n_pilot=200, n_reps=40, rng=None):
    """Run a pilot ABC to estimate the standard deviation of each summary
    statistic under the prior. These are used to normalise the distance
    so no single statistic dominates.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    print(f"Running pilot with {n_pilot} simulations to estimate scales...")
    stats_list = []
    for i in range(n_pilot):
        if i % 50 == 0:
            print(f"  Pilot {i}/{n_pilot}")
        b, g, r = sample_prior(rng)
        inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=n_reps, rng=rng)
        s = compute_summary_stats(inf_ts, rew_ts, deg_hist)
        stats_list.append(s)

    stats_arr = np.array(stats_list)
    scales = stats_arr.std(axis=0)
    scales = np.where(scales < 1e-8, 1.0, scales)  # avoid division by zero
    print("Normalisation scales estimated.")
    return scales


# ─────────────────────────────────────────────────────────────────────────────
# DISTANCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def weighted_distance(s_obs, s_sim, scales):
    """Normalised Euclidean distance between two summary statistic vectors."""
    diff = (s_obs - s_sim) / scales
    return np.sqrt(np.mean(diff**2))


# ─────────────────────────────────────────────────────────────────────────────
# REJECTION ABC
# ─────────────────────────────────────────────────────────────────────────────

def rejection_abc(
    s_obs,
    scales,
    epsilon,
    n_accepted=500,
    n_reps=40,
    max_iter=50_000,
    rng=None,
    verbose=True,
):
    """Run rejection ABC and return accepted parameter samples.

    Parameters
    ----------
    s_obs     : observed summary statistic vector
    scales    : normalisation scales (from pilot)
    epsilon   : acceptance threshold
    n_accepted: number of accepted samples to collect
    n_reps    : replicates per simulation (match observed)
    max_iter  : hard cap on total proposals
    rng       : numpy RNG

    Returns
    -------
    accepted  : dict with keys 'beta', 'gamma', 'rho', 'distance'
    n_proposed: total proposals made
    """
    if rng is None:
        rng = np.random.default_rng(42)

    accepted = {"beta": [], "gamma": [], "rho": [], "distance": []}
    n_proposed = 0

    while len(accepted["beta"]) < n_accepted and n_proposed < max_iter:
        b, g, r = sample_prior(rng)
        inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=n_reps, rng=rng)
        s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)

        d = weighted_distance(s_obs, s_sim, scales)
        n_proposed += 1

        if d <= epsilon:
            accepted["beta"].append(b)
            accepted["gamma"].append(g)
            accepted["rho"].append(r)
            accepted["distance"].append(d)

        if verbose and n_proposed % 100 == 0:
            n_acc = len(accepted["beta"])
            rate = n_acc / n_proposed * 100
            print(f"  Proposed: {n_proposed:5d} | Accepted: {n_acc:4d} | Rate: {rate:.1f}%")

    for k in accepted:
        accepted[k] = np.array(accepted[k])

    return accepted, n_proposed


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def plot_posteriors(accepted, save_path="abc_posteriors.png"):
    """Plot marginal posteriors and pairwise joint posteriors."""
    params = ["beta", "gamma", "rho"]
    labels = [r"$\beta$ (infection)", r"$\gamma$ (recovery)", r"$\rho$ (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    fig.suptitle("Rejection ABC — Approximate Posterior", fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#4CAF50", "#FF5722"]

    for i, (pi, li, bi, ci) in enumerate(zip(params, labels, bounds, colors)):
        for j, (pj, lj, bj, cj) in enumerate(zip(params, labels, bounds, colors)):
            ax = axes[i, j]
            if i == j:
                # Diagonal: marginal histogram
                ax.hist(accepted[pi], bins=30, density=True, color=ci, alpha=0.75, edgecolor="white")
                ax.axvline(np.median(accepted[pi]), color="black", lw=1.5, linestyle="--",
                           label=f"median={np.median(accepted[pi]):.3f}")
                ax.set_xlabel(li, fontsize=9)
                ax.set_ylabel("Density", fontsize=8)
                ax.legend(fontsize=7)
                ax.set_xlim(bi)
            elif j < i:
                # Lower triangle: 2D scatter / KDE
                ax.scatter(accepted[pj], accepted[pi], alpha=0.2, s=8, color="#555555")
                ax.set_xlabel(lj, fontsize=9)
                ax.set_ylabel(li, fontsize=9)
                ax.set_xlim(bounds[j])
                ax.set_ylim(bounds[i])
            else:
                # Upper triangle: empty
                ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved posterior plot to {save_path}")


def plot_observed_vs_simulated(s_obs, accepted, scales, n_check=5, rng=None,
                                save_path="abc_fit_check.png"):
    """Posterior predictive check: simulate from accepted params and overlay."""
    if rng is None:
        rng = np.random.default_rng(99)

    inf_obs, rew_obs, _ = load_observed_data()
    mean_inf_obs = inf_obs.mean(axis=0)
    mean_rew_obs = rew_ts_mean = rew_obs.mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Posterior Predictive Check", fontsize=13, fontweight="bold")

    T = 200
    t = np.arange(T + 1)

    # Draw n_check samples from the posterior
    idxs = rng.choice(len(accepted["beta"]), size=n_check, replace=False)
    for idx in idxs:
        b = accepted["beta"][idx]
        g = accepted["gamma"][idx]
        r = accepted["rho"][idx]
        inf_ts, rew_ts, _ = run_replicates(b, g, r, n_reps=40, rng=rng)
        axes[0].plot(t, inf_ts.mean(axis=0), alpha=0.4, color="#2196F3", lw=1)
        axes[1].plot(t, rew_ts.mean(axis=0), alpha=0.4, color="#FF5722", lw=1)

    # Overlay observed
    axes[0].plot(t, mean_inf_obs, color="black", lw=2, label="Observed mean")
    axes[0].set_title("Infected Fraction Over Time")
    axes[0].set_xlabel("Time step")
    axes[0].set_ylabel("Infected fraction")
    axes[0].legend()

    axes[1].plot(t, mean_rew_obs, color="black", lw=2, label="Observed mean")
    axes[1].set_title("Rewire Count Over Time")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Rewire count")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved predictive check to {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # ── Load observed data ──────────────────────────────────────────────────
    print("Loading observed data...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs = compute_summary_stats(inf_obs, rew_obs, deg_obs)
    print(f"Observed summary stats ({len(s_obs)} statistics):")
    for name, val in zip(STAT_NAMES, s_obs):
        print(f"  {name}: {val:.4f}")

    # ── Pilot run for normalisation ─────────────────────────────────────────
    scales = estimate_normalisation_scales(n_pilot=200, n_reps=40, rng=rng)
    np.save("abc_scales.npy", scales)

    # ── Choose epsilon from pilot distances ─────────────────────────────────
    # We use the 5th percentile of pilot distances as our tolerance
    print("\nEstimating epsilon from pilot distances...")
    pilot_dists = []
    rng2 = np.random.default_rng(1)
    for _ in range(300):
        b, g, r = sample_prior(rng2)
        inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=40, rng=rng2)
        s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)
        pilot_dists.append(weighted_distance(s_obs, s_sim, scales))
    pilot_dists = np.array(pilot_dists)
    epsilon = np.percentile(pilot_dists, 5)
    print(f"Chosen epsilon (5th percentile of pilot): {epsilon:.4f}")

    # ── Run rejection ABC ───────────────────────────────────────────────────
    print(f"\nRunning rejection ABC (target: 500 accepted, epsilon={epsilon:.4f})...")
    accepted, n_proposed = rejection_abc(
        s_obs, scales, epsilon=epsilon, n_accepted=500, n_reps=40, rng=rng
    )
    accept_rate = len(accepted["beta"]) / n_proposed * 100
    print(f"\nDone. Accepted: {len(accepted['beta'])} / {n_proposed} ({accept_rate:.2f}%)")

    # ── Save results ────────────────────────────────────────────────────────
    np.savez("abc_accepted.npz", **accepted)
    print("Saved accepted samples to abc_accepted.npz")

    # ── Print posterior summaries ───────────────────────────────────────────
    print("\nPosterior summaries (median [5th, 95th percentile]):")
    for param in ["beta", "gamma", "rho"]:
        vals = accepted[param]
        lo, med, hi = np.percentile(vals, [5, 50, 95])
        print(f"  {param}: {med:.3f}  [{lo:.3f}, {hi:.3f}]")

    # ── Plots ───────────────────────────────────────────────────────────────
    plot_posteriors(accepted, save_path="abc_posteriors.png")
    plot_observed_vs_simulated(s_obs, accepted, scales, save_path="abc_fit_check.png")
    print("\nAll done.")
