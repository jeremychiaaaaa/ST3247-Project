"""
summary_stats_analysis.py
--------------------------
Part 3: Investigating which summary statistics are informative for which
parameters in the adaptive-network SIR model.

Key challenge identified in the project brief:
  beta and rho can both suppress an epidemic through DIFFERENT mechanisms:
    - High beta  -> fast, large epidemic
    - High rho   -> susceptibles escape quickly, smaller epidemic
    - High gamma -> short infectious period, smaller epidemic

  Looking only at infected fraction time-series may confound beta and rho.
  Rewiring counts and degree histograms carry independent information.

This script:
  1. Runs a Latin Hypercube sample over the prior.
  2. Computes all summary statistics.
  3. Estimates mutual information / correlation between each statistic
     and each parameter to rank informativeness.
  4. Compares ABC posterior quality under three summary statistic sets:
       SET A: infected time-series stats only
       SET B: infected + rewiring stats
       SET C: all stats (A + B + degree histogram stats)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from summary_stats import (
    load_observed_data,
    compute_summary_stats,
    run_replicates,
    STAT_NAMES,
)

# Indices of each stat group within the full summary stat vector
IDX_A = list(range(7))          # infected time-series stats
IDX_B = list(range(7, 11))      # rewiring stats
IDX_C = list(range(11, 14))     # degree histogram stats
IDX_AB  = IDX_A + IDX_B
IDX_ABC = IDX_A + IDX_B + IDX_C   # all

STAT_SETS = {
    "SET A (infected only)":        IDX_A,
    "SET B (infected + rewiring)":  IDX_AB,
    "SET C (all statistics)":       IDX_ABC,
}

PRIOR_BOUNDS = {
    "beta":  (0.05, 0.50),
    "gamma": (0.02, 0.20),
    "rho":   (0.00, 0.80),
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LATIN HYPERCUBE DESIGN
# ─────────────────────────────────────────────────────────────────────────────

def latin_hypercube(n_samples, rng):
    """Simple Latin Hypercube sample over the 3D prior space.

    Returns an (n_samples, 3) array with columns [beta, gamma, rho].
    """
    perm = np.column_stack([
        rng.permutation(n_samples) for _ in range(3)
    ])  # (n_samples, 3)
    u = (perm + rng.random((n_samples, 3))) / n_samples   # uniform on each stratum

    # Scale to prior bounds
    params = np.zeros((n_samples, 3))
    params[:, 0] = PRIOR_BOUNDS["beta"][0]  + u[:, 0] * (PRIOR_BOUNDS["beta"][1]  - PRIOR_BOUNDS["beta"][0])
    params[:, 1] = PRIOR_BOUNDS["gamma"][0] + u[:, 1] * (PRIOR_BOUNDS["gamma"][1] - PRIOR_BOUNDS["gamma"][0])
    params[:, 2] = PRIOR_BOUNDS["rho"][0]   + u[:, 2] * (PRIOR_BOUNDS["rho"][1]   - PRIOR_BOUNDS["rho"][0])
    return params


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SENSITIVITY ANALYSIS: SPEARMAN CORRELATIONS
# ─────────────────────────────────────────────────────────────────────────────

def run_sensitivity_analysis(n_samples=300, n_reps=40, rng=None, verbose=True):
    """Run simulations across the prior and compute Spearman rank correlations
    between each summary statistic and each parameter.

    Higher |rho_S| means the statistic is more informative about that parameter.
    """
    if rng is None:
        rng = np.random.default_rng(10)

    print(f"Running {n_samples} simulations for sensitivity analysis...")
    params = latin_hypercube(n_samples, rng)
    all_stats = []

    for i, (b, g, r) in enumerate(params):
        if verbose and i % 50 == 0:
            print(f"  {i}/{n_samples}")
        inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=n_reps, rng=rng)
        s = compute_summary_stats(inf_ts, rew_ts, deg_hist)
        all_stats.append(s)

    all_stats = np.array(all_stats)   # (n_samples, n_stats)

    # Spearman correlation between each stat and each parameter
    n_stats = all_stats.shape[1]
    param_names = ["beta", "gamma", "rho"]
    corr_matrix = np.zeros((n_stats, 3))

    for s_idx in range(n_stats):
        for p_idx, pname in enumerate(param_names):
            rho_s, _ = spearmanr(params[:, p_idx], all_stats[:, s_idx])
            corr_matrix[s_idx, p_idx] = rho_s

    return params, all_stats, corr_matrix


def plot_sensitivity_heatmap(corr_matrix, save_path="sensitivity_heatmap.png"):
    """Plot a heatmap of |Spearman correlation| between stats and parameters."""
    fig, ax = plt.subplots(figsize=(6, 9))

    abs_corr = np.abs(corr_matrix)
    im = ax.imshow(abs_corr, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(3))
    ax.set_xticklabels([r"$\beta$", r"$\gamma$", r"$\rho$"], fontsize=12)
    ax.set_yticks(range(len(STAT_NAMES)))
    ax.set_yticklabels(STAT_NAMES, fontsize=8)
    ax.set_title("|Spearman Correlation|\nSummary Statistic vs Parameter", fontsize=11)

    # Add text values
    for i in range(len(STAT_NAMES)):
        for j in range(3):
            ax.text(j, i, f"{abs_corr[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs_corr[i, j] < 0.6 else "white")

    # Draw dividers between stat groups
    for y in [6.5, 10.5]:
        ax.axhline(y, color="white", lw=2)

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved sensitivity heatmap to {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ABC UNDER DIFFERENT SUMMARY STAT SETS
# ─────────────────────────────────────────────────────────────────────────────

def abc_with_stat_set(s_obs, all_params, all_stats, stat_indices, epsilon_quantile=0.05):
    """Perform rejection ABC using only a subset of statistics.

    Uses the pre-computed simulation bank (all_params, all_stats) so
    no new simulations are needed — just re-filter with different stat subsets.

    Parameters
    ----------
    s_obs          : full observed summary stat vector
    all_params     : (n_samples, 3) array from the simulation bank
    all_stats      : (n_samples, n_stats) array
    stat_indices   : which stat indices to use
    epsilon_quantile: fraction of proposals to accept

    Returns
    -------
    accepted_params : (n_accepted, 3) array
    """
    s_obs_sub  = s_obs[stat_indices]
    sims_sub   = all_stats[:, stat_indices]

    # Normalise by std across simulations
    scales = sims_sub.std(axis=0)
    scales = np.where(scales < 1e-8, 1.0, scales)

    diffs    = (sims_sub - s_obs_sub) / scales
    distances = np.sqrt(np.mean(diffs**2, axis=1))

    epsilon = np.quantile(distances, epsilon_quantile)
    mask    = distances <= epsilon
    return all_params[mask], epsilon


def plot_posterior_comparison(s_obs, all_params, all_stats, save_path="stat_set_comparison.png"):
    """Compare posterior marginals under different summary stat sets."""
    param_names  = ["beta", "gamma", "rho"]
    param_labels = [r"$\beta$ (infection)", r"$\gamma$ (recovery)", r"$\rho$ (rewiring)"]
    prior_bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]

    set_colors = {
        "SET A (infected only)":        "#E53935",
        "SET B (infected + rewiring)":  "#1E88E5",
        "SET C (all statistics)":       "#43A047",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Posterior Comparison Across Summary Statistic Sets\n(5% acceptance threshold)",
                 fontsize=12, fontweight="bold")

    for set_name, stat_idxs in STAT_SETS.items():
        accepted, eps = abc_with_stat_set(s_obs, all_params, all_stats, stat_idxs)
        color = set_colors[set_name]
        label = f"{set_name}\n(n={len(accepted)}, ε={eps:.3f})"

        for ax, pname, plabel, bounds in zip(axes, param_names, param_labels, prior_bounds):
            pi = ["beta", "gamma", "rho"].index(pname)
            ax.hist(accepted[:, pi], bins=25, density=True, histtype="step",
                    color=color, lw=2, label=label, range=bounds)
            ax.set_xlabel(plabel, fontsize=10)
            ax.set_ylabel("Density", fontsize=9)
            ax.set_title(f"Posterior: {plabel}", fontsize=10)

    axes[0].legend(fontsize=6, loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved posterior comparison to {save_path}")


def plot_beta_rho_identifiability(s_obs, all_params, all_stats,
                                   save_path="beta_rho_identifiability.png"):
    """Show the beta-rho joint posterior under different stat sets.
    This is the key confounding pair: both affect epidemic size.
    """
    set_names   = list(STAT_SETS.keys())
    stat_idxs_list = list(STAT_SETS.values())
    titles = [
        "SET A: infected only\n(beta-rho confounding visible)",
        "SET B: + rewiring stats\n(partial separation)",
        "SET C: + degree histogram\n(best separation)",
    ]
    colors = ["#E53935", "#1E88E5", "#43A047"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(r"$\beta$–$\rho$ Joint Posterior: Can we separate them?",
                 fontsize=12, fontweight="bold")

    for ax, sname, sidx, title, color in zip(axes, set_names, stat_idxs_list, titles, colors):
        accepted, _ = abc_with_stat_set(s_obs, all_params, all_stats, sidx)
        ax.scatter(accepted[:, 0], accepted[:, 2], alpha=0.4, s=12, color=color)
        ax.set_xlabel(r"$\beta$ (infection)", fontsize=10)
        ax.set_ylabel(r"$\rho$ (rewiring)", fontsize=10)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0.05, 0.50)
        ax.set_ylim(0.00, 0.80)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved beta-rho identifiability plot to {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Load observed data
    print("Loading observed data...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs = compute_summary_stats(inf_obs, rew_obs, deg_obs)

    # Run sensitivity analysis
    params, all_stats, corr_matrix = run_sensitivity_analysis(n_samples=300, n_reps=40, rng=rng)
    np.save("sensitivity_params.npy", params)
    np.save("sensitivity_stats.npy", all_stats)
    np.save("sensitivity_corr.npy", corr_matrix)

    print("\n|Spearman Correlation| — Summary Stat vs Parameter:")
    print(f"{'Statistic':<45} {'beta':>6} {'gamma':>6} {'rho':>6}")
    print("-" * 65)
    for name, row in zip(STAT_NAMES, corr_matrix):
        print(f"{name:<45} {abs(row[0]):6.3f} {abs(row[1]):6.3f} {abs(row[2]):6.3f}")

    # Plots
    plot_sensitivity_heatmap(corr_matrix, "sensitivity_heatmap.png")
    plot_posterior_comparison(s_obs, params, all_stats, "stat_set_comparison.png")
    plot_beta_rho_identifiability(s_obs, params, all_stats, "beta_rho_identifiability.png")

    print("\nAll done.")
