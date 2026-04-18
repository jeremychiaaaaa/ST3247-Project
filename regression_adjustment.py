"""
regression_adjustment.py
------------------------
Part 4 (Method 2): Regression Adjustment ABC.
Beaumont, Zhang, and Balding (2002).

Fixed version: uses only the 6 most informative summary statistics
(selected from Part 3 sensitivity analysis) to avoid overfitting
with 500 samples and 14 statistics.

Selected stats (highest Spearman correlations, non-redundant):
  A6: log_growth_rate       -> beta signal
  A5: frac_steps_above_5pct -> gamma signal  
  A3: final_infected        -> gamma signal
  B1: total_rewires         -> rho signal (clean, exclusive)
  C2: std_final_degree      -> rho signal (strongest in table)
  A2: t_peak_infected       -> beta/timing signal
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit

from summary_stats import (
    load_observed_data,
    compute_summary_stats,
    run_replicates,
    STAT_NAMES,
)

# Indices of selected stats from the full 14-stat vector
# A2=1, A3=2, A5=4, A6=5, B1=7, C2=12
SELECTED_STATS = [1, 2, 4, 5, 7, 12]

LO = np.array([0.05, 0.02, 0.00])
HI = np.array([0.50, 0.20, 0.80])


def logit_transform(theta, lo, hi, eps=1e-6):
    clipped = np.clip(theta, lo + eps, hi - eps)
    return np.log((clipped - lo) / (hi - clipped))


def logit_back(x, lo, hi):
    return lo + (hi - lo) * expit(x)


def regression_adjustment(theta_acc, ss_acc, s_obs, bounds=None,
                           use_logit=True, stat_indices=None, ridge=0.01):
    """
    Beaumont et al. (2002) local-linear regression adjustment.
    
    Parameters
    ----------
    stat_indices : which summary statistics to use (None = all)
    ridge        : ridge regression penalty to prevent overfitting
    """
    if bounds is None:
        bounds = [(LO[i], HI[i]) for i in range(3)]
    if stat_indices is not None:
        ss_acc = ss_acc[:, stat_indices]
        s_obs  = s_obs[stat_indices]

    N, n_params = theta_acc.shape

    # Standardize summary statistics
    ss_mean = ss_acc.mean(axis=0)
    ss_std  = ss_acc.std(axis=0)
    ss_std[ss_std < 1e-10] = 1.0
    S_std     = (ss_acc - ss_mean) / ss_std
    s_obs_std = (s_obs  - ss_mean) / ss_std

    # Epanechnikov kernel weights
    diffs     = S_std - s_obs_std
    distances = np.sqrt(np.sum(diffs**2, axis=1))
    delta     = distances.max() * 1.001
    t         = distances / delta
    weights   = np.where(t < 1.0, 1.0 - t**2, 0.0)
    if weights.sum() < 1e-10:
        print("Warning: all kernel weights zero")
        return theta_acc.copy(), weights

    # Logit-transform parameters
    if use_logit:
        theta_t = np.column_stack([
            logit_transform(theta_acc[:, j], bounds[j][0], bounds[j][1])
            for j in range(n_params)
        ])
    else:
        theta_t = theta_acc.copy()

    # Weighted ridge regression
    X   = np.column_stack([np.ones(N), diffs])    # (N, q+1)
    W   = weights
    XtW = X.T * W
    XtWX = XtW @ X
    # Ridge penalty on slope terms only (not intercept)
    R    = ridge * np.eye(XtWX.shape[0])
    R[0, 0] = 0.0   # no penalty on intercept
    XtWX += R

    theta_adj_t = np.zeros_like(theta_t)
    for j in range(n_params):
        coeffs         = np.linalg.solve(XtWX, XtW @ theta_t[:, j])
        beta_hat       = coeffs[1:]
        theta_adj_t[:, j] = theta_t[:, j] - diffs @ beta_hat

    # Back-transform
    if use_logit:
        theta_adj = np.column_stack([
            logit_back(theta_adj_t[:, j], bounds[j][0], bounds[j][1])
            for j in range(n_params)
        ])
    else:
        theta_adj = theta_adj_t.copy()

    return theta_adj, weights


def posterior_summaries(theta, weights, label=""):
    names  = ["beta", "gamma", "rho"]
    w      = weights / weights.sum()
    result = {}
    print(f"\nPosterior summaries — {label}:")
    for i, name in enumerate(names):
        vals  = theta[:, i]
        idx   = np.argsort(vals)
        cdf   = np.cumsum(w[idx])
        lo5   = float(vals[idx[np.searchsorted(cdf, 0.05)]])
        med   = float(vals[idx[np.searchsorted(cdf, 0.50)]])
        hi95  = float(vals[idx[np.searchsorted(cdf, 0.95)]])
        print(f"  {name}: {med:.3f}  [{lo5:.3f}, {hi95:.3f}]")
        result[name] = dict(median=med, lo=lo5, hi=hi95, ci_width=hi95 - lo5)
    return result


def plot_regression_adjustment(theta_rej, theta_adj, weights_adj,
                                save_path="regression_adjustment_posteriors.png"):
    params = ["beta", "gamma", "rho"]
    labels = [r"$\beta$ (infection)", r"$\gamma$ (recovery)", r"$\rho$ (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]
    colors = ["#2196F3", "#4CAF50", "#FF5722"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Regression-Adjusted ABC vs Rejection ABC",
                 fontsize=13, fontweight="bold")

    w_norm = weights_adj / weights_adj.sum()
    for ax, pi, pl, bd, col in zip(axes, range(3), labels, bounds, colors):
        ax.hist(theta_rej[:, pi], bins=25, density=True,
                color="lightgrey", alpha=0.8, label="Rejection ABC")
        w_rep = np.clip(np.round(w_norm * len(w_norm) * 10).astype(int), 0, None)
        adj_expanded = np.repeat(theta_adj[:, pi], w_rep)
        ax.hist(adj_expanded, bins=25, density=True, histtype="step",
                color=col, lw=2.5, label="Regression-adjusted")
        med_rej = np.median(theta_rej[:, pi])
        med_adj = np.average(theta_adj[:, pi], weights=w_norm)
        ax.axvline(med_rej, color="grey",  lw=1.5, linestyle="--",
                   label=f"Rej. median={med_rej:.3f}")
        ax.axvline(med_adj, color=col, lw=1.5, linestyle="-.",
                   label=f"Adj. median={med_adj:.3f}")
        ax.set_xlabel(pl); ax.set_ylabel("Density")
        ax.set_xlim(bd); ax.legend(fontsize=6.5); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


if __name__ == "__main__":
    print("Loading observed data...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs  = compute_summary_stats(inf_obs, rew_obs, deg_obs)
    scales = np.load("abc_scales.npy")

    print("Loading rejection ABC results...")
    rej_data  = np.load("abc_accepted.npz")
    rej_theta = np.column_stack([rej_data["beta"], rej_data["gamma"], rej_data["rho"]])
    N         = len(rej_theta)

    # Load pre-simulated summary stats (from first run)
    try:
        ss_acc = np.load("rejection_ss_acc.npy")
        print("Loaded rejection_ss_acc.npy")
    except FileNotFoundError:
        print(f"Re-simulating summary stats for {N} accepted samples...")
        rng    = np.random.default_rng(42)
        ss_acc = np.zeros((N, len(s_obs)))
        for i, (b, g, r) in enumerate(rej_theta):
            if i % 100 == 0:
                print(f"  {i}/{N}")
            inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=40, rng=rng)
            ss_acc[i] = compute_summary_stats(inf_ts, rew_ts, deg_hist)
        np.save("rejection_ss_acc.npy", ss_acc)

    print(f"\nUsing {len(SELECTED_STATS)} selected stats: "
          f"{[STAT_NAMES[i] for i in SELECTED_STATS]}")
    print("Applying regression adjustment (ridge=0.01)...")
    theta_adj, weights_adj = regression_adjustment(
        rej_theta, ss_acc, s_obs,
        stat_indices=SELECTED_STATS,
        ridge=0.01
    )

    np.savez("regression_adjusted.npz",
             theta=theta_adj, weights=weights_adj,
             beta=theta_adj[:, 0],
             gamma=theta_adj[:, 1],
             rho=theta_adj[:, 2])
    print("Saved regression_adjusted.npz")

    unif_w      = np.ones(N) / N
    rej_summary = posterior_summaries(rej_theta,  unif_w,      "Rejection ABC")
    adj_summary = posterior_summaries(theta_adj,  weights_adj, "Regression-Adjusted ABC")

    print("\nCI width comparison:")
    for name in ["beta", "gamma", "rho"]:
        r = rej_summary[name]["ci_width"]
        a = adj_summary[name]["ci_width"]
        print(f"  {name}: rejection={r:.3f}  adjusted={a:.3f}  ({(1-a/r)*100:.1f}% narrower)")

    plot_regression_adjustment(rej_theta, theta_adj, weights_adj)
    print("\nAll done.")
