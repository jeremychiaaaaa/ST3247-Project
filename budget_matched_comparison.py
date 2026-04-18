"""
budget_matched_comparison.py
-----------------------------
Comment 3: Budget-matched comparison.

SMC-ABC used 98,775 simulations vs rejection ABC's 8,368.
Part of the narrower posterior may be due to budget, not method.

This script runs SMC-ABC with a budget cap of ~8,368 simulations
(matching rejection ABC) and compares the resulting posteriors:
  - Rejection ABC        (8,368 sims)
  - SMC-ABC budget-cap   (~8,368 sims)
  - SMC-ABC full run     (98,775 sims)

This isolates whether SMC-ABC's improvement is algorithmic or
simply due to using more simulations.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
from scipy.stats import multivariate_normal as mvn

from summary_stats import (
    load_observed_data, compute_summary_stats, run_replicates
)

LO = np.array([0.05, 0.02, 0.00])
HI = np.array([0.50, 0.20, 0.80])
PRIOR_VOL = np.prod(HI - LO)

BUDGET_CAP = 8_368    # match rejection ABC exactly


def simulate_distance(theta, s_obs, scales, n_reps=40, rng=None):
    if rng is None: rng = np.random.default_rng()
    inf_ts, rew_ts, deg_hist = run_replicates(
        theta[0], theta[1], theta[2], n_reps=n_reps, rng=rng)
    s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)
    return float(np.sqrt(np.mean(((s_obs - s_sim) / scales)**2)))


def smc_abc_budget_capped(s_obs, scales, budget=8368, N=300, alpha=0.5,
                           n_reps=40, seed=7):
    """Run SMC-ABC but stop as soon as total simulations >= budget."""
    rng = np.random.default_rng(seed)
    total_sims = 0
    history = []

    # Generation 0
    particles = np.zeros((N, 3))
    distances = np.zeros(N)
    for i in range(N):
        theta = rng.uniform(LO, HI)
        d = simulate_distance(theta, s_obs, scales, n_reps, rng)
        particles[i] = theta; distances[i] = d
        total_sims += 1

    weights = np.ones(N) / N
    eps = np.quantile(distances, alpha)
    history.append(dict(particles=particles.copy(), weights=weights.copy(),
                        epsilon=eps, distances=distances.copy()))
    print(f"  Gen 0: eps={eps:.4f}, sims={total_sims}")

    for t in range(1, 20):
        if total_sims >= budget:
            print(f"  Budget exhausted at gen {t} ({total_sims} sims)")
            break

        prev_p, prev_w = history[-1]["particles"], history[-1]["weights"]
        eps_t = history[-1]["epsilon"]

        mu   = np.average(prev_p, weights=prev_w, axis=0)
        diff = prev_p - mu
        cov  = sum(prev_w[i] * np.outer(diff[i], diff[i]) for i in range(N))
        cov  = 2.0 * cov + 1e-12 * np.eye(3)

        new_p = np.zeros((N, 3)); new_d = np.zeros(N); new_w = np.zeros(N)
        n_prop = 0; n_acc = 0

        while n_acc < N:
            if total_sims >= budget:
                # Fill remaining with resampled from prev population
                if n_acc > 0:
                    # Use what we have
                    break
                else:
                    break
            j = rng.choice(N, p=prev_w)
            theta = rng.multivariate_normal(prev_p[j], cov)
            n_prop += 1
            if not (np.all(theta >= LO) and np.all(theta <= HI)):
                continue
            d = simulate_distance(theta, s_obs, scales, n_reps, rng)
            total_sims += 1
            if not np.isfinite(d) or d >= eps_t:
                continue
            kd = sum(prev_w[k] * mvn.pdf(theta, prev_p[k], cov) for k in range(N))
            new_p[n_acc] = theta; new_d[n_acc] = d
            new_w[n_acc] = (1.0 / PRIOR_VOL) / (kd + 1e-300)
            n_acc += 1

        if n_acc == 0:
            break

        # Use only accepted particles
        new_p = new_p[:n_acc]; new_d = new_d[:n_acc]; new_w = new_w[:n_acc]
        new_w /= new_w.sum()
        ess = 1.0 / np.sum(new_w**2)
        if ess < n_acc / 2 and n_acc > 10:
            idx = rng.choice(n_acc, size=n_acc, replace=True, p=new_w)
            new_p = new_p[idx]; new_d = new_d[idx]
            new_w = np.ones(n_acc) / n_acc

        acc_rate = n_acc / n_prop if n_prop > 0 else 0
        eps_next = np.quantile(new_d, alpha)
        history.append(dict(particles=new_p.copy(), weights=new_w.copy(),
                            epsilon=eps_next, distances=new_d.copy()))
        print(f"  Gen {t}: eps={eps_next:.4f}  acc={acc_rate*100:.1f}%  "
              f"n_acc={n_acc}  total_sims={total_sims}")

    return history, total_sims


def wquantile(vals, w, q):
    w = w / w.sum()
    idx = np.argsort(vals)
    cdf = np.cumsum(w[idx])
    return float(vals[idx[np.searchsorted(cdf, q)]])


def plot_budget_comparison(rej_data, smc_cap_hist, smc_full_data,
                           save_path="budget_matched_comparison.png"):
    """Three-way comparison at the same budget."""
    rej_theta = np.column_stack([rej_data["beta"], rej_data["gamma"], rej_data["rho"]])
    rej_w     = np.ones(len(rej_theta)) / len(rej_theta)

    smc_cap_final = smc_cap_hist[-1]
    cap_p = smc_cap_final["particles"]
    cap_w = smc_cap_final["weights"] / smc_cap_final["weights"].sum()

    full_p = smc_full_data["particles"]
    full_w = smc_full_data["weights"] / smc_full_data["weights"].sum()

    params = ["beta", "gamma", "rho"]
    labels = ["beta (infection)", "gamma (recovery)", "rho (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Budget-Matched Comparison: Is SMC-ABC's Improvement Algorithmic?",
                 fontsize=11, fontweight="bold")

    print("\nBudget-matched comparison:")
    print(f"{'Method':<30} {'beta CI':>15} {'gamma CI':>15} {'rho CI':>15}")
    print("-"*77)

    for ax, pi, pl, bd in zip(axes, range(3), labels, bounds):
        # Rejection ABC
        lo_r = np.percentile(rej_theta[:,pi], 5)
        hi_r = np.percentile(rej_theta[:,pi], 95)
        ax.hist(rej_theta[:,pi], bins=20, density=True,
                color="lightgrey", alpha=0.8, label=f"Rejection ABC (8,368 sims)")

        # SMC budget-capped
        lo_c = wquantile(cap_p[:,pi], cap_w, 0.05)
        hi_c = wquantile(cap_p[:,pi], cap_w, 0.95)
        w_rep = np.clip(np.round(cap_w * len(cap_w) * 10).astype(int), 0, None)
        ax.hist(np.repeat(cap_p[:,pi], w_rep), bins=20, density=True,
                histtype="step", color="#FF9800", lw=2,
                label=f"SMC-ABC ~8,368 sims (budget-capped)")

        # SMC full
        lo_f = wquantile(full_p[:,pi], full_w, 0.05)
        hi_f = wquantile(full_p[:,pi], full_w, 0.95)
        w_rep2 = np.clip(np.round(full_w * len(full_w) * 10).astype(int), 0, None)
        ax.hist(np.repeat(full_p[:,pi], w_rep2), bins=20, density=True,
                histtype="step", color="#E53935", lw=2,
                label=f"SMC-ABC 98,775 sims (full)")

        ax.set_xlabel(pl); ax.set_ylabel("Density")
        ax.set_xlim(bd); ax.legend(fontsize=6.5); ax.grid(alpha=0.3)

    # Print table
    for pi, pname in enumerate(params):
        lo_r = np.percentile(rej_theta[:,pi], 5); hi_r = np.percentile(rej_theta[:,pi], 95)
        lo_c = wquantile(cap_p[:,pi], cap_w, 0.05); hi_c = wquantile(cap_p[:,pi], cap_w, 0.95)
        lo_f = wquantile(full_p[:,pi], full_w, 0.05); hi_f = wquantile(full_p[:,pi], full_w, 0.95)
        print(f"{'Rejection ABC':<30} [{lo_r:.3f},{hi_r:.3f}] width={hi_r-lo_r:.3f}")
        print(f"{'SMC budget-capped':<30} [{lo_c:.3f},{hi_c:.3f}] width={hi_c-lo_c:.3f}")
        print(f"{'SMC full':<30} [{lo_f:.3f},{hi_f:.3f}] width={hi_f-lo_f:.3f}")
        print()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


if __name__ == "__main__":
    # Load observed data
    print("Loading observed data and scales...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs  = compute_summary_stats(inf_obs, rew_obs, deg_obs)
    scales = np.load("abc_scales.npy")

    # Load existing results
    rej_data  = np.load("abc_accepted.npz")
    smc_full  = np.load("smc_accepted.npz")

    # Run budget-capped SMC-ABC
    print(f"\nRunning budget-capped SMC-ABC (~{BUDGET_CAP} sims)...")
    cap_history, n_used = smc_abc_budget_capped(
        s_obs, scales, budget=BUDGET_CAP, N=300, n_reps=40, seed=7)
    print(f"Budget-capped SMC-ABC used {n_used} simulations")

    np.savez("smc_budget_capped.npz",
             particles=cap_history[-1]["particles"],
             weights=cap_history[-1]["weights"])

    plot_budget_comparison(rej_data, cap_history, smc_full)
    print("\nAll done.")
