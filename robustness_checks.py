"""
robustness_checks.py
--------------------
Comment 4: Robustness of SMC-ABC posterior.

Rerun SMC-ABC with:
  (A) A different random seed (seed=123 instead of seed=42)
  (B) A tighter tolerance (25th percentile instead of 50th)
  (C) A looser tolerance (75th percentile instead of 50th)

Report how far the posterior moves across these variants.
If the posterior is stable, the inference is trustworthy.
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


def simulate_distance(theta, s_obs, scales, n_reps=40, rng=None):
    if rng is None: rng = np.random.default_rng()
    inf_ts, rew_ts, deg_hist = run_replicates(
        theta[0], theta[1], theta[2], n_reps=n_reps, rng=rng)
    s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)
    return float(np.sqrt(np.mean(((s_obs - s_sim) / scales)**2)))


def smc_abc_run(s_obs, scales, N=300, alpha=0.5, min_acc=0.015,
                T_max=12, n_reps=40, seed=42, label=""):
    """Run SMC-ABC with given hyperparameters. Returns final particles/weights."""
    rng = np.random.default_rng(seed)
    print(f"\n=== {label} (seed={seed}, alpha={alpha}) ===")

    # Gen 0
    particles = np.zeros((N, 3)); distances = np.zeros(N)
    for i in range(N):
        theta = rng.uniform(LO, HI)
        d = simulate_distance(theta, s_obs, scales, n_reps, rng)
        particles[i] = theta; distances[i] = d

    weights = np.ones(N) / N
    eps = np.quantile(distances, alpha)
    total_sims = N
    print(f"  Gen 0: eps={eps:.4f}")

    for t in range(1, T_max + 1):
        prev_p, prev_w = particles.copy(), weights.copy()
        mu   = np.average(prev_p, weights=prev_w, axis=0)
        diff = prev_p - mu
        cov  = sum(prev_w[i] * np.outer(diff[i], diff[i]) for i in range(N))
        cov  = 2.0 * cov + 1e-12 * np.eye(3)

        new_p = np.zeros((N, 3)); new_d = np.zeros(N); new_w = np.zeros(N)
        n_prop = 0; n_acc = 0

        while n_acc < N:
            j = rng.choice(N, p=prev_w)
            theta = rng.multivariate_normal(prev_p[j], cov)
            n_prop += 1
            if not (np.all(theta >= LO) and np.all(theta <= HI)):
                continue
            d = simulate_distance(theta, s_obs, scales, n_reps, rng)
            total_sims += 1
            if not np.isfinite(d) or d >= eps:
                continue
            kd = sum(prev_w[k] * mvn.pdf(theta, prev_p[k], cov) for k in range(N))
            new_p[n_acc] = theta; new_d[n_acc] = d
            new_w[n_acc] = (1.0 / PRIOR_VOL) / (kd + 1e-300)
            n_acc += 1

        new_w /= new_w.sum()
        ess = 1.0 / np.sum(new_w**2)
        if ess < N / 2:
            idx = rng.choice(N, size=N, replace=True, p=new_w)
            new_p = new_p[idx]; new_d = new_d[idx]
            new_w = np.ones(N) / N

        acc_rate = n_acc / n_prop
        particles = new_p; weights = new_w; distances = new_d
        eps = np.quantile(distances, alpha)
        print(f"  Gen {t}: eps={eps:.4f}  acc={acc_rate*100:.1f}%  sims={total_sims}")

        if acc_rate < min_acc:
            print("  Stopping: acceptance below threshold")
            break

    return particles, weights, total_sims


def wquantile(vals, w, q):
    w = w / w.sum()
    idx = np.argsort(vals)
    cdf = np.cumsum(w[idx])
    return float(vals[idx[np.searchsorted(cdf, q)]])


def plot_robustness(results, save_path="robustness_checks.png"):
    """Plot posteriors across all robustness variants."""
    params = ["beta", "gamma", "rho"]
    labels = ["beta (infection)", "gamma (recovery)", "rho (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Robustness Checks: SMC-ABC Posterior Stability",
                 fontsize=11, fontweight="bold")

    colors = {"Baseline (seed=42, alpha=0.50)": "#E53935",
              "Different seed (seed=123, alpha=0.50)": "#1E88E5",
              "Tighter tolerance (seed=42, alpha=0.25)": "#43A047",
              "Looser tolerance (seed=42, alpha=0.75)": "#FB8C00"}

    print("\nRobustness summary (median [5th, 95th]):")
    print(f"{'Variant':<40} {'beta':>18} {'gamma':>18} {'rho':>18}")
    print("-"*96)

    for label, (fp, fw) in results.items():
        col = colors.get(label, "#888888")
        fw_n = fw / fw.sum()

        row = [label]
        for ax, pi, pl, bd in zip(axes, range(3), labels, bounds):
            lo  = wquantile(fp[:,pi], fw_n, 0.05)
            med = wquantile(fp[:,pi], fw_n, 0.50)
            hi  = wquantile(fp[:,pi], fw_n, 0.95)

            w_rep = np.clip(np.round(fw_n * len(fw_n) * 10).astype(int), 0, None)
            expanded = np.repeat(fp[:,pi], w_rep)
            ax.hist(expanded, bins=20, density=True, histtype="step",
                    color=col, lw=2, label=label)
            ax.set_xlabel(pl); ax.set_ylabel("Density")
            ax.set_xlim(bd); ax.grid(alpha=0.3)
            row.append(f"{med:.3f} [{lo:.3f},{hi:.3f}]")

        print(f"{row[0]:<40} {row[1]:>18} {row[2]:>18} {row[3]:>18}")

    axes[0].legend(fontsize=6.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {save_path}")


if __name__ == "__main__":
    print("Loading observed data and scales...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs  = compute_summary_stats(inf_obs, rew_obs, deg_obs)
    scales = np.load("abc_scales.npy")

    results = {}

    # Load baseline (already run)
    smc_base = np.load("smc_accepted.npz")
    results["Baseline (seed=42, alpha=0.50)"] = (
        smc_base["particles"], smc_base["weights"])

    # Variant A: different seed
    fp_a, fw_a, _ = smc_abc_run(s_obs, scales, N=300, alpha=0.50,
                                  seed=123, label="Different seed")
    np.savez("smc_robust_seed123.npz", particles=fp_a, weights=fw_a)
    results["Different seed (seed=123, alpha=0.50)"] = (fp_a, fw_a)

    # Variant B: tighter tolerance
    fp_b, fw_b, _ = smc_abc_run(s_obs, scales, N=300, alpha=0.25,
                                  seed=42, label="Tighter tolerance")
    np.savez("smc_robust_tight.npz", particles=fp_b, weights=fw_b)
    results["Tighter tolerance (seed=42, alpha=0.25)"] = (fp_b, fw_b)

    # Variant C: looser tolerance
    fp_c, fw_c, _ = smc_abc_run(s_obs, scales, N=300, alpha=0.75,
                                  seed=42, label="Looser tolerance")
    np.savez("smc_robust_loose.npz", particles=fp_c, weights=fw_c)
    results["Looser tolerance (seed=42, alpha=0.75)"] = (fp_c, fw_c)

    plot_robustness(results)
    print("\nAll done.")
