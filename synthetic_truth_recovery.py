"""
synthetic_truth_recovery.py
---------------------------
Comment 1: Synthetic-truth recovery validation.

Choose a known (beta_true, gamma_true, rho_true), generate a fresh
dataset with the simulator, run SMC-ABC to infer, and check whether
the 90% credible interval covers the truth.

This is the key validation: if the pipeline can recover a known truth,
it gives us confidence the inference on the real data is genuine.

Usage:
  python synthetic_truth_recovery.py

Outputs:
  synthetic_truth_results.npz   -- SMC posterior samples
  synthetic_truth_check.png     -- figure showing truth vs posterior
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

from summary_stats import compute_summary_stats, run_replicates, STAT_NAMES

# ── True parameters (chosen inside the prior, close to our estimates) ─────────
BETA_TRUE  = 0.16
GAMMA_TRUE = 0.08
RHO_TRUE   = 0.30

LO = np.array([0.05, 0.02, 0.00])
HI = np.array([0.50, 0.20, 0.80])
PRIOR_VOL = np.prod(HI - LO)


def generate_synthetic_data(beta, gamma, rho, n_reps=40, seed=123):
    """Generate a synthetic observed dataset from known parameters."""
    rng = np.random.default_rng(seed)
    print(f"Generating synthetic data: beta={beta}, gamma={gamma}, rho={rho}")
    inf_ts, rew_ts, deg_hist = run_replicates(beta, gamma, rho, n_reps=n_reps, rng=rng)
    print(f"  Peak infected: {inf_ts.max(axis=1).mean():.3f}")
    print(f"  Total rewires: {rew_ts.sum(axis=1).mean():.0f}")
    return inf_ts, rew_ts, deg_hist


def estimate_scales(s_obs, n_pilot=200, n_reps=40, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    print(f"Estimating normalisation scales from {n_pilot} pilot runs...")
    stats_list = []
    for i in range(n_pilot):
        if i % 50 == 0: print(f"  {i}/{n_pilot}")
        b = rng.uniform(*LO[[0,1,2]][:1], *HI[[0]])  # sample beta
        b = rng.uniform(LO[0], HI[0])
        g = rng.uniform(LO[1], HI[1])
        r = rng.uniform(LO[2], HI[2])
        inf_ts, rew_ts, deg_hist = run_replicates(b, g, r, n_reps=n_reps, rng=rng)
        stats_list.append(compute_summary_stats(inf_ts, rew_ts, deg_hist))
    stats_arr = np.array(stats_list)
    scales = stats_arr.std(axis=0)
    scales[scales < 1e-8] = 1.0
    return scales


def simulate_distance(theta, s_obs, scales, n_reps=40, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    inf_ts, rew_ts, deg_hist = run_replicates(
        theta[0], theta[1], theta[2], n_reps=n_reps, rng=rng)
    s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)
    return float(np.sqrt(np.mean(((s_obs - s_sim) / scales)**2)))


def smc_abc_recovery(s_obs, scales, N=300, alpha=0.5, min_acc=0.015,
                     T_max=12, n_reps=40, seed=99):
    """Lightweight SMC-ABC for validation (N=300 for speed)."""
    from scipy.stats import multivariate_normal as mvn

    rng = np.random.default_rng(seed)
    history = []
    total_sims = 0

    # Generation 0
    print("Gen 0: sampling from prior...")
    particles = np.zeros((N, 3))
    distances = np.zeros(N)
    for i in range(N):
        theta = rng.uniform(LO, HI)
        d = simulate_distance(theta, s_obs, scales, n_reps, rng)
        particles[i] = theta
        distances[i] = d
        total_sims += 1

    weights = np.ones(N) / N
    eps = np.quantile(distances, alpha)
    history.append(dict(particles=particles.copy(), weights=weights.copy(),
                        epsilon=eps, distances=distances.copy()))
    print(f"  eps={eps:.4f}")

    for t in range(1, T_max + 1):
        prev_p = history[-1]["particles"]
        prev_w = history[-1]["weights"]
        eps_t  = history[-1]["epsilon"]

        mu   = np.average(prev_p, weights=prev_w, axis=0)
        diff = prev_p - mu
        cov  = sum(prev_w[i] * np.outer(diff[i], diff[i]) for i in range(N))
        cov  = 2.0 * cov + 1e-12 * np.eye(3)

        new_p = np.zeros((N, 3))
        new_d = np.zeros(N)
        new_w = np.zeros(N)
        n_prop = 0
        n_acc  = 0
        t0 = time.perf_counter()

        while n_acc < N:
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
            new_p[n_acc] = theta
            new_d[n_acc] = d
            new_w[n_acc] = (1.0 / PRIOR_VOL) / (kd + 1e-300)
            n_acc += 1

        new_w /= new_w.sum()
        ess = 1.0 / np.sum(new_w**2)
        if ess < N / 2:
            idx = rng.choice(N, size=N, replace=True, p=new_w)
            new_p = new_p[idx]; new_d = new_d[idx]
            new_w = np.ones(N) / N

        acc_rate = n_acc / n_prop
        eps_next = np.quantile(new_d, alpha)
        history.append(dict(particles=new_p.copy(), weights=new_w.copy(),
                            epsilon=eps_next, distances=new_d.copy()))

        print(f"  Gen {t}: eps={eps_next:.4f}  acc={acc_rate*100:.1f}%  "
              f"ESS={ess:.0f}  time={time.perf_counter()-t0:.0f}s")

        if acc_rate < min_acc:
            print("  Stopping: acceptance rate below threshold")
            break

    print(f"\nDone. Total simulations: {total_sims:,}")
    return history


def wquantile(vals, w, q):
    idx = np.argsort(vals)
    cdf = np.cumsum(w[idx]); cdf /= cdf[-1]
    return float(vals[idx[np.searchsorted(cdf, q)]])


def plot_recovery(history, beta_true, gamma_true, rho_true,
                  save_path="synthetic_truth_check.png"):
    """Plot posterior vs true value, showing coverage."""
    final = history[-1]
    fp = final["particles"]
    fw = final["weights"] / final["weights"].sum()

    params   = ["beta", "gamma", "rho"]
    labels   = ["beta (infection)", "gamma (recovery)", "rho (rewiring)"]
    truths   = [beta_true, gamma_true, rho_true]
    bounds   = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]
    colors   = ["#2196F3", "#4CAF50", "#FF5722"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Synthetic Truth Recovery: SMC-ABC Posterior vs Known Truth",
                 fontsize=12, fontweight="bold")

    results = {}
    for ax, pi, pl, truth, bd, col in zip(axes, range(3), labels, truths, bounds, colors):
        vals = fp[:, pi]
        lo5  = wquantile(vals, fw, 0.05)
        hi95 = wquantile(vals, fw, 0.95)
        med  = wquantile(vals, fw, 0.50)
        covered = lo5 <= truth <= hi95

        # Weighted histogram
        w_rep = np.clip(np.round(fw * len(fw) * 10).astype(int), 0, None)
        expanded = np.repeat(vals, w_rep)
        ax.hist(expanded, bins=25, density=True, color=col, alpha=0.6)
        ax.axvline(truth, color="black", lw=2.5, label=f"True = {truth:.3f}")
        ax.axvline(med,   color=col, lw=1.5, linestyle="--",
                   label=f"Median = {med:.3f}")
        ax.axvspan(lo5, hi95, alpha=0.15, color=col,
                   label=f"90% CI [{lo5:.3f}, {hi95:.3f}]")

        status = "COVERED" if covered else "NOT COVERED"
        ax.set_title(f"{pl}\n{status}", fontweight="bold",
                     color="green" if covered else "red", fontsize=10)
        ax.set_xlabel(pl); ax.set_ylabel("Density")
        ax.set_xlim(bd); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
        results[params[pi]] = dict(truth=truth, median=med, lo=lo5, hi=hi95,
                                   covered=covered, ci_width=hi95-lo5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # 1. Generate synthetic data from known truth
    inf_ts, rew_ts, deg_hist = generate_synthetic_data(
        BETA_TRUE, GAMMA_TRUE, RHO_TRUE, n_reps=40, seed=123)

    # 2. Compute observed summary stats from synthetic data
    s_obs_syn = compute_summary_stats(inf_ts, rew_ts, deg_hist)
    print("\nSynthetic observed summary stats computed.")

    # 3. Estimate normalisation scales
    scales = estimate_scales(s_obs_syn, n_pilot=150, n_reps=40, rng=rng)
    np.save("synthetic_scales.npy", scales)

    # 4. Run SMC-ABC on synthetic data
    print(f"\nRunning SMC-ABC to recover truth: beta={BETA_TRUE}, gamma={GAMMA_TRUE}, rho={RHO_TRUE}")
    history = smc_abc_recovery(s_obs_syn, scales, N=300, alpha=0.5,
                               min_acc=0.015, T_max=12, n_reps=40, seed=99)

    # 5. Save and report
    final = history[-1]
    fp = final["particles"]
    fw = final["weights"] / final["weights"].sum()
    np.savez("synthetic_truth_results.npz",
             particles=fp, weights=fw,
             beta=fp[:,0], gamma=fp[:,1], rho=fp[:,2])

    print("\n=== SYNTHETIC TRUTH RECOVERY RESULTS ===")
    print(f"{'Param':<8} {'Truth':>8} {'Median':>8} {'5th':>8} {'95th':>8} {'Covered':>10}")
    print("-"*55)
    for i, (p, t) in enumerate(zip(["beta","gamma","rho"],
                                    [BETA_TRUE, GAMMA_TRUE, RHO_TRUE])):
        lo  = wquantile(fp[:,i], fw, 0.05)
        med = wquantile(fp[:,i], fw, 0.50)
        hi  = wquantile(fp[:,i], fw, 0.95)
        cov = lo <= t <= hi
        print(f"{p:<8} {t:>8.3f} {med:>8.3f} {lo:>8.3f} {hi:>8.3f} {'YES' if cov else 'NO':>10}")

    results = plot_recovery(history, BETA_TRUE, GAMMA_TRUE, RHO_TRUE)
    print("\nAll done.")
