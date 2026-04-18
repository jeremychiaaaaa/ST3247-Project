"""
smc_abc.py
----------
Part 4 (Method 1): SMC-ABC — Sequential Monte Carlo ABC.

Algorithm: Beaumont et al. (2009) / Toni et al. (2009)
  - Propagates N particles through a sequence of decreasing tolerances
    eps_1 > eps_2 > ... > eps_T
  - Each generation perturbs particles using a multivariate Gaussian
    kernel with covariance = 2 * weighted empirical covariance of the
    previous population (optimal bandwidth from Beaumont et al. 2009)
  - Importance weights correct for the change of proposal
  - Resample when ESS < N/2

Why better than rejection ABC:
  - Rejection ABC draws blindly from the prior (6% acceptance = 94% waste)
  - SMC-ABC maintains 10-50% acceptance per generation via focused proposals
  - Multivariate kernel adapts to the beta-rho correlation ridge,
    proposing along it rather than perpendicular to it
"""

import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal as mvn

from summary_stats import (
    load_observed_data,
    compute_summary_stats,
    run_replicates,
    STAT_NAMES,
)

# ── Prior bounds ──────────────────────────────────────────────────────────────
LO  = np.array([0.05, 0.02, 0.00])   # beta, gamma, rho
HI  = np.array([0.50, 0.20, 0.80])
PRIOR_VOL = np.prod(HI - LO)          # uniform density = 1/PRIOR_VOL


def sample_prior(rng):
    return rng.uniform(LO, HI)


def in_prior(theta):
    return np.all(theta >= LO) and np.all(theta <= HI)


# ── Simulation wrapper ────────────────────────────────────────────────────────

def simulate_distance(theta, s_obs, scales, n_reps=40, rng=None):
    """Run n_reps simulations, compute normalised distance to s_obs."""
    if rng is None:
        rng = np.random.default_rng()
    inf_ts, rew_ts, deg_hist = run_replicates(
        theta[0], theta[1], theta[2], n_reps=n_reps, rng=rng
    )
    s_sim = compute_summary_stats(inf_ts, rew_ts, deg_hist)
    diff  = (s_obs - s_sim) / scales
    return float(np.sqrt(np.mean(diff**2)))


# ── Weighted quantile helper ──────────────────────────────────────────────────

def weighted_quantile(values, weights, q):
    """Compute weighted q-quantile."""
    idx    = np.argsort(values)
    cdf    = np.cumsum(weights[idx])
    cdf   /= cdf[-1]
    return float(values[idx[np.searchsorted(cdf, q)]])


# ── SMC-ABC ───────────────────────────────────────────────────────────────────

def smc_abc(
    s_obs,
    scales,
    N          = 500,
    alpha      = 0.5,       # quantile for adaptive epsilon
    min_acc    = 0.015,     # stop when acceptance < 1.5%
    T_max      = 12,
    n_reps     = 40,
    seed       = 42,
):
    """
    Run SMC-ABC.

    Parameters
    ----------
    s_obs   : observed summary stats vector
    scales  : normalisation scales (from pilot)
    N       : number of particles
    alpha   : quantile for adaptive epsilon schedule (0.5 = median)
    min_acc : stop if per-generation acceptance rate drops below this
    T_max   : maximum number of generations
    n_reps  : simulations per parameter draw (match observed data)
    seed    : random seed

    Returns
    -------
    history : list of dicts, one per generation, each containing:
              particles (N,3), weights (N,), epsilon, acceptance_rate,
              n_simulations, ess
    """
    rng = np.random.default_rng(seed)
    history = []
    total_sims = 0
    t0_total   = time.perf_counter()

    # ── Generation 0: sample from prior ──────────────────────────────────────
    print("Generation 0: sampling from prior...")
    particles = np.zeros((N, 3))
    distances = np.zeros(N)

    for i in range(N):
        while True:
            theta = sample_prior(rng)
            d     = simulate_distance(theta, s_obs, scales, n_reps, rng)
            total_sims += 1
            particles[i] = theta
            distances[i] = d
            break   # accept all at generation 0

    weights = np.ones(N) / N
    eps     = np.quantile(distances, alpha)
    ess     = N  # uniform weights

    history.append(dict(
        generation     = 0,
        particles      = particles.copy(),
        weights        = weights.copy(),
        distances      = distances.copy(),
        epsilon        = eps,
        acceptance_rate= 1.0,
        n_simulations  = N,
        ess            = ess,
    ))
    print(f"  Gen 0: eps={eps:.4f}, ESS={ess:.0f}")

    # ── Generations 1+ ───────────────────────────────────────────────────────
    for t in range(1, T_max + 1):
        prev_p = history[-1]["particles"]
        prev_w = history[-1]["weights"]
        eps_t  = history[-1]["epsilon"]      # target for this generation

        # Perturbation kernel: MVN with cov = 2 * weighted empirical cov
        mu   = np.average(prev_p, weights=prev_w, axis=0)
        diff = prev_p - mu
        cov  = sum(prev_w[i] * np.outer(diff[i], diff[i]) for i in range(N))
        cov  = 2.0 * cov + 1e-12 * np.eye(3)   # factor 2 + regularise

        new_particles = np.zeros((N, 3))
        new_distances = np.zeros(N)
        new_weights   = np.zeros(N)
        n_proposed    = 0
        n_accepted    = 0
        t0_gen        = time.perf_counter()

        while n_accepted < N:
            # Resample ancestor
            j     = rng.choice(N, p=prev_w)
            theta = rng.multivariate_normal(prev_p[j], cov)

            n_proposed += 1
            if not in_prior(theta):
                continue

            d = simulate_distance(theta, s_obs, scales, n_reps, rng)
            total_sims += 1

            if not np.isfinite(d) or d >= eps_t:
                continue

            # Importance weight
            kernel_density = sum(
                prev_w[k] * mvn.pdf(theta, mean=prev_p[k], cov=cov)
                for k in range(N)
            )
            new_particles[n_accepted] = theta
            new_distances[n_accepted] = d
            new_weights[n_accepted]   = (1.0 / PRIOR_VOL) / (kernel_density + 1e-300)
            n_accepted += 1

        # Normalise weights
        new_weights /= new_weights.sum()

        # ESS and resampling
        ess = 1.0 / np.sum(new_weights**2)
        if ess < N / 2:
            idx          = rng.choice(N, size=N, replace=True, p=new_weights)
            new_particles = new_particles[idx]
            new_distances = new_distances[idx]
            new_weights   = np.ones(N) / N
            ess           = float(N)

        acc_rate = n_accepted / n_proposed
        eps_next = np.quantile(new_distances, alpha)
        gen_time = time.perf_counter() - t0_gen

        history.append(dict(
            generation      = t,
            particles       = new_particles.copy(),
            weights         = new_weights.copy(),
            distances       = new_distances.copy(),
            epsilon         = eps_next,
            acceptance_rate = acc_rate,
            n_simulations   = n_proposed,
            ess             = ess,
        ))

        print(
            f"  Gen {t}: eps={eps_next:.4f}  acc={acc_rate*100:.1f}%  "
            f"ESS={ess:.0f}  sims={n_proposed}  ({gen_time:.0f}s)"
        )

        if acc_rate < min_acc:
            print(f"  Stopping: acceptance rate {acc_rate*100:.1f}% < {min_acc*100:.1f}%")
            break

    total_time = time.perf_counter() - t0_total
    print(f"\nSMC-ABC done. Total sims: {total_sims:,}  Time: {total_time/60:.1f} min")
    return history


# ── Posterior summaries ───────────────────────────────────────────────────────

def posterior_summaries(particles, weights, label="SMC-ABC"):
    """Print and return posterior median and 90% CI for each parameter."""
    names  = ["beta", "gamma", "rho"]
    result = {}
    print(f"\nPosterior summaries — {label} (median [5th, 95th percentile]):")
    for i, name in enumerate(names):
        vals = particles[:, i]
        w    = weights / weights.sum()
        # Weighted quantiles
        idx  = np.argsort(vals)
        cdf  = np.cumsum(w[idx])
        lo5  = float(vals[idx[np.searchsorted(cdf, 0.05)]])
        med  = float(vals[idx[np.searchsorted(cdf, 0.50)]])
        hi95 = float(vals[idx[np.searchsorted(cdf, 0.95)]])
        print(f"  {name}: {med:.3f}  [{lo5:.3f}, {hi95:.3f}]")
        result[name] = dict(median=med, lo=lo5, hi=hi95, ci_width=hi95-lo5)
    return result


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_tolerance_schedule(history, save_path="smc_tolerance_schedule.png"):
    """Plot epsilon and acceptance rate vs generation."""
    gens     = [h["generation"] for h in history]
    epsilons = [h["epsilon"]    for h in history]
    acc_rates= [h["acceptance_rate"]*100 for h in history]
    ess_vals = [h["ess"]        for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("SMC-ABC Convergence", fontsize=13, fontweight="bold")

    axes[0].plot(gens, epsilons, "o-", color="#1565C0", lw=2, ms=6)
    axes[0].set_xlabel("Generation"); axes[0].set_ylabel("Tolerance ε")
    axes[0].set_title("Tolerance Schedule")
    axes[0].grid(alpha=0.3)

    ax2 = axes[0].twinx()
    ax2.plot(gens[1:], acc_rates[1:], "s--", color="#E53935", lw=1.5, ms=5, alpha=0.7)
    ax2.set_ylabel("Acceptance rate (%)", color="#E53935")
    ax2.tick_params(axis="y", labelcolor="#E53935")

    axes[1].plot(gens, ess_vals, "D-", color="#2E7D32", lw=2, ms=6)
    axes[1].axhline(len(history[0]["weights"]) / 2, color="grey",
                    lw=1.5, linestyle="--", label="N/2 (resampling threshold)")
    axes[1].set_xlabel("Generation"); axes[1].set_ylabel("ESS")
    axes[1].set_title("Effective Sample Size")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def plot_smc_posteriors(history, rej_samples=None, save_path="smc_posteriors.png"):
    """Marginal posterior histograms across SMC generations + final vs rejection."""
    params = ["beta", "gamma", "rho"]
    labels = [r"$\beta$ (infection)", r"$\gamma$ (recovery)", r"$\rho$ (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]
    colors = ["#2196F3", "#4CAF50", "#FF5722"]

    final  = history[-1]
    fp     = final["particles"]
    fw     = final["weights"] / final["weights"].sum()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("SMC-ABC Final Posterior vs Rejection ABC", fontsize=13, fontweight="bold")

    for ax, pi, pl, bd, col in zip(axes, range(3), labels, bounds, colors):
        # Rejection ABC baseline
        if rej_samples is not None:
            ax.hist(rej_samples[:, pi], bins=25, density=True,
                    color="lightgrey", alpha=0.7, label="Rejection ABC")

        # SMC-ABC final: weighted histogram
        w_rep = np.clip(np.round(fw * len(fp) * 10).astype(int), 0, None)
        smc_expanded = np.repeat(fp[:, pi], w_rep)
        ax.hist(smc_expanded, bins=25, density=True, histtype="step",
                color=col, lw=2.5, label="SMC-ABC (final)")

        med = np.average(fp[:, pi], weights=fw)
        ax.axvline(med, color=col, lw=1.5, linestyle="--",
                   label=f"median={med:.3f}")
        ax.set_xlabel(pl); ax.set_ylabel("Density")
        ax.set_xlim(bd); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def plot_joint_beta_rho(rej_samples, smc_particles, smc_weights,
                        save_path="smc_joint_beta_rho.png"):
    """β–ρ joint posterior: rejection ABC vs SMC-ABC side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(r"$\beta$–$\rho$ Joint Posterior: Rejection ABC vs SMC-ABC",
                 fontsize=12, fontweight="bold")

    axes[0].scatter(rej_samples[:, 0], rej_samples[:, 2],
                    alpha=0.3, s=10, color="#E53935")
    axes[0].set_title("Rejection ABC"); axes[0].set_xlabel(r"$\beta$")
    axes[0].set_ylabel(r"$\rho$"); axes[0].set_xlim(0.05, 0.50)
    axes[0].set_ylim(0.00, 0.80); axes[0].grid(alpha=0.3)

    w = smc_weights / smc_weights.sum()
    sizes = np.clip(w * len(w) * 20, 2, 80)
    axes[1].scatter(smc_particles[:, 0], smc_particles[:, 2],
                    s=sizes, alpha=0.5, color="#1565C0")
    axes[1].set_title("SMC-ABC (point size ∝ weight)")
    axes[1].set_xlabel(r"$\beta$"); axes[1].set_ylabel(r"$\rho$")
    axes[1].set_xlim(0.05, 0.50); axes[1].set_ylim(0.00, 0.80)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load observed data and scales
    print("Loading observed data...")
    inf_obs, rew_obs, deg_obs = load_observed_data()
    s_obs   = compute_summary_stats(inf_obs, rew_obs, deg_obs)
    scales  = np.load("abc_scales.npy")

    # 2. Load rejection ABC results for comparison
    rej_data    = np.load("abc_accepted.npz")
    rej_samples = np.column_stack([rej_data["beta"], rej_data["gamma"], rej_data["rho"]])

    # 3. Run SMC-ABC
    print("\nRunning SMC-ABC (N=500, adaptive epsilon)...")
    history = smc_abc(s_obs, scales, N=500, alpha=0.5, min_acc=0.015,
                      T_max=12, n_reps=40, seed=42)

    # 4. Save results
    final_particles = history[-1]["particles"]
    final_weights   = history[-1]["weights"]
    np.savez("smc_accepted.npz",
             particles=final_particles,
             weights=final_weights,
             beta=final_particles[:, 0],
             gamma=final_particles[:, 1],
             rho=final_particles[:, 2])
    print("Saved smc_accepted.npz")

    # 5. Print summaries
    rej_summary = posterior_summaries(rej_samples,
                                      np.ones(len(rej_samples)) / len(rej_samples),
                                      "Rejection ABC")
    smc_summary = posterior_summaries(final_particles, final_weights, "SMC-ABC")

    print("\nCI width reduction (rejection → SMC-ABC):")
    for name in ["beta", "gamma", "rho"]:
        r = rej_summary[name]["ci_width"]
        s = smc_summary[name]["ci_width"]
        print(f"  {name}: {r:.3f} → {s:.3f}  ({(1-s/r)*100:.1f}% narrower)")

    # 6. Plots
    plot_tolerance_schedule(history, "smc_tolerance_schedule.png")
    plot_smc_posteriors(history, rej_samples, "smc_posteriors.png")
    plot_joint_beta_rho(rej_samples, final_particles, final_weights,
                        "smc_joint_beta_rho.png")
    print("\nAll done.")
