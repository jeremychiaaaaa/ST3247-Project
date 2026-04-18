"""
part4_comparison.py
-------------------
Part 4: Generate the final comparison figures and tables
across all three methods:
  1. Rejection ABC (Part 2 baseline)
  2. Regression-adjusted ABC (Beaumont et al. 2002)
  3. SMC-ABC (Beaumont et al. 2009 / Toni et al. 2009)

Run AFTER:
  python abc_rejection.py        -> abc_accepted.npz
  python regression_adjustment.py -> regression_adjusted.npz
  python smc_abc.py              -> smc_accepted.npz
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── Load all results ──────────────────────────────────────────────────────────

def load_results():
    rej   = np.load("abc_accepted.npz")
    adj   = np.load("regression_adjusted.npz")
    smc   = np.load("smc_accepted.npz")

    rej_theta = np.column_stack([rej["beta"], rej["gamma"], rej["rho"]])
    rej_w     = np.ones(len(rej_theta)) / len(rej_theta)

    adj_theta = adj["theta"]
    adj_w     = adj["weights"] / adj["weights"].sum()

    smc_theta = smc["particles"]
    smc_w     = smc["weights"] / smc["weights"].sum()

    return rej_theta, rej_w, adj_theta, adj_w, smc_theta, smc_w


# ── Weighted quantile ─────────────────────────────────────────────────────────

def wquantile(vals, weights, q):
    idx = np.argsort(vals)
    cdf = np.cumsum(weights[idx]); cdf /= cdf[-1]
    return float(vals[idx[np.searchsorted(cdf, q)]])


# ── Figure 1: marginal posterior overlays ─────────────────────────────────────

def plot_marginal_comparison(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w,
                             save_path="comparison_marginals.png"):
    params = ["beta", "gamma", "rho"]
    labels = [r"$\beta$ (infection)", r"$\gamma$ (recovery)", r"$\rho$ (rewiring)"]
    bounds = [(0.05, 0.50), (0.02, 0.20), (0.00, 0.80)]
    colors = {"Rejection ABC":    "#AAAAAA",
              "Regression adj.":  "#2196F3",
              "SMC-ABC":          "#E53935"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Posterior Marginals: All Methods Compared",
                 fontsize=13, fontweight="bold")

    for ax, pi, pl, bd in zip(axes, range(3), labels, bounds):
        ax.hist(rej_t[:, pi], bins=25, density=True,
                color="lightgrey", alpha=0.8, label="Rejection ABC")

        for theta, w, col, lbl in [
            (adj_t, adj_w, "#2196F3", "Regression adj."),
            (smc_t, smc_w, "#E53935", "SMC-ABC"),
        ]:
            w_rep = np.clip(np.round(w * len(w) * 10).astype(int), 0, None)
            expanded = np.repeat(theta[:, pi], w_rep)
            ax.hist(expanded, bins=25, density=True, histtype="step",
                    color=col, lw=2.5, label=lbl)

        # Medians
        med_rej = np.median(rej_t[:, pi])
        med_smc = wquantile(smc_t[:, pi], smc_w, 0.5)
        ax.axvline(med_rej, color="grey",    lw=1.5, linestyle="--")
        ax.axvline(med_smc, color="#E53935", lw=1.5, linestyle="--")

        ax.set_xlabel(pl, fontsize=11); ax.set_ylabel("Density", fontsize=9)
        ax.set_xlim(bd); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Figure 2: β–ρ joint posteriors ────────────────────────────────────────────

def plot_joint_comparison(rej_t, adj_t, adj_w, smc_t, smc_w,
                          save_path="comparison_joint_beta_rho.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(r"$\beta$–$\rho$ Joint Posterior Across Methods",
                 fontsize=12, fontweight="bold")
    titles = ["Rejection ABC", "Regression-Adjusted", "SMC-ABC"]
    colors = ["#AAAAAA", "#2196F3", "#E53935"]
    thetas = [rej_t, adj_t, smc_t]
    wghts  = [None, adj_w, smc_w]

    for ax, theta, w, col, title in zip(axes, thetas, wghts, colors, titles):
        if w is not None:
            sizes = np.clip(w / w.max() * 40, 2, 40)
        else:
            sizes = 8
        ax.scatter(theta[:, 0], theta[:, 2],
                   s=sizes, alpha=0.5, color=col)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_xlabel(r"$\beta$", fontsize=11)
        ax.set_ylabel(r"$\rho$", fontsize=11)
        ax.set_xlim(0.05, 0.50); ax.set_ylim(0.00, 0.80)
        ax.grid(alpha=0.3)

        # Annotate CI widths
        if w is not None:
            w_n = w / w.sum()
            bw = wquantile(theta[:, 0], w_n, 0.95) - wquantile(theta[:, 0], w_n, 0.05)
            rw = wquantile(theta[:, 2], w_n, 0.95) - wquantile(theta[:, 2], w_n, 0.05)
        else:
            bw = np.percentile(theta[:, 0], 95) - np.percentile(theta[:, 0], 5)
            rw = np.percentile(theta[:, 2], 95) - np.percentile(theta[:, 2], 5)
        ax.text(0.05, 0.97, f"β CI: {bw:.3f}\nρ CI: {rw:.3f}",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec=col, lw=1.2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Figure 3: CI width comparison (forest plot style) ─────────────────────────

def plot_ci_comparison(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w,
                       save_path="comparison_ci_widths.png"):
    params   = ["beta", "gamma", "rho"]
    labels   = [r"$\beta$", r"$\gamma$", r"$\rho$"]
    methods  = [("Rejection ABC",   rej_t, rej_w, "#AAAAAA"),
                ("Regression adj.", adj_t, adj_w, "#2196F3"),
                ("SMC-ABC",         smc_t, smc_w, "#E53935")]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("90% Credible Interval Comparison Across Methods",
                 fontsize=12, fontweight="bold")

    for ax, pi, pl in zip(axes, range(3), labels):
        ys, lo_vals, hi_vals, cols = [], [], [], []
        for yi, (name, theta, w, col) in enumerate(methods):
            wn = w / w.sum()
            lo = wquantile(theta[:, pi], wn, 0.05)
            hi = wquantile(theta[:, pi], wn, 0.95)
            me = wquantile(theta[:, pi], wn, 0.50)
            ax.plot([lo, hi], [yi, yi], color=col, lw=5, alpha=0.7, solid_capstyle="round")
            ax.plot(me, yi, "o", color=col, ms=9, zorder=5)
            ax.text(hi + 0.003, yi, f" {me:.3f} [{lo:.3f}, {hi:.3f}]",
                    va="center", fontsize=7.5)

        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([m[0] for m in methods], fontsize=9)
        ax.set_xlabel(pl + " value", fontsize=11)
        ax.set_title(f"Parameter {pl}", fontweight="bold")
        ax.grid(alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Print comparison table ────────────────────────────────────────────────────

def print_comparison_table(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w):
    params  = ["beta", "gamma", "rho"]
    methods = [("Rejection ABC",   rej_t, rej_w),
               ("Regression adj.", adj_t, adj_w),
               ("SMC-ABC",         smc_t, smc_w)]

    print("\n" + "="*85)
    print(f"{'Method':<22} {'Parameter':<8} {'Median':>8} {'5th%':>8} "
          f"{'95th%':>8} {'CI width':>10} {'Reduction':>10}")
    print("="*85)

    rej_widths = {}
    for name, theta, w in methods:
        wn = w / w.sum()
        for pi, param in enumerate(params):
            lo  = wquantile(theta[:, pi], wn, 0.05)
            med = wquantile(theta[:, pi], wn, 0.50)
            hi  = wquantile(theta[:, pi], wn, 0.95)
            wid = hi - lo
            if name == "Rejection ABC":
                rej_widths[param] = wid
                red_str = "—"
            else:
                red = (1 - wid / rej_widths[param]) * 100
                red_str = f"{red:.1f}%"
            print(f"{name:<22} {param:<8} {med:>8.3f} {lo:>8.3f} "
                  f"{hi:>8.3f} {wid:>10.3f} {red_str:>10}")
    print("="*85)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading results...")
    rej_t, rej_w, adj_t, adj_w, smc_t, smc_w = load_results()

    print_comparison_table(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w)

    plot_marginal_comparison(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w)
    plot_joint_comparison(rej_t, adj_t, adj_w, smc_t, smc_w)
    plot_ci_comparison(rej_t, rej_w, adj_t, adj_w, smc_t, smc_w)

    print("\nAll comparison figures saved.")
