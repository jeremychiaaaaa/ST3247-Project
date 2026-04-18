"""
summary_stats.py
----------------
Utilities for loading observed data and computing summary statistics
used throughout the ABC pipeline.

Summary statistics are designed to be:
  - Informative: retain signal about beta, gamma, rho
  - Low-dimensional: keep the ABC distance tractable
  - Complementary: no single time-series alone can separate all parameters

Three data sources are used:
  1. infected_timeseries  -> epidemic size/speed -> mainly beta, gamma
  2. rewiring_timeseries  -> avoidance behaviour -> mainly rho (and beta)
  3. final_degree_histograms -> network structure at end -> mainly rho
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_observed_data(
    infected_path="infected_timeseries.csv",
    rewiring_path="rewiring_timeseries.csv",
    degree_path="final_degree_histograms.csv",
):
    """Load the three observed CSV files and return structured arrays.

    Returns
    -------
    inf_ts : np.ndarray, shape (n_reps, T+1)
        Infected fraction over time for each replicate.
    rew_ts : np.ndarray, shape (n_reps, T+1)
        Rewire count over time for each replicate.
    deg_hist : np.ndarray, shape (n_reps, 31)
        Degree histogram (bins 0-30) at t=T for each replicate.
    """
    inf_df = pd.read_csv(infected_path)
    rew_df = pd.read_csv(rewiring_path)
    deg_df = pd.read_csv(degree_path)

    rep_ids = sorted(inf_df["replicate_id"].unique())
    n_reps = len(rep_ids)
    T_plus1 = inf_df["time"].nunique()  # 201

    inf_ts  = np.zeros((n_reps, T_plus1))
    rew_ts  = np.zeros((n_reps, T_plus1))
    deg_hist = np.zeros((n_reps, 31))

    for idx, rid in enumerate(rep_ids):
        sub_i = inf_df[inf_df["replicate_id"] == rid].sort_values("time")
        sub_r = rew_df[rew_df["replicate_id"] == rid].sort_values("time")
        sub_d = deg_df[deg_df["replicate_id"] == rid].sort_values("degree")

        inf_ts[idx]  = sub_i["infected_fraction"].values
        rew_ts[idx]  = sub_r["rewire_count"].values
        deg_hist[idx] = sub_d["count"].values  # 31 bins

    return inf_ts, rew_ts, deg_hist


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_summary_stats(inf_ts, rew_ts, deg_hist):
    """Compute a vector of summary statistics from one set of replicate data.

    All three data sources are combined into a single fixed-length vector
    that is used as the ABC distance target.

    Parameters
    ----------
    inf_ts   : np.ndarray, shape (n_reps, T+1)
    rew_ts   : np.ndarray, shape (n_reps, T+1)
    deg_hist : np.ndarray, shape (n_reps, 31)

    Returns
    -------
    stats : np.ndarray, shape (n_stats,)
        Named summary statistics (see STAT_NAMES for labels).
    """
    stats = []

    # ── A. From infected time-series ──────────────────────────────────────
    # Average across replicates first, then extract features
    mean_inf = inf_ts.mean(axis=0)          # (T+1,)

    peak_inf        = mean_inf.max()                          # A1: epidemic peak size
    t_peak          = mean_inf.argmax() / mean_inf.size       # A2: timing of peak (normalised)
    final_inf       = mean_inf[-1]                            # A3: fraction infected at t=T
    epidemic_size   = mean_inf.mean()                         # A4: area under curve (mean)
    # Time above 5% infected (proxy for epidemic duration)
    above_thresh    = np.mean(mean_inf > 0.05)               # A5: fraction of steps >5%

    # Growth rate: slope of log-infected in first 20 steps (early spread ~ beta)
    early = mean_inf[1:21]
    early = np.where(early > 0, early, 1e-6)
    log_growth      = np.polyfit(np.arange(20), np.log(early), 1)[0]  # A6

    # Replicate-level variability (higher rho -> more variable outcomes)
    peak_std        = inf_ts.max(axis=1).std()               # A7

    stats += [peak_inf, t_peak, final_inf, epidemic_size,
              above_thresh, log_growth, peak_std]

    # ── B. From rewiring time-series ──────────────────────────────────────
    mean_rew = rew_ts.mean(axis=0)          # (T+1,)

    total_rewires   = mean_rew.sum()                          # B1: total rewiring events
    peak_rewires    = mean_rew.max()                          # B2: peak rewiring per step
    t_peak_rew      = mean_rew.argmax() / mean_rew.size       # B3: timing of peak rewiring
    # Fraction of all rewiring that occurs in the first 30 steps
    total_rew = mean_rew[1:].sum() + 1e-6
    early_rew = mean_rew[1:31].sum()
    rew_ratio = early_rew / total_rew                        # B4: fraction of rewiring in first 30 steps

    stats += [total_rewires, peak_rewires, t_peak_rew, rew_ratio]

    # ── C. From degree histograms ─────────────────────────────────────────
    # Normalize to get a probability distribution over degrees
    mean_deg_hist = deg_hist.mean(axis=0)   # (31,)
    total         = mean_deg_hist.sum()
    deg_prob      = mean_deg_hist / total

    degrees       = np.arange(31)
    mean_degree   = (deg_prob * degrees).sum()               # C1: mean final degree
    # Second moment -> variance
    second_moment = (deg_prob * degrees**2).sum()
    std_degree    = np.sqrt(second_moment - mean_degree**2)  # C2: std of final degrees
    frac_zero_deg = deg_prob[0]                              # C3: fraction of isolated nodes

    stats += [mean_degree, std_degree, frac_zero_deg]

    return np.array(stats)


# Labels for the summary statistics (for diagnostics)
STAT_NAMES = [
    "A1: peak_infected",
    "A2: t_peak_infected (norm)",
    "A3: final_infected",
    "A4: mean_infected (AUC)",
    "A5: frac_steps_above_5pct",
    "A6: log_growth_rate",
    "A7: peak_infected_std",
    "B1: total_rewires",
    "B2: peak_rewires",
    "B3: t_peak_rewires (norm)",
    "B4: rewire_ratio (early/late)",
    "C1: mean_final_degree",
    "C2: std_final_degree",
    "C3: frac_isolated_nodes",
]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SIMULATOR WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def run_replicates(beta, gamma, rho, n_reps=40, rng=None):
    """Run n_reps independent simulations and return structured arrays.

    Returns the same format as load_observed_data so the same
    compute_summary_stats function works on both observed and simulated data.
    """
    from simulator_fast import simulate

    if rng is None:
        rng = np.random.default_rng()

    T = 200
    inf_ts   = np.zeros((n_reps, T + 1))
    rew_ts   = np.zeros((n_reps, T + 1))
    deg_hist = np.zeros((n_reps, 31))

    for r in range(n_reps):
        i_frac, r_count, d_hist = simulate(beta, gamma, rho, rng=rng)
        inf_ts[r]   = i_frac
        rew_ts[r]   = r_count
        deg_hist[r] = d_hist

    return inf_ts, rew_ts, deg_hist
