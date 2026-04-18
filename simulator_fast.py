"""
simulator_fast.py
-----------------
Numba-JIT-compiled drop-in replacement for simulator.py.

All inner loops are compiled to native machine code by Numba's
@njit decorator (No Python mode, nopython=True).  The adjacency
list is represented as a CSR-like pair of flat arrays:

    adj_indices : int32 array of concatenated neighbour lists
    adj_ptr     : int32 array of length N+1 where
                  adj_indices[adj_ptr[i]:adj_ptr[i+1]] gives the
                  neighbours of node i

This avoids Python objects entirely inside the JIT region.

Because the graph is mutated (rewiring), we use a fixed-size
padded adjacency array:
    adj  : int32 array (N, max_degree), -1 = empty slot
    deg  : int32 array (N,),            number of valid neighbours

Speedup vs original Python:  typically 20-50x.

First call is slow (JIT compile ~3s). All subsequent calls are fast.
"""

import numpy as np
from numba import njit


# ─── JIT-compiled core ────────────────────────────────────────────────────────

@njit(cache=True)
def _simulate_core(adj, deg, state, beta, gamma, rho, T, N, rng_state):
    """Inner simulation loop compiled to native code.

    Parameters
    ----------
    adj       : int32 (N, max_deg) — adjacency matrix, -1 = empty slot
    deg       : int32 (N,)         — current degree of each node
    state     : int8  (N,)         — 0=S, 1=I, 2=R
    beta, gamma, rho : float
    T         : int
    N         : int
    rng_state : uint64 (2,)        — xorshift128+ state (in-place)

    Returns
    -------
    infected_fraction : float64 (T+1,)
    rewire_counts     : int64   (T+1,)
    """
    infected_fraction = np.zeros(T + 1)
    rewire_counts     = np.zeros(T + 1, dtype=np.int64)
    infected_fraction[0] = np.sum(state == 1) / N

    max_deg = adj.shape[1]

    for t in range(1, T + 1):

        # ── PHASE 1: INFECTION ────────────────────────────────────────────
        # Temporary flag array: will_infect[j] = True if j becomes infected
        will_infect = np.zeros(N, dtype=np.bool_)

        for i in range(N):
            if state[i] != 1:
                continue
            for k in range(deg[i]):
                j = adj[i, k]
                if state[j] == 0:           # j is susceptible
                    if _rand(rng_state) < beta:
                        will_infect[j] = True

        for j in range(N):
            if will_infect[j]:
                state[j] = 1

        # ── PHASE 2: RECOVERY ─────────────────────────────────────────────
        for i in range(N):
            if state[i] == 1:
                if _rand(rng_state) < gamma:
                    state[i] = 2

        # ── PHASE 3: REWIRING ─────────────────────────────────────────────
        rewire_count = 0
        if rho > 0.0:
            # Collect S-I edges into two flat arrays (pre-allocated)
            si_s = np.empty(N * max_deg, dtype=np.int32)
            si_i = np.empty(N * max_deg, dtype=np.int32)
            n_si = 0

            for s in range(N):
                if state[s] != 0:
                    continue
                for k in range(deg[s]):
                    j = adj[s, k]
                    if state[j] == 1:
                        si_s[n_si] = s
                        si_i[n_si] = j
                        n_si += 1

            for e in range(n_si):
                if _rand(rng_state) >= rho:
                    continue
                s_node = si_s[e]
                i_node = si_i[e]

                # Check edge still exists (may have been removed earlier)
                found = False
                for k in range(deg[s_node]):
                    if adj[s_node, k] == i_node:
                        found = True
                        break
                if not found:
                    continue

                # Remove S-I edge
                _remove_edge(adj, deg, s_node, i_node)

                # Pick a random non-neighbour of s_node (not self either)
                # Try rejection sampling: pick a random node, check if valid
                # Expected tries = N / (N - deg[s_node] - 1) ~ 1 for sparse graphs
                n_tries = 0
                new_partner = -1
                # Build valid candidate mask inline
                # For sparse graphs, rejection sampling is faster than building list
                while n_tries < 2 * N:
                    cand = int(_rand(rng_state) * N)
                    if cand == s_node:
                        n_tries += 1
                        continue
                    # Check not already a neighbour
                    is_nb = False
                    for k in range(deg[s_node]):
                        if adj[s_node, k] == cand:
                            is_nb = True
                            break
                    if not is_nb:
                        new_partner = cand
                        break
                    n_tries += 1

                if new_partner >= 0:
                    _add_edge(adj, deg, s_node, new_partner, max_deg)
                    rewire_count += 1

        infected_fraction[t] = np.sum(state == 1) / N
        rewire_counts[t]      = rewire_count

    return infected_fraction, rewire_counts


@njit(cache=True)
def _remove_edge(adj, deg, i, j):
    """Remove edge {i, j} from the adjacency structure (both directions)."""
    # Remove j from i's list
    for k in range(deg[i]):
        if adj[i, k] == j:
            adj[i, k] = adj[i, deg[i] - 1]  # swap with last
            adj[i, deg[i] - 1] = -1
            deg[i] -= 1
            break
    # Remove i from j's list
    for k in range(deg[j]):
        if adj[j, k] == i:
            adj[j, k] = adj[j, deg[j] - 1]
            adj[j, deg[j] - 1] = -1
            deg[j] -= 1
            break


@njit(cache=True)
def _add_edge(adj, deg, i, j, max_deg):
    """Add edge {i, j} to the adjacency structure (both directions)."""
    if deg[i] < max_deg:
        adj[i, deg[i]] = j
        deg[i] += 1
    if deg[j] < max_deg:
        adj[j, deg[j]] = i
        deg[j] += 1


@njit(cache=True)
def _rand(state):
    """xorshift128+ PRNG — returns a float in [0, 1).
    state is a uint64 array of length 2 (modified in place).
    This avoids calling Python's RNG inside the JIT region.
    """
    s1 = state[0]
    s0 = state[1]
    state[0] = s0
    s1 ^= s1 << np.uint64(23)
    state[1] = s1 ^ s0 ^ (s1 >> np.uint64(17)) ^ (s0 >> np.uint64(26))
    return float((state[1] + s0) & np.uint64(0x7FFFFFFFFFFFFFFF)) / float(np.uint64(0x7FFFFFFFFFFFFFFF))


# ─── Public interface ────────────────────────────────────────────────────────

def simulate(beta, gamma, rho, N=200, p_edge=0.05, n_infected0=5, T=200, rng=None):
    """Run one replicate of the adaptive-network SIR model (Numba-JIT).

    Parameters and return values are identical to simulator.simulate().
    First call triggers JIT compilation (~3s). All subsequent calls are fast.
    """
    if rng is None:
        rng = np.random.default_rng()

    # ── Build Erdos-Renyi graph as padded adjacency array ────────────────
    # max_deg: allow up to 4x expected degree for headroom after rewiring
    expected_deg = int((N - 1) * p_edge)
    max_deg      = max(expected_deg * 4, 30)

    adj = np.full((N, max_deg), -1, dtype=np.int32)
    deg = np.zeros(N, dtype=np.int32)

    # Draw all edges at once via upper-triangle mask
    upper_mask = np.triu(rng.random((N, N)) < p_edge, k=1)
    row_idx, col_idx = np.where(upper_mask)
    for i, j in zip(row_idx.tolist(), col_idx.tolist()):
        if deg[i] < max_deg and deg[j] < max_deg:
            adj[i, deg[i]] = j;  deg[i] += 1
            adj[j, deg[j]] = i;  deg[j] += 1

    # ── Initial states ────────────────────────────────────────────────────
    state = np.zeros(N, dtype=np.int8)
    state[rng.choice(N, size=n_infected0, replace=False)] = 1

    # ── Seed the in-JIT PRNG from numpy's RNG ────────────────────────────
    seed_vals = rng.integers(1, 2**63, size=2, dtype=np.uint64)
    rng_state = np.array([seed_vals[0], seed_vals[1]], dtype=np.uint64)

    # ── Run the JIT core ─────────────────────────────────────────────────
    infected_fraction, rewire_counts = _simulate_core(
        adj, deg, state, beta, gamma, rho, T, N, rng_state
    )

    # ── Degree histogram at t=T ───────────────────────────────────────────
    degrees          = deg.astype(np.int64)
    degrees_clipped  = np.minimum(degrees, 30)
    degree_histogram = np.bincount(degrees_clipped, minlength=31)

    return infected_fraction, rewire_counts, degree_histogram


# ─── Warm up JIT on import (optional but useful) ──────────────────────────────
def warmup():
    """Pre-compile JIT functions. Call once before running ABC."""
    print("Warming up JIT (first-time compile, ~5s)...")
    simulate(beta=0.2, gamma=0.05, rho=0.3, N=50, T=20)
    print("JIT ready.")


if __name__ == "__main__":
    warmup()
    import time
    t0 = time.perf_counter()
    for _ in range(20):
        simulate(beta=0.2, gamma=0.05, rho=0.5)
    print(f"Average: {(time.perf_counter()-t0)/20*1000:.1f}ms per run")
