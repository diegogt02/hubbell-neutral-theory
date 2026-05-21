"""
Parameter sweep over community size J and immigration probability m.

For each (J, m) combination we run n_reps independent simulations to
average out stochasticity, then plot:

  A) diversity_heatmaps.png  — 3-panel heatmap (Shannon, Simpson, Richness)
  B) diversity_vs_m.png      — line plots of diversity vs m, one line per J
  C) rank_abundance_vs_m.png — Whittaker curves for all m at fixed J=1000

Fixed parameters
----------------
n_species = 100   (metacommunity richness)
p         = 0.98  (log-series shape)
t_max     = max(5*J, J/m) per combination (equilibrium-aware)
n_reps    = 5     (seeds per parameter combination)
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell import simulate_hubbell, compute_observables
from hubbell.plotting import (
    plot_diversity_heatmaps,
    plot_diversity_vs_m,
    plot_rank_abundance_vs_m,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ── Sweep grid ────────────────────────────────────────────────────────────────
J_vals = [100, 200, 500, 1000, 2000]
m_vals = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

N_SPECIES = 100
P         = 0.98
N_REPS    = 5
J_FOR_RAD = 1000   # J used for the rank-abundance comparison figure

# ── Storage ───────────────────────────────────────────────────────────────────
nJ, nm = len(J_vals), len(m_vals)
shannon_all  = np.zeros((nJ, nm, N_REPS))
simpson_all  = np.zeros((nJ, nm, N_REPS))
richness_all = np.zeros((nJ, nm, N_REPS))

# final_counts for the rank-abundance figure (averaged over reps at J_FOR_RAD)
rad_counts = {}   # {m: mean_final_counts}

total = nJ * nm * N_REPS
done  = 0

print(f"Running {total} simulations  ({nJ} J-values × {nm} m-values × {N_REPS} reps)")
print(f"Fixed: n_species={N_SPECIES}, p={P}, t_max=max(5*J, J/m) per combination\n")

for i, J in enumerate(J_vals):
    for j, m in enumerate(m_vals):
        t_max = max(5 * J, 5 * int(J / m))  # at least 5 turnovers, or 3×J/m for solid equilibrium
        rep_counts = []
        for rep in range(N_REPS):
            seed = i * 1000 + j * 100 + rep
            _, _, _, _, final = simulate_hubbell(
                J=J, m=m, t_max=t_max,
                n_species=N_SPECIES, p=P,
                save_steps=t_max,        # only need the final state
                random_seed=seed,
            )
            obs = compute_observables(final)
            shannon_all[i, j, rep]  = obs["shannon"]
            simpson_all[i, j, rep]  = obs["simpson"]
            richness_all[i, j, rep] = obs["richness"]
            rep_counts.append(final.copy())
            done += 1

        if J == J_FOR_RAD:
            # store mean abundance vector across reps for rank-abundance plot
            stacked = np.vstack(rep_counts).astype(float)
            rad_counts[m] = stacked.mean(axis=0)

        print(f"  J={J:5d}  m={m:.2f}  "
              f"S̄={richness_all[i,j].mean():.1f}  "
              f"H̄={shannon_all[i,j].mean():.3f}  "
              f"({done}/{total})")

# ── Aggregate ─────────────────────────────────────────────────────────────────
shannon_mean  = shannon_all.mean(axis=2)
shannon_std   = shannon_all.std(axis=2)
simpson_mean  = simpson_all.mean(axis=2)
simpson_std   = simpson_all.std(axis=2)
richness_mean = richness_all.mean(axis=2)

# ── Figure A: heatmaps ────────────────────────────────────────────────────────
out_a = os.path.join(RESULTS_DIR, "diversity_heatmaps.png")
plot_diversity_heatmaps(
    J_vals, m_vals,
    shannon_mean, simpson_mean, richness_mean,
    save_path=out_a,
)
print(f"\nSaved: {out_a}")

# ── Figure B: diversity vs m ──────────────────────────────────────────────────
out_b = os.path.join(RESULTS_DIR, "diversity_vs_m.png")
plot_diversity_vs_m(
    J_vals, m_vals,
    shannon_mean, simpson_mean,
    shannon_std=shannon_std,
    simpson_std=simpson_std,
    save_path=out_b,
)
print(f"Saved: {out_b}")

# ── Figure C: rank-abundance vs m ────────────────────────────────────────────
out_c = os.path.join(RESULTS_DIR, "rank_abundance_vs_m.png")
plot_rank_abundance_vs_m(
    m_vals, rad_counts, J=J_FOR_RAD,
    save_path=out_c,
)
print(f"Saved: {out_c}")

print("\nDone.")
