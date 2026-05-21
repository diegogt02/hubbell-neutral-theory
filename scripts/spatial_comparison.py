"""
Spatial neutral model: sweep over dispersal probability d.

For each d value we run n_reps independent simulations and compute
alpha, beta, gamma diversity (additive Shannon partitioning).

Fixed parameters
----------------
n_patches = 10
J         = 200  individuals per patch
m         = 0.05 metacommunity immigration probability
n_species = 100
p         = 0.98
t_max     = 5 * n_patches * J  (5 turnovers across the whole landscape)
n_reps    = 5

Outputs
-------
results/spatial_diversity_patches.png  — per-patch diversity for each d
results/spatial_alpha_beta_gamma.png   — diversity partitioning vs d
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell import simulate_spatial_hubbell, compute_diversity_partitioning
from hubbell.plotting import (
    plot_spatial_diversity_across_patches,
    plot_alpha_beta_gamma,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ── Parameters ────────────────────────────────────────────────────────────────
D_VALS    = [0.0, 0.05, 0.1, 0.2, 0.4]
N_PATCHES = 10
J         = 200
M         = 0.05
N_SPECIES = 100
P         = 0.98
N_REPS    = 5
T_MAX     = 5 * N_PATCHES * int(J / M)  # ~5×J/m per patch × n_patches (120 000)

alpha_all = np.zeros((len(D_VALS), N_REPS))
beta_all  = np.zeros((len(D_VALS), N_REPS))
gamma_all = np.zeros((len(D_VALS), N_REPS))

# Store one final counts array per d (last rep) for the patch-diversity figure
final_by_d = {}

print(f"Running {len(D_VALS) * N_REPS} simulations  "
      f"(n_patches={N_PATCHES}, J={J}, m={M}, t_max={T_MAX:,})\n")

for i, d in enumerate(D_VALS):
    for rep in range(N_REPS):
        seed = i * 100 + rep
        _, _, _, final = simulate_spatial_hubbell(
            n_patches=N_PATCHES, J=J, m=M, d=d,
            t_max=T_MAX, n_species=N_SPECIES, p=P,
            save_steps=T_MAX,
            random_seed=seed,
        )
        div = compute_diversity_partitioning(final)
        alpha_all[i, rep] = div["alpha"]
        beta_all[i, rep]  = div["beta"]
        gamma_all[i, rep] = div["gamma"]

    final_by_d[d] = final  # keep last rep for spatial figure

    print(f"  d={d:.2f}  ᾱ={alpha_all[i].mean():.3f}  "
          f"β̄={beta_all[i].mean():.3f}  γ̄={gamma_all[i].mean():.3f}")

# ── Figure 1: per-patch diversity ─────────────────────────────────────────────
out1 = os.path.join(RESULTS_DIR, "spatial_diversity_patches.png")
plot_spatial_diversity_across_patches(final_by_d, J=J, save_path=out1)
print(f"\nFigure saved to: {out1}")

# ── Figure 2: alpha-beta-gamma vs d ──────────────────────────────────────────
out2 = os.path.join(RESULTS_DIR, "spatial_alpha_beta_gamma.png")
plot_alpha_beta_gamma(
    D_VALS,
    alpha_vals=alpha_all.mean(axis=1),
    beta_vals=beta_all.mean(axis=1),
    gamma_vals=gamma_all.mean(axis=1),
    save_path=out2,
)
print(f"Figure saved to: {out2}")
