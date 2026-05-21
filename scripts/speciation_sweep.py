"""
Parameter sweep over speciation rate nu.

For each nu value we run n_reps independent simulations at steady state
and record species richness and Shannon diversity.

Fixed parameters
----------------
J        = 500   (community size)
m        = 0.05  (immigration probability)
n_species = 100  (metacommunity richness)
p        = 0.98  (log-series shape)
t_max    = 5 * J (5 turnovers to approximate steady state)
n_reps   = 5

Outputs
-------
results/speciation_sweep.png  — richness and diversity vs nu
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell import simulate_hubbell, compute_observables
from hubbell.plotting import plot_speciation_sweep

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ── Sweep grid ────────────────────────────────────────────────────────────────
NU_VALS   = [0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2]
J         = 500
M         = 0.05
N_SPECIES = 100
P         = 0.98
N_REPS    = 5
T_MAX     = 5 * int(J / M)  # ~5×J/m steps; solidly at equilibrium (30 000)

richness_all = np.zeros((len(NU_VALS), N_REPS))
shannon_all  = np.zeros((len(NU_VALS), N_REPS))

print(f"Running {len(NU_VALS) * N_REPS} simulations  (J={J}, m={M}, t_max={T_MAX})\n")

for i, nu in enumerate(NU_VALS):
    for rep in range(N_REPS):
        seed = i * 100 + rep
        _, _, _, _, final = simulate_hubbell(
            J=J, m=M, t_max=T_MAX,
            n_species=N_SPECIES, p=P,
            save_steps=T_MAX,
            nu=nu,
            random_seed=seed,
        )
        obs = compute_observables(final)
        richness_all[i, rep] = obs["richness"]
        shannon_all[i, rep]  = obs["shannon"]

    print(f"  nu={nu:.4f}  S̄={richness_all[i].mean():.1f}  H̄={shannon_all[i].mean():.3f}")

richness_mean = richness_all.mean(axis=1)
richness_std  = richness_all.std(axis=1)
shannon_mean  = shannon_all.mean(axis=1)
shannon_std   = shannon_all.std(axis=1)

out = os.path.join(RESULTS_DIR, "speciation_sweep.png")
plot_speciation_sweep(
    NU_VALS,
    richness_mean, richness_std,
    shannon_mean,  shannon_std,
    save_path=out,
)
print(f"\nFigure saved to: {out}")
