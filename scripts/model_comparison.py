"""
Side-by-side comparison of three model variants at matching community size.

Variants
--------
Baseline   — original Hubbell model (immigration only, no speciation, single patch)
Speciation — baseline + point-mutation speciation (nu = 5e-3)
Spatial    — 5-patch landscape (dispersal d = 0.1, pooled community)

All variants use the same J, m, n_species, p, and are run to 5 × J steps.

Outputs
-------
results/model_comparison_sad.png        — SAD + rank-abundance, 3 variants
results/model_comparison_diversity.png  — bar chart of diversity metrics
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell import (
    simulate_hubbell,
    simulate_spatial_hubbell,
    compute_observables,
    plot_model_comparison_sad,
    plot_model_comparison_diversity,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ── Shared parameters ─────────────────────────────────────────────────────────
J         = 500
M         = 0.05
NU        = 5e-3
D         = 0.10
N_PATCHES = 5
N_SPECIES = 100
P         = 0.98
T_MAX     = 5 * int(J / M)  # ~3×J/m steps; solidly at equilibrium (30 000)
SEED      = 42

# ── Baseline ──────────────────────────────────────────────────────────────────
print("Running baseline simulation ...")
_, _, _, _, baseline_counts = simulate_hubbell(
    J=J, m=M, t_max=T_MAX, n_species=N_SPECIES, p=P,
    save_steps=T_MAX, nu=0.0, random_seed=SEED,
)

# ── Speciation ────────────────────────────────────────────────────────────────
print(f"Running speciation simulation (nu={NU}) ...")
_, _, _, _, spec_counts = simulate_hubbell(
    J=J, m=M, t_max=T_MAX, n_species=N_SPECIES, p=P,
    save_steps=T_MAX, nu=NU, random_seed=SEED,
)

# ── Spatial (pool all patches into one community) ─────────────────────────────
print(f"Running spatial simulation (n_patches={N_PATCHES}, d={D}) ...")
_, _, _, spatial_patch_counts = simulate_spatial_hubbell(
    n_patches=N_PATCHES, J=J, m=M, d=D,
    t_max=T_MAX * N_PATCHES,
    n_species=N_SPECIES, p=P,
    save_steps=T_MAX * N_PATCHES,
    random_seed=SEED,
)
spatial_counts = spatial_patch_counts.sum(axis=0)   # pooled gamma community

# ── Observables ───────────────────────────────────────────────────────────────
obs_base  = compute_observables(baseline_counts)
obs_spec  = compute_observables(spec_counts)
obs_spat  = compute_observables(spatial_counts)

print("\n── Summary ───────────────────────────────────────────────")
for name, obs in [("Baseline", obs_base), ("Speciation", obs_spec), ("Spatial", obs_spat)]:
    print(f"  {name:12s}  S={obs['richness']:3d}  H'={obs['shannon']:.3f}  "
          f"1-D={obs['simpson']:.3f}")

# ── Figure 1: SAD comparison ──────────────────────────────────────────────────
out1 = os.path.join(RESULTS_DIR, "model_comparison_sad.png")
plot_model_comparison_sad(
    {
        "Baseline (immigration only)": baseline_counts,
        f"Speciation ($\\nu={NU}$)": spec_counts,
        f"Spatial ($d={D}$, pooled)": spatial_counts,
    },
    title=f"SAD across model variants  ($J={J}$, $m={M}$)",
    save_path=out1,
)
print(f"\nFigure saved to: {out1}")

# ── Figure 2: diversity bar chart ────────────────────────────────────────────
out2 = os.path.join(RESULTS_DIR, "model_comparison_diversity.png")
plot_model_comparison_diversity(
    {
        "Baseline": {"shannon": obs_base["shannon"],
                     "simpson": obs_base["simpson"],
                     "richness": obs_base["richness"] / J},
        "Speciation": {"shannon": obs_spec["shannon"],
                       "simpson": obs_spec["simpson"],
                       "richness": obs_spec["richness"] / J},
        "Spatial": {"shannon": obs_spat["shannon"],
                    "simpson": obs_spat["simpson"],
                    "richness": obs_spat["richness"] / (J * N_PATCHES)},
    },
    save_path=out2,
)
print(f"Figure saved to: {out2}")
