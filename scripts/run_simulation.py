"""
Run of Hubbell's Neutral Theory model.

Parameters are set for equilibrium: t_max ~ J/m ensures the community
reaches its steady-state species abundance distribution.
Figures are saved to results/ rather than displayed interactively.
"""

import sys
import os

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell import simulate_hubbell, compute_observables
from hubbell import plot_richness, plot_rank_abundance, plot_rank_abundance_comparison

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# --- Parameters ---
J        = 10000      # total individuals in local community
m        = 0.1      # immigration probability
t_max    = 500000     # number of update steps (~3×J/m = 300 000; solidly at equilibrium)
n_species = 500      # species in the metacommunity
p        = 0.98     # log-series shape parameter
save_steps = 1000   # save state every N steps (100 snapshots total)
SEED     = 42

print("Running Hubbell simulation...")
print(f"  J={J}, m={m}, t_max={t_max}, n_species={n_species}, p={p}, seed={SEED}")

abundance, meta_probs, saved_times, trajectory, final_counts = simulate_hubbell(
    J=J, m=m, t_max=t_max,
    n_species=n_species, p=p,
    save_steps=save_steps,
    random_seed=SEED,
)

print(f"Simulation done. Saved {len(saved_times)} snapshots.")

# --- Observables at t=0 and t=t_max ---
obs_init  = compute_observables(trajectory[0])
obs_final = compute_observables(final_counts)

print(f"\nInitial state:  richness={obs_init['richness']}, "
      f"Shannon={obs_init['shannon']:.3f}, Simpson={obs_init['simpson']:.3f}")
print(f"Final state:    richness={obs_final['richness']}, "
      f"Shannon={obs_final['shannon']:.3f}, Simpson={obs_final['simpson']:.3f}")

# --- Figures saved to results/ ---
plot_richness(
    saved_times, trajectory,
    save_path=os.path.join(RESULTS_DIR, "richness_through_time.png"),
)

plot_rank_abundance(
    trajectory[0], label="Initial",
    save_path=os.path.join(RESULTS_DIR, "rank_abundance_initial.png"),
)

plot_rank_abundance_comparison(
    trajectory[0], final_counts,
    save_path=os.path.join(RESULTS_DIR, "rank_abundance_comparison.png"),
)

print("\nFigures saved to results/")
print("All done — no errors.")
