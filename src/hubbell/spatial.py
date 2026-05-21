"""
Multi-patch neutral dynamics with dispersal between neighboring patches.

Geometry: 1D chain with periodic boundary conditions.

At each time step one randomly chosen patch undergoes one death-birth event:
  - One individual dies proportionally to local abundance.
  - Replacement comes from:
      metacommunity      with probability m
      a random neighbor  with probability d  (uniform over left/right)
      local community    with probability 1 - m - d
"""

import numpy as np
from .metacommunity import generate_metacommunity, local_community


def simulate_spatial_hubbell(
    n_patches, J, m, d, t_max, n_species, p, save_steps, random_seed=None
):
    """
    Simulate multi-patch neutral dynamics on a 1D periodic chain.

    Parameters
    ----------
    n_patches : int
        Number of local patches.
    J : int
        Number of individuals per patch (identical for all patches).
    m : float
        Probability that a replacement comes from the metacommunity.
    d : float
        Probability that a replacement comes from a neighboring patch.
        Must satisfy m + d <= 1.
    t_max : int
        Number of update steps (each step updates one randomly chosen patch).
    n_species : int
        Number of species in the shared metacommunity.
    p : float
        Log-series shape parameter for the metacommunity (0 < p < 1).
    save_steps : int
        Interval (in steps) at which the full community state is saved.
    random_seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    meta_probs : numpy.ndarray
        Normalized metacommunity probabilities (length n_species).
    saved_times : numpy.ndarray
        Time points at which the state was saved.
    trajectory : numpy.ndarray
        Saved abundance arrays, shape (n_saved, n_patches, n_species).
    final_counts : numpy.ndarray
        Abundance array after t_max steps, shape (n_patches, n_species).

    Raises
    ------
    ValueError
        If m + d > 1.
    """
    if m + d > 1.0:
        raise ValueError(f"m + d must be <= 1, got m={m}, d={d}, sum={m+d}")

    if random_seed is not None:
        np.random.seed(random_seed)

    _, meta_probs = generate_metacommunity(n_species, p, random_seed=random_seed)

    # Initialise each patch independently from the metacommunity
    patch_counts = np.zeros((n_patches, n_species), dtype=int)
    for k in range(n_patches):
        patch_counts[k] = local_community(meta_probs, J, random_seed=None)

    saved_times = [0]
    trajectory = [patch_counts.copy()]

    for t in range(t_max):
        # Pick one patch to update
        patch_idx = np.random.randint(n_patches)
        counts = patch_counts[patch_idx]

        # Death: remove one individual proportionally to abundance
        lose_prob = counts / J
        dead = np.random.choice(n_species, p=lose_prob)
        counts[dead] -= 1

        # Birth: choose source
        rand = np.random.rand()
        if rand < m:
            new_sp = np.random.choice(n_species, p=meta_probs)
        elif rand < m + d:
            # Pick a random neighbor (periodic boundary)
            neighbor = (patch_idx + np.random.choice([-1, 1])) % n_patches
            nb_counts = patch_counts[neighbor]
            nb_total = nb_counts.sum()
            if nb_total > 0:
                new_sp = np.random.choice(n_species, p=nb_counts / nb_total)
            else:
                new_sp = np.random.choice(n_species, p=meta_probs)
        else:
            local_probs = counts / counts.sum()
            new_sp = np.random.choice(n_species, p=local_probs)

        counts[new_sp] += 1

        if t % save_steps == 0:
            saved_times.append(t)
            trajectory.append(patch_counts.copy())

    return meta_probs, np.array(saved_times), np.array(trajectory), patch_counts
