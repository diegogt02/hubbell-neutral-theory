import numpy as np
from .metacommunity import generate_metacommunity, local_community


def simulate_hubbell(J, m, t_max, n_species, p, save_steps, nu=0.0, random_seed=None):
    """
    Simulate local neutral dynamics in Hubbell's model.

    At each step one individual is chosen to die proportionally to abundance.
    The replacement individual is:
      - a brand-new species (speciation) with probability nu,
      - drawn from the metacommunity with probability (1-nu)*m,
      - drawn from the local community with probability (1-nu)*(1-m).

    Parameters
    ----------
    J : int
        Total number of individuals in the local community (fixed).
    m : float
        Immigration probability (0 < m < 1).
    t_max : int
        Number of neutral update steps to simulate.
    n_species : int
        Number of species in the metacommunity.
    p : float
        Log-series parameter for the metacommunity (0 < p < 1).
    save_steps : int
        Interval at which the local community state is saved.
    nu : float, optional
        Per-birth speciation probability (default 0 = no speciation).
        New species are added to extra slots beyond the metacommunity species.
    random_seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    abundance : numpy.ndarray
        Raw metacommunity abundances.
    meta_probs : numpy.ndarray
        Normalized metacommunity probabilities.
    saved_times : numpy.ndarray
        Time points at which the state was saved.
    trajectory : numpy.ndarray
        Saved abundance vectors (shape: n_saved × total_slots).
    final_counts : numpy.ndarray
        Local abundance vector after t_max steps (length = total_slots).
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    abundance, meta_probs = generate_metacommunity(n_species, p, random_seed=random_seed)

    # Pre-allocate slots for speciation-born species
    max_new = int(nu * t_max * 3) + 50 if nu > 0 else 0
    total_slots = n_species + max_new

    local_counts = np.zeros(total_slots, dtype=int)
    local_counts[:n_species] = local_community(meta_probs, J, random_seed=random_seed)

    next_species_id = n_species  # index for the next new species

    saved_times = [0]
    trajectory = [local_counts.copy()]

    for t in range(t_max):
        lose_prob = local_counts / J
        dead_species = np.random.choice(total_slots, p=lose_prob)
        local_counts[dead_species] -= 1

        rand = np.random.rand()
        if nu > 0 and rand < nu:
            # Speciation: add a brand-new species
            if next_species_id < total_slots:
                local_counts[next_species_id] += 1
                next_species_id += 1
            else:
                # Buffer exhausted — fall back to local reproduction
                local_probs = local_counts / np.sum(local_counts)
                local_counts[np.random.choice(total_slots, p=local_probs)] += 1
        elif rand < nu + (1 - nu) * m:
            # Immigration from metacommunity
            new_species = np.random.choice(n_species, p=meta_probs)
            local_counts[new_species] += 1
        else:
            # Local reproduction
            local_probs = local_counts / np.sum(local_counts)
            local_counts[np.random.choice(total_slots, p=local_probs)] += 1

        if t % save_steps == 0:
            saved_times.append(t)
            trajectory.append(local_counts.copy())

    return abundance, meta_probs, np.array(saved_times), np.array(trajectory), local_counts
