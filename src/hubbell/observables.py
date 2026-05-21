import numpy as np


def compute_diversity_partitioning(patch_counts):
    """
    Compute alpha, beta, and gamma diversity from a multi-patch community.

    Uses the Shannon diversity index.

    Alpha  = mean within-patch diversity (arithmetic mean over patches)
    Gamma  = diversity of the pooled community (all patches combined)
    Beta   = Gamma - Alpha  (additive partitioning, Lande 1996)

    Parameters
    ----------
    patch_counts : array_like, shape (n_patches, n_species)
        Abundance matrix.  Rows are patches, columns are species.

    Returns
    -------
    dict with keys:
        alpha      — mean per-patch Shannon H'
        gamma      — Shannon H' of pooled community
        beta       — additive beta diversity (gamma - alpha)
        richness_alpha — mean per-patch species richness
        richness_gamma — total species richness in the pooled community
    """
    patch_counts = np.asarray(patch_counts, dtype=float)
    n_patches, n_species = patch_counts.shape

    def _shannon(counts):
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts[counts > 0] / total
        return float(-np.sum(p * np.log(p)))

    alphas = np.array([_shannon(patch_counts[k]) for k in range(n_patches)])
    alpha = float(alphas.mean())

    pooled = patch_counts.sum(axis=0)
    gamma = _shannon(pooled)

    richness_alpha = float(np.mean(np.sum(patch_counts > 0, axis=1)))
    richness_gamma = int(np.sum(pooled > 0))

    return {
        "alpha": alpha,
        "gamma": gamma,
        "beta": gamma - alpha,
        "richness_alpha": richness_alpha,
        "richness_gamma": richness_gamma,
    }


def compute_observables(local_counts):
    """
    Compute ecological observables from a local community abundance vector.

    Parameters
    ----------
    local_counts : array_like
        1-D vector of species abundances in the local community.

    Returns
    -------
    dict
        - J : total abundance
        - richness : number of species with abundance > 0
        - relative_abundances : abundances normalized by J
        - rank_abundance : positive abundances sorted largest to smallest
        - shannon : Shannon diversity index H'
        - simpson : Simpson diversity index (1 - D)
    """
    local_counts = np.array(local_counts, dtype=float)

    if local_counts.ndim != 1:
        raise ValueError("local_counts must be a 1D array")

    if np.any(local_counts < 0):
        raise ValueError("local_counts must contain non-negative values")

    J = np.sum(local_counts)

    if J <= 0:
        raise ValueError("Total abundance must be positive")

    richness = int(np.sum(local_counts > 0))
    relative_abundances = local_counts / J

    positive_counts = local_counts[local_counts > 0]
    rank_abundance = np.sort(positive_counts)[::-1]

    positive_relative = relative_abundances[relative_abundances > 0]
    shannon = -np.sum(positive_relative * np.log(positive_relative))
    simpson = 1 - np.sum(positive_relative ** 2)

    return {
        "J": J,
        "richness": richness,
        "relative_abundances": relative_abundances,
        "rank_abundance": rank_abundance,
        "shannon": shannon,
        "simpson": simpson,
    }
