import numpy as np
from scipy.stats import logser


def generate_metacommunity(n_species, p, random_seed=None):
    """
    Generate a synthetic metacommunity species-abundance distribution
    using the logarithmic (log-series) discrete distribution.

    Parameters
    ----------
    n_species : int
        Number of species in the metacommunity.
    p : float
        Log-series parameter controlling the skew of the abundance
        distribution. Must satisfy 0 < p < 1.
    random_seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    abundance : numpy.ndarray
        Raw sampled metacommunity abundances of length n_species.
    probabilities : numpy.ndarray
        Normalized abundance vector (sums to 1) used for immigration draws.
    """
    abundance = logser.rvs(p, size=n_species, random_state=random_seed)
    probabilities = abundance / np.sum(abundance)
    return abundance, probabilities


def local_community(meta_probs, J, random_seed=None):
    """
    Generate an initial local community abundance vector by sampling
    J individuals from the metacommunity probability distribution.

    Parameters
    ----------
    meta_probs : numpy.ndarray
        Metacommunity probability vector of length n_species.
    J : int
        Total number of individuals in the local community.
    random_seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    local_counts : numpy.ndarray
        Species abundance vector of length n_species summing to J.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    local_counts = np.random.multinomial(J, meta_probs)
    return local_counts
