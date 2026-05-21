"""
Analysis functions for species abundance distributions (SADs).

Implements Preston octave binning and lognormal SAD fitting.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import gammaln, logsumexp


def preston_octaves(abundances):
    """
    Bin species abundances into log₂ (Preston) octave classes.

    Each octave k covers the interval [2^(k-1), 2^k - 1] of abundance.
    Species that fall exactly on a boundary (power of 2) are split evenly
    between the two adjacent octaves, following Preston's original convention.

    Parameters
    ----------
    abundances : array_like
        1-D array of species abundances (integers ≥ 1).

    Returns
    -------
    bin_centers : numpy.ndarray
        Log₂ mid-point of each occupied octave bin.
    counts : numpy.ndarray
        Number of species in each octave bin (float because boundary
        species contribute 0.5 to each adjacent bin).
    """
    abundances = np.asarray(abundances, dtype=float)
    abundances = abundances[abundances > 0]

    log2_abd = np.log2(abundances)
    max_oct = int(np.ceil(log2_abd.max())) + 1
    # bins are [0,1), [1,2), [2,3), ... in log2 space
    bin_edges = np.arange(0, max_oct + 1, dtype=float)

    counts = np.zeros(len(bin_edges) - 1)
    for val in log2_abd:
        lo = int(np.floor(val))
        if val == lo and lo > 0:
            # boundary: split 0.5 / 0.5
            counts[lo - 1] += 0.5
            if lo < len(counts):
                counts[lo] += 0.5
        else:
            if lo < len(counts):
                counts[lo] += 1.0

    occupied = counts > 0
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers[occupied], counts[occupied]


def fit_lognormal_sad(abundances, bin_centers):
    """
    Fit a lognormal SAD to the observed species abundance distribution
    and return the expected species count at each Preston octave bin.

    A lognormal SAD is equivalent to a normal distribution in log₂-abundance
    space.  We fit the normal (μ, σ) to the individual log₂-abundances and
    then integrate the PDF over each octave bin, scaled by total species count.

    Parameters
    ----------
    abundances : array_like
        1-D array of positive species abundances.
    bin_centers : array_like
        Log₂ bin centres at which to evaluate the fitted curve
        (as returned by ``preston_octaves``).

    Returns
    -------
    mu : float
        Mean of the fitted normal distribution in log₂-abundance space.
    sigma : float
        Standard deviation.
    expected : numpy.ndarray
        Expected species count at each bin centre, matching the scale
        of the Preston octave counts.
    """
    abundances = np.asarray(abundances, dtype=float)
    log2_abd = np.log2(abundances[abundances > 0])
    mu, sigma = norm.fit(log2_abd)

    S = len(log2_abd)
    # Each octave bin has width 1 in log₂ space
    expected = S * norm.pdf(bin_centers, loc=mu, scale=sigma)
    return mu, sigma, expected


