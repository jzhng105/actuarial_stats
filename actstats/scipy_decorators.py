"""Local fit estimators for discrete distributions. SciPy's objects stay untouched."""

import numpy as np


def fit_poisson(data):
    """Estimate the Poisson rate by the sample mean."""
    return (np.mean(data),)


def fit_negative_binomial(data):
    """Estimate (r, p) by matching the first two moments."""
    mean = np.mean(data)
    variance = np.var(data)
    if variance <= mean:
        raise ValueError("Variance must be greater than the mean for a negative binomial distribution.")
    return mean**2 / (variance - mean), mean / variance
