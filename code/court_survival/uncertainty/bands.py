"""Approximate simultaneous confidence bands on an explicitly finite daily grid.

These constructions depend on a valid joint bootstrap/influence approximation;
max calibration does not repair bias, model misspecification or selection.
"""
from statistics import NormalDist
import numpy as np


def monotone_closure(lower, upper):
    """Intersect a band with the known nonincreasing survival shape.

    Every nonincreasing curve inside the input band remains inside this one.
    This operation is justified for a joint band, not for separate marginals.
    """
    lower = np.maximum.accumulate(np.asarray(lower, float)[::-1])[::-1]
    upper = np.minimum.accumulate(np.asarray(upper, float))
    if np.any(lower > upper + 1e-12):
        raise ValueError("Joint survival band has no monotone solution")
    return lower, upper


def gaussian_process(covariance, *, draws=1999, seed=20261106):
    """Draw the full joint log-hazard error; retain all process realizations."""
    covariance = np.asarray(covariance, float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not np.isfinite(covariance).all() or draws < 999):
        raise ValueError("Invalid joint Gaussian band calibration")
    if not len(covariance):
        return np.empty((draws,0))
    sd = np.sqrt(np.maximum(np.diag(covariance), 0))
    if np.any(sd <= 0):
        raise ValueError("Gaussian calibration requires identified positive variance")
    corr = covariance / sd[:,None] / sd[None,:]
    if not np.allclose(corr, corr.T, rtol=1e-8, atol=1e-10):
        raise ValueError("Joint covariance must be symmetric")
    eigenvalues, vectors = np.linalg.eigh((corr+corr.T)/2)
    if eigenvalues.min() < -1e-8*max(1., eigenvalues.max()):
        raise ValueError("Joint covariance is not positive semidefinite")
    retained = eigenvalues > 1e-12*max(1., eigenvalues.max())
    factor = vectors[:,retained] * np.sqrt(np.maximum(eigenvalues[retained],0))
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((draws, factor.shape[1])) @ factor.T)*sd


def gaussian_critical(covariance, level, *, draws=1999, seed=20261106):
    if not 0 < level < 1:
        raise ValueError("Invalid confidence level")
    process=gaussian_process(covariance,draws=draws,seed=seed)
    if not process.shape[1]:
        return NormalDist().inv_cdf((1+level)/2)
    maximum=np.max(np.abs(process)/np.sqrt(np.diag(covariance)),axis=1)
    return max(float(np.quantile(maximum,level,method="weibull")),NormalDist().inv_cdf((1+level)/2))


def bootstrap_band(draws, point, level):
    draws, point = np.asarray(draws,float), np.asarray(point,float)
    if (draws.ndim != 2 or point.ndim != 1 or draws.shape[1:] != point.shape
            or len(draws) < 2 or not 0 < level < 1 or not np.isfinite(draws).all()
            or not np.isfinite(point).all() or np.any((draws < 0) | (draws > 1))
            or np.any((point < 0) | (point > 1))):
        raise ValueError("Invalid joint bootstrap band inputs")
    sd = np.std(draws, axis=0, ddof=1)
    identified = np.isfinite(sd) & (sd > 1e-12)
    critical = 0.
    if identified.any():
        maximum = np.max(np.abs(draws[:,identified]-point[identified])/sd[identified], axis=1)
        critical = float(np.quantile(maximum, level, method="weibull"))
    tail = (1-level)/2
    marginal = np.quantile(draws, [tail,1-tail], axis=0, method="weibull")
    lower = np.minimum(np.clip(point-critical*sd,0,1), marginal[0])
    upper = np.maximum(np.clip(point+critical*sd,0,1), marginal[1])
    # Union with an unstudentized probability-scale sup-norm band. This
    # calibrates a second defined joint error metric without noisy local SDs.
    absolute = float(np.quantile(np.max(np.abs(draws-point),axis=1),level,method="weibull"))
    lower = np.minimum(lower,np.clip(point-absolute,0,1))
    upper = np.maximum(upper,np.clip(point+absolute,0,1))
    # No empirical variation does not identify population survival at t>0.
    # Use a vacuous bound, never an artificial exact event-date claim.
    lower[~identified], upper[~identified] = 0., 1.
    lower, upper = monotone_closure(lower, upper)
    return lower, upper, dict(critical_value=critical, probability_supremum_critical=absolute,
        unidentified_time_count=int((~identified).sum()), calibration_replicates=len(draws))
