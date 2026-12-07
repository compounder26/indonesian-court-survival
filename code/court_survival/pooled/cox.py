"""Native scikit-survival Coxnet fitting with separate numerical diagnostics.

Coxnet uses Breslow ties. Validation selects alpha and l1_ratio across the
configured near-ridge, elastic-net and LASSO candidates.
Curvature below is for approximate nominal Wald diagnostics only, not fitting.
"""
import warnings

import numpy as np
from scipy import linalg, sparse
from sklearn.exceptions import ConvergenceWarning
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

UNCERTAINTY = ("Approximate nominal Wald from smooth penalized Breslow curvature; "
               "ignores the small L1 term, tuning, feature selection and court clustering")


def smooth_breslow_covariance(x, event, time, beta, ridge):
    """Invert total smooth penalized information without dense case outer products."""
    x = sparse.csr_matrix(x, dtype=float)
    order = np.argsort(-np.asarray(time), kind='stable')
    x, event, time = x[order], np.asarray(event, bool)[order], np.asarray(time)[order]
    n, p = x.shape
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(time))]
    ends = np.r_[starts[1:], n]
    group = np.repeat(np.arange(len(starts)), ends-starts)
    deaths = np.bincount(group, weights=event, minlength=len(starts))
    eta = np.asarray(x @ beta).ravel()
    weight = np.exp(eta-eta.max())
    risk = np.cumsum(weight)[ends-1]
    moment_weight = np.cumsum((deaths/risk)[::-1])[::-1]
    information = (x.T @ x.multiply((weight*moment_weight[group])[:, None])).toarray()
    grouping = sparse.csr_matrix((np.ones(n), np.arange(n), np.r_[starts, n]),
                                  shape=(len(starts), n))
    first = grouping @ x.multiply(weight[:, None])
    running = np.zeros(p)
    for start in range(0, len(starts), 256):
        stop = min(start+256, len(starts))
        cumulative = np.cumsum(first[start:stop].toarray(), axis=0) + running
        running = cumulative[-1].copy()
        z = cumulative / risk[start:stop, None]
        information -= z.T @ (deaths[start:stop, None]*z)
    information.flat[::p+1] += ridge*n
    information = (information+information.T)/2
    covariance = linalg.cho_solve(linalg.cho_factor(information), np.eye(p))
    return (covariance+covariance.T)/2


def fit_cox_path(x, event, time, parameters, *, l1_ratio=1e-6):
    """Fit one native regularization path; tuning does not calculate inference."""
    parameters = sorted(set(float(p) for p in parameters), reverse=True)
    target = Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))
    def native_path(alphas):
        estimator = CoxnetSurvivalAnalysis(alphas=alphas, l1_ratio=l1_ratio,
            normalize=False, copy_X=False, fit_baseline_model=True, tol=1e-9, max_iter=100000)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            estimator.fit(sparse.csr_matrix(x).toarray(), target)
        return [dict(estimator=estimator, alpha=float(alpha),
                     coefficients=estimator.coef_[:, i].copy(), ties='breslow',
                     l1_ratio=l1_ratio, uncertainty=UNCERTAINTY)
                for i, alpha in enumerate(estimator.alphas_)]
    fits=native_path(parameters)
    # Native deviance stopping can shorten even an explicitly supplied path.
    # Fit omitted configured values individually; never silently skip them.
    for alpha in parameters:
        if not any(np.isclose(alpha,fit['alpha'],rtol=1e-10,atol=0) for fit in fits):
            fits.extend(native_path([alpha]))
    return sorted(fits,key=lambda fit:fit['alpha'],reverse=True)


def fit_cox(x, event, time, penalty, initial=None, *, l1_ratio=1e-6):
    """Fit through the public library API, then calculate diagnostic curvature."""
    fit = fit_cox_path(x, event, time, [penalty], l1_ratio=l1_ratio)[0]
    if l1_ratio <= 1e-6:
        fit['covariance'] = smooth_breslow_covariance(
            x, event, time, fit['coefficients'], penalty*(1-l1_ratio))
    else:
        fit['covariance'] = np.full((len(fit['coefficients']),)*2, np.nan)
        fit['uncertainty'] = 'Unavailable: near-ridge Wald approximation is not used for substantial L1 penalties'
    return fit
