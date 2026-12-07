"""Sparse PH/AFT maximum likelihood with a smooth full-design ridge penalty.

PH: S(t|x)=exp[-H0(t)*exp(x beta)].
AFT: S(t|x)=S0(t*exp(-x beta)).
Fit all observed follow-up; censored observations contribute log survival.
"""
import time as clock
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from . import distributions as d


def objective(family, structure, x, time, event, alpha, weights=None):
    if structure not in ('ph', 'aft'):
        raise ValueError('Unknown regression structure')
    x = sparse.csr_matrix(x)
    time, event = np.asarray(time, float), np.asarray(event, bool)
    weight = np.ones(len(time)) if weights is None else np.asarray(weights, float)
    n = weight.sum()
    z = np.log(time)
    q = len(d.bounds(family))
    unique, inverse = np.unique(z, return_inverse=True)
    event_counts = np.bincount(inverse, weights=weight*event)

    def function(parameters):
        theta, beta = parameters[:q], parameters[q:]
        eta = np.asarray(x@beta).ravel()
        if structure == 'ph':
            h, logh, hz, loghz, dh, dl = d.baseline(family, unique, theta)
            risk = d.exp(eta)
            expected = risk*h[inverse]
            loglike = np.dot(weight, event*(logh[inverse]+eta)-expected)
            risk_counts = np.bincount(inverse, weights=weight*risk)
            shape_score = event_counts@dl-risk_counts@dh
            score_eta = weight*(event-expected)
        else:
            h, logh, hz, loghz, dh, dl = d.baseline(family, z-eta, theta)
            loglike = np.dot(weight, event*(logh-eta)-h)
            shape_score = (weight*event)@dl-weight@dh
            score_eta = weight*(hz-event*(loghz+1))
        value = -loglike/n+.5*alpha*np.dot(beta, beta)
        gradient = np.r_[-shape_score/n, -np.asarray(x.T@score_eta).ravel()/n+alpha*beta]
        return float(value), gradient
    return function


def fit(family, structure, x, time, event, alpha=.001, *, weights=None,
        initial=None, maxiter=900, gtol=3e-6, precondition=True):
    x = sparse.csr_matrix(x)
    time, event = np.asarray(time, float), np.asarray(event)
    if (x.shape[0] != len(time) or len(event) != len(time) or not len(time)
            or not np.isfinite(time).all() or (time <= 0).any()
            or not np.isin(event, [0, 1]).all() or not event.any()
            or not np.isfinite(x.data).all() or alpha < 0):
        raise ValueError('Require positive observed times, events and finite aligned predictors')
    event = event.astype(bool)
    if weights is not None and (np.shape(weights) != time.shape or not np.isfinite(weights).all() or (np.asarray(weights) <= 0).any()):
        raise ValueError('Require finite positive frequency weights')
    function = objective(family, structure, x, time, event, alpha, weights)
    q = len(d.bounds(family))
    start = np.r_[d.initial(family, time, event), np.zeros(x.shape[1])] if initial is None else np.asarray(initial, float)
    limits = d.bounds(family)+[(-20., 20.)]*x.shape[1]
    if len(start) != len(limits):
        raise ValueError('Warm start does not match the fitting design')
    # Optimize rare categorical contrasts on comparable curvature scales. This
    # changes coordinates only: the likelihood, ridge penalty and beta bounds
    # remain defined in the original full-design coefficients.
    second_moment = np.asarray(x.power(2).mean(axis=0)).ravel() if x.shape[1] else np.empty(0)
    scale = np.r_[np.ones(q), np.minimum(100., 1/np.sqrt(np.maximum(second_moment+alpha, 1e-6)))]
    if not precondition:
        scale[:] = 1.
    def optimized(coordinates):
        value, gradient = function(coordinates*scale)
        return value, gradient*scale
    transformed_limits = [(low/step, high/step) for (low, high), step in zip(limits, scale)]
    tick = clock.monotonic()
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        result = minimize(optimized, start/scale, method='L-BFGS-B', jac=True, bounds=transformed_limits,
            options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-11, maxls=40, maxcor=15))
    solution = result.x*scale
    value, gradient = function(solution)
    projected = gradient.copy()
    boundary = []
    for j, (low, high) in enumerate(limits):
        if solution[j]-low < 1e-5:
            boundary.append(j)
            projected[j] = min(0., projected[j])
        if high-solution[j] < 1e-5:
            boundary.append(j)
            projected[j] = max(0., projected[j])
    maximum = float(np.max(np.abs(projected), initial=0))
    if not result.success or not np.isfinite(value) or not np.isfinite(gradient).all() or maximum > 3e-4:
        raise ValueError(f'{result.message}; iterations={result.nit}; projected_gradient={maximum:.4g}')
    n = len(time) if weights is None else float(np.sum(weights))
    loglike = -n*(value-.5*alpha*np.dot(solution[q:], solution[q:]))
    return dict(family=family, structure=structure, baseline=solution[:q], coefficients=solution[q:],
        alpha=float(alpha), n=int(n), events=int(event.sum() if weights is None else np.dot(weights,event)),
        log_likelihood=float(loglike), nominal_aic=float(-2*loglike+2*len(start)),
        nominal_bic=float(-2*loglike+np.log(n)*len(start)), parameter_count=len(start),
        information_criterion='ordinary MLE' if alpha == 0 else 'nominal parameter count; penalized, descriptive only',
        iterations=int(result.nit), max_gradient=maximum, boundary_parameters=sorted(set(boundary)),
        seconds=clock.monotonic()-tick, optimizer_message=str(result.message),
        preconditioning='sparse second-moment coordinates; original likelihood/penalty/bounds preserved' if precondition else 'none')


def parameters(model):
    return np.r_[model['baseline'], model['coefficients']]


def _predict_eta(model, eta, times):
    if model['structure'] == 'ph':
        h = d.baseline(model['family'], np.log(times), model['baseline'], derivatives=False)[0]
        cumulative = d.exp(eta)[:, None]*h[None, :]
    else:
        z = np.log(times)[None, :]-eta[:, None]
        cumulative = d.baseline(model['family'], z.ravel(), model['baseline'], derivatives=False)[0].reshape(z.shape)
    return np.exp(-cumulative)


def predict(model, x, times):
    eta = np.asarray(sparse.csr_matrix(x)@model['coefficients']).ravel()
    times = np.asarray(times, float)
    if times.ndim != 1 or not np.isfinite(times).all() or (times <= 0).any() or (np.diff(times) <= 0).any():
        raise ValueError('Prediction days must be positive, finite and increasing')
    # Bound gamma/special-function intermediates independently of cohort size.
    answer = np.empty((len(eta), len(times)))
    for start in range(0, len(eta), 4096):
        answer[start:start+4096] = _predict_eta(model, eta[start:start+4096], times)
    if not np.isfinite(answer).all() or (np.diff(answer, axis=1) > 1e-8).any():
        raise ValueError('Invalid fitted survival predictions')
    return answer
