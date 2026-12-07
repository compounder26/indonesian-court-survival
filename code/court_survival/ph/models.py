"""Statsmodels Breslow likelihood with SciPy smooth ridge optimization.

The baseline adapter explicitly includes jumps at t, and interval likelihood
uses strict entry < t. Penalties are normalized by original case count.
"""
import time as clock
import numpy as np
from scipy import sparse, optimize


def breslow_baselines(x, time, event, strata, coefficients, start=None):
    """Right-continuous Breslow increments d(t)/sum_{entry<t<=stop} exp(eta)."""
    time, event, strata = np.asarray(time), np.asarray(event, bool), np.asarray(strata)
    start = np.zeros(len(time)) if start is None else np.asarray(start)
    eta = np.asarray(x @ coefficients).ravel()
    result = {}
    for group in np.unique(strata):
        active = strata == group
        t, e, left, lp = time[active], event[active], start[active], eta[active]
        failures, counts = np.unique(t[e], return_counts=True)
        if not len(failures):
            raise ValueError(f'Stratum without observed events: {group}')
        shift = float(lp.max())
        weight = np.exp(lp - shift)
        stops = np.argsort(t)
        starts = np.argsort(left)
        stopped = np.r_[0., np.cumsum(weight[stops])]
        entered = np.r_[0., np.cumsum(weight[starts])]
        risk = entered[np.searchsorted(left[starts], failures, side='left')] - stopped[np.searchsorted(t[stops], failures, side='left')]
        # Subtracting two near-equal cumulative sums loses late low-risk cases.
        # Re-sum only suspicious event risk sets using their actual active rows.
        for i in np.flatnonzero(risk < 1e-7 * weight.sum()):
            risk[i] = weight[(left < failures[i]) & (t >= failures[i])].sum()
        if np.any(risk <= 0):
            raise ValueError('Empty event risk set')
        # Preserve the shift instead of exponentiating an extreme LP.
        result[str(group)] = dict(time=failures, increments=counts / risk,
                                  shift=shift, cumulative=np.cumsum(counts / risk))
    return result


def fit_ridge(x, time, event, strata, alpha, *, start=None, n_cases=None, initial=None,
              max_iterations=600, gradient_tolerance=2e-6):
    from statsmodels.duration.hazard_regression import PHReg
    import psutil
    x = sparse.csr_matrix(x)
    n_cases = len(time) if n_cases is None else n_cases
    if alpha <= 0 or n_cases <= 0:
        raise ValueError('Require positive ridge penalty and original case count')
    start = np.zeros(len(time)) if start is None else np.asarray(start, float)
    required = 2.5 * x.shape[0] * x.shape[1] * 8 + 512 * 2**20
    if required > psutil.virtual_memory().available:
        raise ValueError(f'Insufficient available memory for exact PHReg design: need {required/2**30:.2f} GiB')
    # PHReg entry is inclusive, whereas counting-process rows are (start,stop].
    native = PHReg(np.asarray(time, float), x.toarray(), status=np.asarray(event, bool),
                   entry=np.nextafter(start, np.inf), strata=np.asarray(strata), ties='breslow')
    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.maximum(0., np.asarray(x.multiply(x).mean(axis=0)).ravel()-mean**2)
    scale = np.sqrt(alpha + np.asarray(event, bool).sum()/n_cases * variance)
    def objective(theta):
        beta = theta / scale
        loss = -native.loglike(beta) / n_cases + alpha * np.dot(beta, beta) / 2
        gradient = -native.score(beta) / n_cases + alpha * beta
        return loss, gradient / scale
    initial = np.zeros(x.shape[1]) if initial is None else np.asarray(initial)
    tick = clock.monotonic()
    fit = optimize.minimize(objective, initial*scale, jac=True, method='L-BFGS-B',
        options=dict(maxiter=max_iterations, gtol=gradient_tolerance, ftol=1e-12, maxls=30, maxcor=20))
    loss, gradient = objective(fit.x)
    beta = fit.x / scale
    error = float(np.max(np.abs(gradient*scale)))
    if not np.isfinite(loss) or error > gradient_tolerance * 5:
        raise ValueError(f'Ridge fit not converged: {fit.message}; max_gradient={error:.3g}')
    return dict(coefficients=beta, alpha=float(alpha), n_cases=int(n_cases), n_rows=len(time),
                iterations=int(fit.nit), max_gradient=error, seconds=clock.monotonic()-tick,
                optimizer='scipy L-BFGS-B; statsmodels PHReg Breslow loglike/score',
                preconditioner='diagonal event-scaled predictor variance plus ridge; objective unchanged',
                baselines=breslow_baselines(x, np.asarray(time), event, strata, beta, start))


def predict_survival(model, x, strata, times):
    """Ordinary/stratified predictor; interval extension supplies each period LP."""
    times, strata = np.asarray(times, float), np.asarray(strata).astype(str)
    eta = np.asarray(x @ model['coefficients']).ravel()
    result = np.empty((len(eta), len(times)))
    for group in np.unique(strata):
        if group not in model['baselines']:
            raise ValueError(f'No fitted baseline for {group}')
        base = model['baselines'][group]
        j = np.searchsorted(base['time'], times, side='right')-1
        cumulative = np.where(j >= 0, base['cumulative'][np.maximum(j, 0)], 0.)
        mask = strata == group
        result[mask] = np.exp(-np.exp(np.clip(eta[mask]-base['shift'], -700, 700))[:, None] * cumulative)
    return result


def curves(view, frame, model, times):
    """Integrate each case's predicted hazard, using known follow-up time only."""
    from .data import prediction_matrix
    times = np.asarray(times, float)
    strata = frame.court_type.astype(str).to_numpy() if model['stratified'] else np.full(len(frame), 'ALL')
    cumulative = np.zeros((len(frame), len(times)))
    bounds = [0.] + list(model['cuts']) + [np.inf] if model['time_names'] else [0., np.inf]
    for period, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        x = prediction_matrix(view, frame, model, period)
        eta = np.asarray(x @ model['coefficients']).ravel()
        for group in np.unique(strata):
            base = model['baselines'][group]
            take = (base['time'] > left) & (base['time'] <= right)
            t, increment = base['time'][take], base['increments'][take]
            if not len(t):
                continue
            j = np.searchsorted(t, times, side='right')-1
            hazard = np.where(j >= 0, np.cumsum(increment)[np.maximum(j, 0)], 0.)
            mask = strata == group
            cumulative[mask] += np.exp(np.clip(eta[mask]-base['shift'], -700, 700))[:, None]*hazard
    return np.exp(-cumulative)
