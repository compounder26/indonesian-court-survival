"""Training-only censored distribution fits and working-iid bootstrap KS.

The bootstrap is a model check under independent event/censor times within
the described group, not a court-cluster-valid hypothesis test. Rounded-day
observations and parameter re-estimation are reproduced. Unidentified reverse-KM
censoring tail mass stays at infinity; it is never forced to the last observed day.
"""
import math
import numpy as np
from scipy import sparse
from . import distributions as d
from .models import fit, parameters


def counts(time, event):
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    if len(time) and time.max() <= 100000 and np.array_equal(time, time.astype(np.int64)):
        codes = time.astype(np.int64)
        total = np.bincount(codes).astype(float)
        deaths = np.bincount(codes, weights=event.astype(float), minlength=len(total))
        keep = total > 0
        return np.flatnonzero(keep).astype(float), total[keep], deaths[keep], np.cumsum(total[::-1])[::-1][keep]
    unique, inverse = np.unique(time, return_inverse=True)
    total = np.bincount(inverse).astype(float)
    deaths = np.bincount(inverse, weights=np.asarray(event, float))
    risk = np.cumsum(total[::-1])[::-1]
    return unique, total, deaths, risk


def _censoring_distribution(time, event):
    unique, total, deaths, risk = counts(time, event)
    censor = total-deaths
    denominator = risk-deaths  # judgments precede censoring at tied days
    g = np.cumprod(1-np.divide(censor, denominator, out=np.zeros_like(censor), where=denominator > 0))
    return unique, 1-g


def _sample_censoring(unique, cdf, size, rng):
    positions = np.searchsorted(cdf, rng.random(size), side='left')
    return np.where(positions < len(unique), unique[np.minimum(positions, len(unique)-1)], np.inf)


def censoring_sample(time, event, size, rng):
    return _sample_censoring(*_censoring_distribution(time, event), size, rng)


def ks_distance(time, event, model, end):
    unique, total, deaths, risk = counts(time, event)
    after = np.cumprod(1-deaths/risk)
    before = np.r_[1., after[:-1]]
    use = unique <= end
    if not use.any():
        fitted_end = np.exp(-d.baseline(model['family'],np.log(np.array([end])),model['baseline'],derivatives=False)[0][0])
        return float(1-fitted_end)
    fitted = np.exp(-d.baseline(model['family'], np.log(unique[use]), model['baseline'], derivatives=False)[0])
    position = np.searchsorted(unique,end,side='right')-1
    km_end = 1. if position < 0 else after[position]
    fitted_end = np.exp(-d.baseline(model['family'],np.log(np.array([end])),model['baseline'],derivatives=False)[0][0])
    return float(max(np.abs(after[use]-fitted).max(), np.abs(before[use]-fitted).max(),abs(km_end-fitted_end)))


def _univariate(family, time, event, initial=None):
    # Exact frequency compression of the continuous right-censored likelihood.
    unique, total, deaths, _ = counts(time, event)
    observed, status = np.tile(unique, 2), np.repeat([True, False], len(unique))
    weights = np.r_[deaths, total-deaths]
    keep = weights > 0
    model = fit(family, 'aft', sparse.csr_matrix((keep.sum(), 0)), observed[keep], status[keep],
        alpha=0., weights=weights[keep], initial=initial, maxiter=700)
    if family == 'generalized_gamma':
        # The same two-branch fitting procedure is used for observed data and
        # every bootstrap sample. Starting from the other sign is a numerical
        # search, not a test-data model choice.
        alternate = parameters(model).copy()
        alternate[-1] = -.5 if model['baseline'][-1] >= 0 else .5
        try:
            other = fit(family,'aft',sparse.csr_matrix((keep.sum(),0)),observed[keep],status[keep],
                alpha=0.,weights=weights[keep],initial=alternate,maxiter=700)
            if other['log_likelihood'] > model['log_likelihood']:
                model = other
        except ValueError as exc:
            model['alternate_start_failure'] = str(exc)
    return model


def distribution_fit(family, time, event, *, window=180, replicates=99, seed=20261105):
    time, event = np.asarray(time, float), np.asarray(event, bool)
    model = _univariate(family, time, event)
    unique, total, deaths, risk = counts(time, event)
    censor = total-deaths
    denominator = risk-deaths
    g = np.cumprod(1-np.divide(censor, denominator, out=np.zeros_like(censor), where=denominator > 0))
    eligible = (unique <= window) & (risk >= max(20, .01*len(time))) & (g >= .1)
    if not eligible.any():
        raise ValueError('Insufficient risk-set/censoring support for KS')
    end = float(unique[eligible][-1])
    statistic = ks_distance(time, event, model, end)
    rng = np.random.default_rng(seed)
    simulated = []
    errors = {}
    censoring_distribution = _censoring_distribution(time, event)
    for _ in range(replicates):
        t = np.maximum(1., np.rint(d.sample(family, model['baseline'], len(time), rng)))
        c = _sample_censoring(*censoring_distribution, len(time), rng)
        e = t <= c
        observed = np.minimum(t, c)
        try:
            fitted = _univariate(family, observed, e, parameters(model))
            simulated.append(ks_distance(observed, e, fitted, end))
        except (ValueError, FloatingPointError) as exc:
            key = str(exc)
            errors[key] = errors.get(key, 0)+1
    supported = len(simulated) >= max(2, math.ceil(.8*replicates))
    p = (1+np.sum(np.asarray(simulated) >= statistic))/(len(simulated)+1) if supported else np.nan
    fitted = np.exp(-d.baseline(family, np.log(unique), model['baseline'], derivatives=False)[0])
    curve = dict(time=unique, km=np.cumprod(1-deaths/risk), fitted=fitted, at_risk=risk)
    summary = dict(family=family, n=len(time), events=int(event.sum()), censored=int((~event).sum()),
        log_likelihood=model['log_likelihood'], aic=model['nominal_aic'], bic=model['nominal_bic'],
        ks_distance=statistic, ks_support_end=end, ks_p_working_iid=float(p),
        ks_bootstrap_requested=replicates, ks_bootstrap_success=len(simulated),
        ks_supported=bool(supported), ks_failure_counts=errors,
        boundary_parameters=model['boundary_parameters'], status='complete',
        inference='working independent case/event-censor bootstrap; not court-cluster inference',
        observation='continuous likelihood approximation to integer days; nearest-day rounding reproduced')
    return dict(summary=summary, model=model, curve=curve)
