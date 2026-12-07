"""Weighted pooled KM reference draws; censoring and event ties share risk sets."""
import numpy as np


def _prepare(event, time, times):
    event, time, times = np.asarray(event), np.asarray(time, float), np.asarray(times, float)
    if (time.ndim != 1 or not len(time) or event.shape != time.shape
            or not np.isin(event, [0, 1]).all() or not np.isfinite(time).all() or (time <= 0).any()
            or times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or (times < 0).any() or (np.diff(times) <= 0).any()):
        raise ValueError('Require aligned known events, positive follow-up and increasing query times')
    unique, inverse = np.unique(time, return_inverse=True)
    return event.astype(bool), inverse, np.searchsorted(unique, times, side='right') - 1, len(unique)


def _curve(prepared, weights):
    event, inverse, position, count = prepared
    weights = np.asarray(weights, float)
    if weights.shape != event.shape or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Require aligned finite positive weights')
    # Global scaling cancels and prevents weighted risk-set overflow.
    weights = weights / weights.max()
    risk = np.bincount(inverse, weights=weights, minlength=count)[::-1].cumsum()[::-1]
    deaths = np.bincount(inverse, weights=weights * event, minlength=count)
    survival = np.cumprod(1 - np.clip(deaths / risk, 0, 1))
    answer = np.where(position >= 0, survival[np.maximum(position, 0)], 1.)
    if not np.isfinite(answer).all() or (np.diff(answer) > 1e-12).any():
        raise ValueError('Invalid weighted KM curve')
    return answer


def weighted_curve(event, time, weights, times):
    """Product-limit survival, using all observed follow-up without IPCW."""
    return _curve(_prepare(event, time, times), weights)


def fit_draws(event, time, weights_iter, times):
    """Reuse risk-set indices; preserve failed replicate rows and reasons.

    These conditional resampling outputs do not establish nominal coverage.
    """
    prepared = _prepare(event, time, times)
    curves, successful, failed = [], [], []
    for replicate, weights in enumerate(weights_iter):
        curves.append(np.full(len(prepared[2]), np.nan))
        try:
            curves[-1] = _curve(prepared, weights)
            successful.append(replicate)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            failed.append(dict(replicate=replicate, reason=str(exc)))
    return dict(survival_draws=np.asarray(curves).reshape(len(curves), len(prepared[2])),
                attempted=len(curves), successful=successful, failed=failed)
