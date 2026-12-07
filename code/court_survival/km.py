"""Kaplan–Meier steps for observed event/censoring times."""
import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator


def km_curve(duration, events):
    duration = np.asarray(duration, dtype=float)
    if not len(duration) or not np.isfinite(duration).all() or (duration < 0).any():
        raise ValueError('Nonempty nonnegative follow-up is required')
    time, survival = kaplan_meier_estimator(np.asarray(events, dtype=bool), duration)
    return np.r_[0., time], np.r_[1., survival]
