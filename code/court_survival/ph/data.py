"""Fitting-only predictor views and checkpoint-frozen counting-process rows."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import SplineTransformer
from ..pooled.encoding import ExpandedEncoder, centered_gram, rank_columns, PROCESS

HEARING = ('past_scheduled_hearing_day_count', 'past_scheduled_hearing_row_count')
HISTORY = 'history_event_count_to_date'


def intervals(frame, cuts=(30, 60)):
    """Nonoverlapping (start, stop] rows, with a single original event at most."""
    cuts = np.asarray(cuts, float)
    if np.any(cuts <= 0) or np.any(np.diff(cuts) <= 0):
        raise ValueError('Cuts must be strictly increasing positive days')
    time = frame.residual_days.to_numpy(float)
    if not np.isfinite(time).all() or np.any(time <= 0) or not frame.case_id.is_unique:
        raise ValueError('Require unique cases and positive finite residual times')
    counts = 1 + np.searchsorted(cuts, time, side='left')
    case = np.repeat(np.arange(len(frame)), counts)
    period = np.concatenate([np.arange(k) for k in counts])
    starts = np.r_[0., cuts][period]
    ends = np.minimum(time[case], np.r_[cuts, np.inf][period])
    result = frame.iloc[case][['case_id'] + (['partition'] if 'partition' in frame else [])].reset_index(drop=True)
    result['case_index'], result['period'] = case, period
    result['start'], result['stop'] = starts, ends
    result['event'] = frame.event.to_numpy(bool)[case] & (ends == time[case])
    return result


class PredictorView:
    """One fitting dictionary/scaling, shared across all four Cox formulations."""
    def __init__(self, arm, form='linear'):
        if form not in ('linear', 'spline'):
            raise ValueError('Unknown functional form')
        self.arm, self.form = arm, form

    def fit(self, frame):
        self.base = ExpandedEncoder(self.arm).fit(frame)
        self.splines = {}
        x = self.base.transform(frame)
        names = list(self.base.names_)
        if self.form == 'spline':
            for j, name in enumerate(self.base.names_):
                if not name.startswith('numeric__') or name[9:] not in PROCESS:
                    continue
                transformer = SplineTransformer(n_knots=3, degree=2, include_bias=False,
                                                 knots='quantile', extrapolation='linear')
                column = x[:, j].toarray()
                if len(np.unique(column)) < 4:
                    continue
                values = transformer.fit_transform(column)
                scale = values.std(axis=0)
                scale[scale < 1e-12] = 1.
                self.splines[name] = (j, transformer, scale)
                x = sparse.hstack([x, sparse.csr_matrix(values / scale)], format='csr')
                names += [f'spline__{name[9:]}::{k}' for k in range(values.shape[1])]
        self.indices, _, _ = rank_columns(centered_gram(x))
        self.names = [names[j] for j in self.indices]
        return self

    def transform(self, frame):
        base = self.base.transform(frame)
        pieces = [base]
        for _, (j, transformer, scale) in self.splines.items():
            pieces.append(sparse.csr_matrix(transformer.transform(base[:, j].toarray()) / scale))
        return sparse.hstack(pieces, format='csr')[:, self.indices]

    def time_terms(self, frame):
        if self.arm != 'process':
            return np.empty((len(frame), 0)), []
        raw = self.base._raw_transform(frame)
        names = self.base.raw_names_
        history = raw[:, names.index('numeric__' + HISTORY)].toarray().ravel()
        hearing = sum(raw[:, names.index('numeric__' + name)].toarray().ravel() for name in HEARING) / 2
        return np.column_stack([history, hearing]), [HISTORY, 'hearing_activity_joint']


def model_matrix(view, frame, formulation, cuts=(30, 60)):
    """The event/censor time is a response; never included in case predictor X."""
    if formulation not in ('ordinary', 'stratified', 'time_varying', 'combined'):
        raise ValueError('Unknown Cox formulation')
    x = view.transform(frame)
    names = list(view.names)
    strata = frame.court_type.astype(str).to_numpy() if formulation in ('stratified', 'combined') else np.full(len(frame), 'ALL')
    # Remove contrasts constant within strata (e.g. court type), not case rows.
    gram = sum((centered_gram(x[strata == group]) for group in np.unique(strata)), np.zeros((x.shape[1],)*2))
    keep, _, _ = rank_columns(gram)
    x, names = x[:, keep], [names[j] for j in keep]
    z, znames = view.time_terms(frame)
    if formulation in ('time_varying', 'combined') and z.shape[1]:
        rows = intervals(frame, cuts)
        ix, periods = rows.case_index.to_numpy(int), rows.period.to_numpy(int)
        pieces = [x[ix]]
        for k in range(1, len(cuts)+1):
            pieces.append(sparse.csr_matrix(z[ix] * (periods == k)[:, None]))
            names += [f'tv__{name}::period{k}' for name in znames]
        return dict(x=sparse.hstack(pieces, format='csr'), time=rows.stop.to_numpy(),
                    event=rows.event.to_numpy(), strata=strata[ix], start=rows.start.to_numpy(),
                    names=names, base_keep=keep, time_names=znames, n_cases=len(frame))
    return dict(x=x, time=frame.residual_days.to_numpy(float), event=frame.event.to_numpy(bool),
                strata=strata, start=np.zeros(len(frame)), names=names, base_keep=keep,
                time_names=[], n_cases=len(frame))


def prediction_matrix(view, frame, model, period):
    x = view.transform(frame)[:, model['base_keep']]
    if model['time_names']:
        z, _ = view.time_terms(frame)
        x = sparse.hstack([x] + [sparse.csr_matrix(z * (period == k)) for k in range(1, len(model['cuts'])+1)], format='csr')
    return x
