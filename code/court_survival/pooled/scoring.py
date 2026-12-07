"""Evaluate saved pooled predictions on shared supported test cases."""
import gc
import json
import numpy as np
import pandas as pd
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import concordance_index_censored
from ..runtime import ROOT, sha256, write_json
from .utils import signature as _digest
from .dataset import pooled_frames
from .metrics import evaluate_task, paired_brier_bootstrap
KEYS = ['scope','specification','evaluation_group','origin_days','family','arm']
FAMILIES = ('cox', 'rsf')

def harrell_followup(evaluation, survival):
    """All comparable observed-follow-up pairs ranked by the saved 30-day risk."""
    s = np.asarray(survival, dtype=float)
    if s.ndim != 1 or len(s) != len(evaluation) or not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError('One finite S(30) in [0,1] is required per evaluation case')
    times = evaluation.residual_days.to_numpy(dtype=float)
    events = evaluation.event
    if events.isna().any() or not events.isin([True, False]).all() or not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError('Invalid observed event/censoring data')
    event = events.to_numpy(dtype=bool)
    result = {'n': len(times), 'events': int(event.sum()),
        'events_after_day30': int((event & (times > 30)).sum()),
        'maximum_observed_residual_days': float(times.max()) if len(times) else np.nan,
        'harrell_c_observed_followup': np.nan, 'concordant': 0, 'discordant': 0,
        'tied_risk': 0, 'tied_time': 0, 'comparable_pairs': 0,
        'supported': False, 'reason': 'no_comparable_pairs'}
    if len(times) < 2 or not event.any():
        return result
    try:
        # Some supported library versions return NaN for zero pairs instead of
        # raising NoComparablePairException. Both mean unavailable, never C=0.
        with np.errstate(invalid='ignore', divide='ignore'):
            c, concordant, discordant, tied_risk, tied_time = concordance_index_censored(
                event, times, 1 - s, tied_tol=1e-8)
    except NoComparablePairException:
        return result
    pairs = int(concordant + discordant + tied_risk)
    if pairs and np.isfinite(c):
        result.update(harrell_c_observed_followup=float(c), concordant=int(concordant),
            discordant=int(discordant), tied_risk=int(tied_risk), tied_time=int(tied_time),
            comparable_pairs=pairs, supported=True, reason='')
    return result


def align_horizon_predictions(test, predictions):
    rows = predictions.loc[predictions.time.eq(30)].copy()
    if not test.case_id.is_unique or not rows.case_id.is_unique:
        raise ValueError('Prediction and test case identifiers must be unique at day30')
    if set(rows.case_id) != set(test.case_id):
        raise ValueError('Saved prediction identities differ from canonical test cases')
    aligned = rows.set_index('case_id').reindex(test.case_id)
    canonical = test.set_index('case_id')
    for name in ['event', 'residual_days', 'court_type', 'court_name', 'origin_days',
            'partition', 'population_group', 'source_population_group', 'registration_date',
            'known_court', 'calendar_supported', 'score_member']:
        if name in test:
            if name not in rows or not aligned[name].equals(canonical[name]):
                raise ValueError(f'Saved prediction metadata differs: {name}')
    return aligned.survival.to_numpy(dtype=float)


def join_harrell(scorecard,harrell):
    h=harrell.rename(columns={'n':'harrell_n','supported':'harrell_supported','reason':'harrell_reason'})
    merged=scorecard.merge(h,on=KEYS,how='outer',validate='one_to_one',indicator=True)
    if not merged['_merge'].eq('both').all():
        raise ValueError('Harrell and fixed-horizon metric keys differ')
    if not merged.n.eq(merged.harrell_n).all():
        raise ValueError('Harrell and fixed-horizon scoring cohorts differ')
    return merged.drop(columns=['harrell_n','_merge'])


def evaluate_checkpoint(cfg,scope,origin,spec,rows,frames,receipts):
    if spec != 'full':raise ValueError('Only full predictor models are supported')
    from .windows import evaluate_windows
    return evaluate_windows(cfg,scope,origin,rows,frames)
