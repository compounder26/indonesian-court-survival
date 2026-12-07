"""Constant-0.5 reference scored on the existing matched evaluation cohorts."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..runtime import ROOT, sha256, write_json
from .metrics import score_survival
from .followup import score_followup
from .percentile_brier import score_percentile_brier
from .training import OUT, ORIGINS, KEYS
from .utils import signature


def score_constant_reference(frame, followup_times, percentile_times, cfg):
    times = np.arange(5., 31.)
    scored = score_survival(frame, frame, np.full((len(frame), len(times)), .5), times, cfg)
    primary = scored['scores'].loc[lambda x: x.time.eq(30)].iloc[0].to_dict()
    integrated = scored['integrated'].iloc[0]
    primary.update(n=len(frame), integrated_brier=integrated.integrated_brier,
                   supported_ibs=bool(integrated.supported_ibs),
                   uno_c_tau30_excludes_exact30=integrated.uno_c_tau30_excludes_exact30)
    followup, _ = score_followup(frame, np.full((len(frame), len(followup_times)), .5),
                                 followup_times, np.zeros(len(frame)), np.full(len(frame), .5), cfg)
    primary['harrell_c_observed_followup'] = followup['harrell_c_followup']
    percentile, ibs = score_percentile_brier(frame, np.full((len(frame), len(percentile_times)), .5),
                                           np.asarray(percentile_times), cfg)
    percentile['ibs'] = ibs
    return primary, followup, percentile


def ensure_constant_reference(rows, cfg, followup, percentile):
    """One compact hash-bound result; no fitted-model or training-output mutation."""
    from .dataset import pooled_frames
    path = OUT/'constant_reference.json'
    producers = {name: sha256(ROOT/'code/court_survival'/name) for name in
                 ('pooled/references.py', 'pooled/metrics.py', 'pooled/followup.py',
                  'pooled/percentile_brier.py', 'pooled/dataset.py')}
    inputs = {name: sha256(OUT/name) for name in
              ('scorecard.csv', 'followup_receipt.json', 'percentile_brier_receipt.json')}
    row_hash = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    current = signature(dict(producers=producers, inputs=inputs, rows=row_hash, cfg=cfg))
    if path.exists():
        prior = json.loads(path.read_text('utf8'))
        if prior.get('signature') == current:
            tables = {name: pd.DataFrame(value) for name, value in prior['tables'].items()}
            if signature(prior['tables']) != prior['tables_sha256']:
                raise ValueError('Changed constant-reference results')
            return tables, prior
    tables = {'score': [], 'followup': [], 'percentile': []}
    for day in ORIGINS:
        evaluation = pooled_frames(rows.loc[rows.origin_days.eq(day)].copy(), day, cfg)['test_evaluation']
        for group in ['ALL'] + cfg['populations']:
            subset = evaluation if group == 'ALL' else evaluation.loc[evaluation.court_type.eq(group)]
            if subset.empty:
                continue
            existing = followup.loc[followup.origin_days.eq(day) & followup.evaluation_group.eq(group) & followup.family.eq('km')]
            if len(existing) != 1:
                raise ValueError(f'Expected one KM reference for checkpoint {day}/{group}')
            old = existing.iloc[0]
            times = np.arange(old.followup_start, old.followup_end + 1) if np.isfinite(old.followup_start) else np.array([])
            pdaily = percentile.loc[percentile.origin_days.eq(day) & percentile.evaluation_group.eq(group) & percentile.family.eq('km')].sort_values('time')
            if pdaily.empty:
                raise ValueError(f'Missing percentile grid for checkpoint {day}/{group}')
            primary, result, daily = score_constant_reference(subset, times, pdaily.time.to_numpy(), cfg)
            keys = dict(scope='complete_case', origin_days=day, specification='full', family='random',
                        arm='context', evaluation_group=group)
            tables['score'].append(dict(keys, **primary))
            tables['followup'].append(dict(keys, **result, risk_definition='constant risk', tail_reason=old.tail_reason))
            tables['percentile'].extend(daily.assign(**keys, percentile_10=pdaily.percentile_10.iloc[0],
                                                   percentile_90=pdaily.percentile_90.iloc[0]).to_dict('records'))
            print(f'Constant-0.5 reference: checkpoint {day}/{group}', flush=True)
    # pandas serializes missing metric values to JSON null, preserving honest suppression.
    encoded = {name: json.loads(pd.DataFrame(value).to_json(orient='records', double_precision=15))
               for name, value in tables.items()}
    receipt = dict(status='complete', signature=current, producer_sha256=producers, input_sha256=inputs,
                   checkpoint_rows_sha256=row_hash, models_fitted=False, survival_probability=.5,
                   censoring_reference='matched evaluation group',
                   tables_sha256=signature(encoded), tables=encoded)
    write_json(path, receipt)
    return {name: pd.DataFrame(value) for name, value in encoded.items()}, receipt
