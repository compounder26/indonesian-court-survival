"""Exploratory guide-style percentile Brier curves from saved fitted models."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, integrated_brier_score

from ..runtime import ROOT, sha256, write_json
from .metrics import metric_support, survival_target
from .training import OUT, ORIGINS, planned_tasks, directory_for, checked_receipt
from .utils import signature


def percentile_grid(frame):
    bounds = tuple(np.percentile(frame.residual_days.to_numpy(float), [10, 90]))
    return np.arange(bounds[0], bounds[1] + 1), bounds


def score_percentile_brier(frame, probabilities, times, cfg):
    y = survival_target(frame)
    support = metric_support(frame, frame, times, cfg)
    support['brier'] = np.nan
    # Suppress unsupported points; late event flags are irrelevant to each horizon.
    for j in np.flatnonzero(support.supported.to_numpy()):
        target = y.copy()
        target['event'][target['time'] > times[j]] = False
        support.loc[j, 'brier'] = brier_score(y, target, probabilities[:, [j]], [times[j]])[1][0]
    ibs = np.nan
    if len(times) >= 2 and support.supported.all():
        target = y.copy()
        target['event'][target['time'] > times[-1]] = False
        ibs = float(integrated_brier_score(y, target, probabilities, times))
    return support, ibs


def ensure_percentile_results(rows, cfg):
    from joblib import load
    from .dataset import pooled_frames
    from .followup import _predict_saved
    from .scoring import align_horizon_predictions
    tasks = planned_tasks()
    bindings = {}
    for task in tasks:
        directory = directory_for(task)
        if checked_receipt(directory) is None:
            raise ValueError(f'Incomplete saved fit: {directory}')
        path = directory / 'receipt.json'
        bindings[str(path.relative_to(ROOT))] = sha256(path)
    producers = {name: sha256(ROOT/'code/court_survival'/name) for name in
                 ('pooled/percentile_brier.py', 'pooled/followup.py', 'pooled/metrics.py',
                  'pooled/dataset.py', 'pooled/encoding.py', 'pooled/training.py', 'pooled/scoring.py')}
    digest = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    sig = signature(dict(inputs=bindings, producers=producers, rows=digest, cfg=cfg))
    receipt_path = OUT/'percentile_brier_receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text('utf8'))
        if receipt.get('signature') == sig and all(sha256(OUT/n) == h for n,h in receipt['artifacts'].items()):
            return pd.read_csv(OUT/'percentile_brier_daily.csv'), receipt
    daily = []
    for day in ORIGINS:
        frames = pooled_frames(rows.loc[rows.origin_days.eq(day)].copy(), day, cfg)
        evaluation, test = frames['test_evaluation'], frames['test']
        groups = {}
        model_end = frames['development'].residual_days.max()
        for group in ['ALL'] + cfg['populations']:
            subset = evaluation if group == 'ALL' else evaluation.loc[evaluation.court_type.eq(group)]
            if len(subset) < 2:
                continue
            times, bounds = percentile_grid(subset)
            groups[group] = (subset, times, bounds)
        query = np.unique(np.r_[30., *[times for _, times, _ in groups.values()]])
        # A model cannot predict beyond the development follow-up.
        if len(query) and query.max() > model_end:
            raise ValueError(f'Percentile grid exceeds model support at checkpoint {day}')
        for task in [task for task in tasks if task[1] == day]:
            print(f'Percentile Brier day {day}: {task[2:]}', flush=True)
            directory = directory_for(task)
            model = load(directory/'model.joblib')
            matrix, _ = _predict_saved(model, evaluation, query)
            saved = pd.read_parquet(directory/'predictions.parquet', filters=[('time', '=', 30)])
            s30 = pd.Series(align_horizon_predictions(test, saved), index=test.case_id).reindex(evaluation.case_id).to_numpy()
            if not np.allclose(matrix[:, np.searchsorted(query, 30)], s30, rtol=1e-8, atol=1e-10):
                raise ValueError(f'Saved prediction mismatch: {task}')
            for group, (subset, times, bounds) in groups.items():
                mask = evaluation.case_id.isin(subset.case_id).to_numpy()
                result, ibs = score_percentile_brier(subset, matrix[mask][:, np.searchsorted(query, times)], times, cfg)
                keys = dict(zip(('scope', 'origin_days', 'specification', 'family', 'arm'), task))
                daily.append(result.assign(**keys, evaluation_group=group, percentile_10=bounds[0],
                                           percentile_90=bounds[1], ibs=ibs))
            del model, matrix
    result = pd.concat(daily, ignore_index=True)
    path = OUT/'percentile_brier_daily.csv'
    result.to_csv(path, index=False)
    receipt = dict(status='complete', signature=sig, producer_sha256=producers, input_sha256=bindings,
                   checkpoint_rows_sha256=digest, models_fitted=False, exploratory_after_previous_results=True,
                   percentile_population='matched held-out evaluation group, observed residual event and censor times',
                   grid='numpy.arange(p10, p90 + 1), matching guide', censoring_reference='evaluation group',
                   artifacts={path.name: sha256(path)})
    write_json(receipt_path, receipt)
    return result, receipt


def render_percentile_brier(daily):
    import matplotlib.pyplot as plt
    from .display import plot_image, table, FAMILY
    daily = daily.loc[daily.specification.eq("full")]
    chunks = ['<section id="percentile-brier"><h2>Exploratory Brier curves · 10th–90th percentiles</h2>'
              '<p>Percentiles use observed residual judgment and censoring times in each matched held-out group. '
              'Daily grid follows the guide (arange from the 10th percentile to below the 90th percentile plus one day). '
              'Censoring weights use the evaluation group; existing support checks apply. IBS is unavailable if any grid point fails. '
              'Intervals differ across checkpoints and court groups. These results are exploratory, after earlier results.</p>']
    columns = [('family_label','Model','text'), ('arm','Arm','text'), 
               ('n','Scored n','int'), ('percentile_10','10th percentile','number'), ('percentile_90','90th percentile','number'),
               ('time_start','Grid start','number'), ('time_end','Grid end','number'), ('ibs','IBS','number'), ('failure','Support failure','text')]
    for day in ORIGINS:
        chunks.append(f'<h3>Checkpoint {day}</h3>')
        for group in ['ALL', 'PA', 'PN', 'MS']:
            part = daily.loc[daily.origin_days.eq(day) & daily.evaluation_group.eq(group)]
            if part.empty: continue
            fig, ax = plt.subplots(figsize=(9, 4))
            summaries = []
            for (family, arm, spec), rows in part.groupby(['family','arm','specification'], sort=True):
                rows = rows.sort_values('time')
                label = f'{FAMILY[family]} · {arm}'
                ax.plot(rows.time, rows.brier, label=label, linewidth=1.4)
                fail = rows.loc[~rows.supported, 'reason'].dropna().unique()
                first = rows.iloc[0]
                summaries.append(dict(family_label=FAMILY[family], arm=arm, specification=spec, n=first['n'],
                    percentile_10=first.percentile_10, percentile_90=first.percentile_90,
                    time_start=rows.time.iloc[0], time_end=rows.time.iloc[-1], ibs=first.ibs, failure='; '.join(fail)))
            ax.set(title=f'{group} · checkpoint {day}', xlabel='Residual days after checkpoint', ylabel='IPCW Brier score')
            ax.set_ylim(bottom=0); ax.grid(alpha=.2); ax.legend(fontsize=7, ncol=2)
            chunks.append(f'<details {"open" if group == "ALL" else ""}><summary>{group} · curve and IBS</summary>' +
                          plot_image(fig, f'{group} Brier curves at checkpoint {day}', f'percentile-brier-{day}-{group}') +
                          table(pd.DataFrame(summaries), columns) + '</details>')
    return ''.join(chunks) + '</section>'
