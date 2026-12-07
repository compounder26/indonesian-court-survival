"""Read-only fixed-family log-logistic comparison with the primary estimators.

Fitting remains in runner.py. One cache binds these additional matched scores
to verified fits, checkpoint rows, settings and evaluation producers.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sksurv.metrics import cumulative_dynamic_auc, concordance_index_ipcw
from sksurv.exceptions import NoComparablePairException
from ..runtime import ROOT, sha256, write_json
from ..pooled.metrics import brier_curve, survival_target, _calibration
from ..pooled.followup import _harrell
from ..pooled.utils import signature, _json_safe
from .analysis import OUT, frame_digest, load_task
from .models import predict

FAMILIES = {'cox':('Coxnet','#2563eb'), 'rsf':('Survival forest','#059669'),
            'loglogistic':('Log-logistic AFT','#db2777'), 'km':('KM','#d97706')}


def checked_loglogistic_predictions(task, frame, window, times):
    # Original bundle digests use all checkpoint columns, not just outcomes.
    if task['row_identity']['test_evaluation'] != frame_digest(frame):
        raise ValueError('Saved log-logistic test row identity differs from the matched checkpoint')
    return predict(task['models'][window],task['encoder'].transform(frame),times)


def score_matrix(frame, probability, times, cfg, *, horizons, window=None, daily_auc=False):
    window = int(times[-1]) if window is None else window
    curve = brier_curve(frame,frame,probability,times,cfg)
    selected = curve.loc[curve.time.le(window)]
    valid = bool(len(selected) == window and selected.supported.all())
    y = survival_target(frame)
    risk = 1-probability[:,window-1]
    row = dict(n=len(frame),ibs_start=1,ibs_end=window,supported_ibs=valid,
        test_ibs=float(np.trapezoid(selected.brier,selected.time)/(window-1)) if valid else np.nan,
        brier=float(curve.loc[curve.time.eq(window),'brier'].iloc[0]),
        auc=np.nan,uno_c=np.nan,harrell_c=_harrell(frame,risk,tau=window),
        reason=';'.join(selected.loc[~selected.supported,'reason'].unique()))
    curve['auc'] = np.nan
    errors = []
    for h in (times.astype(int) if daily_auc else [window]):
        if not bool(curve.loc[curve.time.eq(h),'supported'].iloc[0]):
            continue
        try:
            target = y.copy()
            target['event'][target['time']>h] = False
            auc = float(cumulative_dynamic_auc(y,target,1-probability[:,h-1],[h])[0][0])
            curve.loc[curve.time.eq(h),'auc'] = auc
            if h == window:
                row['auc'] = auc
        except (ValueError,ZeroDivisionError,NoComparablePairException) as exc:
            errors.append(f'AUC day {h}: {exc}')
    if bool(curve.loc[curve.time.eq(window),'supported'].iloc[0]):
        try:
            row['uno_c'] = float(concordance_index_ipcw(y,y,risk,tau=window)[0])
        except (ValueError,ZeroDivisionError,NoComparablePairException) as exc:
            errors.append(f'Uno C: {exc}')
    row['metric_errors'] = '; '.join(errors)
    calibration = pd.concat([_calibration(y,1-probability[:,h-1],h)
        for h in horizons if h in times],ignore_index=True)
    return row,curve,calibration


def evaluate_loglogistic(results, target):
    from ..pooled.training import fitted_config,select_cohort
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from ..pooled.windows import load_curves
    from ..pooled.comparisons import paired_curve_bootstrap
    from .report import loglogistic_scores
    cfg = fitted_config()
    options = results['receipt']['settings']
    if target['windows'] != options['windows']:
        raise ValueError('Primary and parametric windows must match')
    cfg = dict(cfg,resources=dict(cfg.get('resources',{}),bootstrap_replicates=options['bootstrap_replicates']))
    producers = {name:sha256(ROOT/'code/court_survival'/name) for name in
        ('parametric/evaluation.py','parametric/models.py','pooled/metrics.py','pooled/comparisons.py',
         'pooled/followup.py','pooled/windows.py','pooled/dataset.py')}
    binding = dict(parametric_receipt_sha256=sha256(OUT/'receipt.json'),
        primary_receipt_sha256=sha256(ROOT/'outputs/expanded_pooled/receipt.json'),
        target=target,producers=producers)
    current = signature(binding)
    path = OUT/'loglogistic_evaluation.json'
    if path.exists():
        saved = json.loads(path.read_text('utf8'))
        if saved.get('signature') == current and saved.get('data_sha256') == signature(saved['tables']):
            return {name:pd.DataFrame(value) for name,value in saved['tables'].items()}
    rows,_ = load_checkpoint_rows(cfg)
    windows = target['windows']
    times = np.arange(1,max(windows)+1,dtype=float)
    scores,daily,calibration,contrasts,bands = [],[],[],[],[]
    for day in (0,15,30,45,60):
        frames = pooled_frames(select_cohort(rows,'complete_case',day,cfg),day,cfg)
        frame = frames['test_evaluation']
        ll = {arm:load_task(OUT/f's{day}_{arm}'/'loglogistic_aft')
              for arm in (('context',) if day==0 else ('context','process'))}
        for window in windows:
            vectors = {}
            for arm,task in ll.items():
                for family in FAMILIES:
                    if family == 'loglogistic':
                        probability = checked_loglogistic_predictions(task,frame,window,times)
                    else:
                        key = ('complete_case',day,'full',family,'context' if family=='km' else arm,0 if family=='km' else window)
                        probability = load_curves(key,frames['test'],frame,times)
                    meta = dict(day=day,arm=arm,window=window,family=family)
                    row,curve,cal = score_matrix(frame,probability,times,cfg,horizons=target['report_horizons'],
                        window=window,daily_auc=window==target['diagnostic_window'])
                    if family == 'loglogistic':
                        saved_score = loglogistic_scores(results).query('day == @day and arm == @arm and window == @window').iloc[0]
                        np.testing.assert_allclose(row['test_ibs'],saved_score.test_ibs,rtol=1e-10,atol=1e-12,equal_nan=True)
                        row.update(alpha=saved_score.alpha,validation_ibs=saved_score.validation_ibs)
                    scores.append(dict(meta,**row))
                    if window == target['diagnostic_window']:
                        daily.append(curve.assign(**meta))
                    calibration.append(cal.assign(**meta))
                    vectors[(family,arm)] = probability
            if day:
                for family in ('cox','rsf','loglogistic'):
                    paired = paired_curve_bootstrap(frame,vectors[(family,'context')][:,:window],
                        vectors[(family,'process')][:,:window],times[:window],cfg,window=window)
                    meta = dict(day=day,window=window,family=family)
                    contrasts.append(dict(meta,**paired['summary']))
                    if window == target['diagnostic_window']:
                        bands.append(paired['daily'].assign(**meta))
            print(f'Matched log-logistic comparison: day {day}, IBS 1–{window}',flush=True)
            del vectors
    tables = dict(scores=pd.DataFrame(scores),daily=pd.concat(daily,ignore_index=True),
        calibration=pd.concat(calibration,ignore_index=True),contrasts=pd.DataFrame(contrasts),
        bands=pd.concat(bands,ignore_index=True))
    serialized = _json_safe({name:frame.to_dict('records') for name,frame in tables.items()})
    write_json(path,dict(status='complete',signature=current,binding=binding,tables=serialized,
        data_sha256=signature(serialized),scope='fixed log-logistic AFT; no fitting or family selection; matched held-out evaluation',
        uncertainty='paired whole-court bootstrap; frozen fits; evaluation G re-estimated; pointwise 95% intervals'))
    return tables


def _figure(fig,name):
    from .report import _save
    import base64
    path = _save(fig,'loglogistic_'+name)
    return '<figure><img alt="'+name.replace('_',' ')+'" style="max-width:100%" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"></figure>'


def comparison_html(tables,target):
    from .report import _table
    frame = tables['scores']
    parts = ['<h3>Log-logistic AFT alongside the primary estimators</h3><p>Fixed log-logistic AFT '
        'models, separately tuned for each window. All curves use the same retained held-out cases, '
        'times and evaluation censoring distribution. This exploratory addition follows examination '
        'of earlier performance; it does not change the primary estimators.</p>']
    for window in target['windows']:
        fig,axes = plt.subplots(1,2,figsize=(12,3.7),squeeze=False)
        group = frame.loc[frame.window.eq(window)]
        for ax,arm in zip(axes[0],('context','process')):
            for family,(label,color) in FAMILIES.items():
                selected = group.loc[group.arm.eq(arm)&group.family.eq(family)].sort_values('day')
                ax.plot(selected.day,selected.test_ibs,'o-',label=label,color=color,ms=4)
            ax.set(title=f'{arm} · residual days 1–{window}',xlabel='Checkpoint day',ylabel='IBS ↓',xticks=[0,15,30,45,60])
            ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8,ncol=2)
        fig.tight_layout()
        parts.append(_figure(fig,f'ibs_{window}'))
    fig,axes = plt.subplots(2,2,figsize=(12,8),squeeze=False)
    for ax,window in zip(axes.ravel(),target['windows']):
        for offset,family in zip((-.8,0,.8),('cox','rsf','loglogistic')):
            label,color = FAMILIES[family]
            group = tables['contrasts'].loc[lambda f:f.window.eq(window)&f.family.eq(family)].sort_values('day')
            ax.scatter(group.day+offset,group.delta_ibs,color=color,label=label,s=22)
            ax.vlines(group.day+offset,group.lower,group.upper,color=color)
        ax.axhline(0,color='gray',lw=.8)
        ax.set(title=f'Residual days 1–{window}',xlabel='Checkpoint day',ylabel='IBS(context) − IBS(process)',xticks=[15,30,45,60])
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    parts.append(_figure(fig,'information_value'))
    fig,axes = plt.subplots(2,2,figsize=(12,7),squeeze=False)
    for ax,day in zip(axes.ravel(),(15,30,45,60)):
        for family,(label,color) in FAMILIES.items():
            if family=='km':continue
            group = tables['bands'].loc[lambda f:f.day.eq(day)&f.family.eq(family)]
            ax.plot(group.time,group.difference,color=color,label=label,lw=1.3)
            ax.fill_between(group.time,group.lower,group.upper,color=color,alpha=.12)
        ax.axhline(0,color='gray',lw=.8)
        ax.set(title=f'Checkpoint day {day}',xlabel='Residual day',ylabel='Brier(context) − Brier(process)')
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'Daily information gains · models tuned on IBS 1–{target["diagnostic_window"]}')
    fig.tight_layout()
    parts.append(_figure(fig,'daily_brier'))
    parts.append('<details><summary>All matched IBS scores and paired court contrasts</summary>'+
        _table(frame,['day','arm','window','family','n','test_ibs','supported_ibs','reason'])+
        _table(tables['contrasts'])+'</details>')
    return ''.join(parts)


def discrimination_html(tables,target):
    from .report import _table
    fig,axes = plt.subplots(3,2,figsize=(12,10),sharex=True,sharey=True,squeeze=False)
    for ax,day in zip(axes.ravel(),(0,15,30,45,60)):
        for family,(label,color) in FAMILIES.items():
            for arm,style in (('context','--'),('process','-')):
                group = tables['daily'].loc[lambda f:f.day.eq(day)&f.family.eq(family)&f.arm.eq(arm)].sort_values('time')
                ax.plot(group.time,group.auc,color=color,ls=style,lw=1.2,label=f'{label} · {arm}')
        ax.axhline(.5,color='gray',lw=.8,ls=':')
        ax.set(title=f'Checkpoint day {day}',xlabel='Residual day',ylabel='Cumulative/dynamic AUC',ylim=(0,1))
        ax.grid(alpha=.15)
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].legend(*axes.ravel()[1].get_legend_handles_labels(),fontsize=8,loc='center')
    fig.suptitle(f'Matched discrimination · models tuned on IBS 1–{target["diagnostic_window"]}')
    fig.tight_layout()
    return '<h3>Matched discrimination including log-logistic AFT</h3>'+_figure(fig,'discrimination')+(
        '<p>Endpoint AUC ranks by 1−S(h). Harrell and Uno C use the same endpoint risk and '
        'earlier events strictly before h. Secondary metric failures do not invalidate supported IBS.</p>'
        '<details><summary>All matched endpoint metrics</summary>')+_table(tables['scores'],
        ['day','arm','window','family','n','test_ibs','auc','harrell_c','uno_c','metric_errors'])+'</details>'


def calibration_html(tables,target):
    frame = tables['calibration']
    parts = ['<h3>Matched calibration including log-logistic AFT</h3><p>Five tied-risk bins; '
             'observed judgment probability uses within-bin KM with pointwise log-log 95% intervals.</p>']
    for day in (0,15,30,45,60):
        parts.append(f'<details'+(' open' if day==target['calibration_checkpoint'] else '')+f'><summary>Checkpoint day {day}</summary>')
        for window in target['windows']:
            fig,axes = plt.subplots(4,len(target['report_horizons']),figsize=(12,10),sharex=True,sharey=True,squeeze=False)
            for row,(family,(label,_)) in enumerate(FAMILIES.items()):
                for ax,h in zip(axes[row],target['report_horizons']):
                    group = frame.loc[frame.day.eq(day)&frame.window.eq(window)&frame.family.eq(family)&frame.time.eq(h)&frame.supported]
                    ax.plot([0,1],[0,1],'--',color='gray',lw=.8)
                    for arm,color in (('context','#2563eb'),('process','#059669')):
                        part = group.loc[group.arm.eq(arm)].sort_values('predicted_risk')
                        ax.plot(part.predicted_risk,part.observed_km_risk,'o-',ms=3,color=color,label=arm)
                        ax.vlines(part.predicted_risk,part.lower,part.upper,color=color,alpha=.6)
                    ax.set(title=f'{label} · day {h}',xlim=(0,1),ylim=(0,1))
                    ax.grid(alpha=.1)
            axes[0,0].legend(fontsize=7)
            fig.supxlabel('Predicted judgment probability');fig.supylabel('Observed KM judgment probability')
            fig.tight_layout()
            parts.append('<details'+(' open' if window==target['diagnostic_window'] else '')+
                f'><summary>Tuned on IBS 1–{window}</summary>'+_figure(fig,f'calibration_day{day}_window{window}')+'</details>')
        parts.append('</details>')
    return ''.join(parts)


def notebook_loglogistic(results,target):
    """One callable for notebook 02, without changing its fitting interfaces."""
    from IPython.display import HTML
    from ..presentation.analysis import STYLE
    tables = evaluate_loglogistic(results,target)
    return {key:HTML(STYLE+'<div class="pooled-notebook">'+value+'</div>') for key,value in dict(
        comparison=comparison_html(tables,target),metrics=discrimination_html(tables,target),
        calibration=calibration_html(tables,target)).items()}
