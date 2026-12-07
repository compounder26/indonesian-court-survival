"""Compact notebook displays and one standalone exploratory parametric report."""
import base64
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from IPython.display import display, HTML, Image
from ..runtime import sha256
from .analysis import OUT, load_task

COLORS = dict(exponential='#64748b', weibull='#2563eb', loglogistic='#db2777',
    lognormal='#7c3aed', gamma='#059669', generalized_gamma='#d97706', gompertz='#0891b2')
LABELS = {name:name.replace('_', ' ').title() for name in COLORS}


def loglogistic_scores(results):
    """All fixed-family AFT winners, including slots won by another family."""
    frame = results['scores']
    return frame.loc[frame.family.eq('loglogistic') & frame.structure.eq('aft')].sort_values(
        ['day', 'arm', 'window'], kind='stable').copy()


def tuning_html(results, *, loglogistic_only=False):
    options = results['receipt']['settings']
    candidates = results['candidates']
    selected = loglogistic_scores(results) if loglogistic_only else results['scores']
    if loglogistic_only:
        candidates = candidates.loc[candidates.family.eq('loglogistic') & candidates.structure.eq('aft')]
    parts = ['<p>Training fits → validation IBS selects α independently for each window → '
             'train + validation refit → matched test evaluation. This is a grid search using '
             'the frozen validation partition. Shape and scale are likelihood-estimated parameters.</p>',
             '<p>Ridge α grid: '+html.escape(str(options['alphas']))+'; residual windows: '
             +html.escape(str(options['windows']))+'. All source predictors are retained.</p>',
             _table(selected.sort_values(['day','arm','window']), ['day','arm','window','family','structure',
                 'alpha','validation_ibs','validation_rank','status'])]
    for (day, arm), group in candidates.groupby(['day','arm'], sort=True):
        parts.append(f'<details><summary>Day {day} · {html.escape(arm)} · every grid score</summary>'
                     +_table(group.sort_values(['family','structure','window','alpha']),
                         ['family','structure','window','alpha','validation_ibs','status','reason','error'])+'</details>')
    return ''.join(parts)


def display_tuning_results(results, *, loglogistic_only=False):
    display(HTML(tuning_html(results, loglogistic_only=loglogistic_only)))


def distribution_html(results):
    frame = results['distributions']
    if frame.empty:
        return '<p>No marginal distribution diagnostics available.</p>'
    parts = ['<p>Training-only KS-type checks. Smaller D means a smaller KM–model discrepancy. '
             'The working-iid bootstrap p-value assumes independent cases and independent censoring; '
             'it is not court-cluster inference and does not select regression models. '
             'With 99 successful replicates the minimum attainable p-value is 0.010.</p>']
    for day, checkpoint in frame.groupby('day', sort=True):
        parts.append(f'<details open><summary>Checkpoint day {day}</summary>')
        for group in ('POOLED','PA','PN','MS'):
            selected = checkpoint.loc[checkpoint.group.eq(group)].copy()
            if selected.empty:
                continue
            selected['distribution'] = selected.family.map(LABELS)
            selected['bootstrap'] = selected.apply(lambda r:
                f'{int(r.ks_bootstrap_success)}/{int(r.ks_bootstrap_requested)}'
                if pd.notna(r.get('ks_bootstrap_success')) else 'unavailable', axis=1)
            selected['working-iid p'] = selected.apply(lambda r:
                f'{r.ks_p_working_iid:.3f}' if pd.notna(r.get('ks_p_working_iid'))
                and r.get('ks_supported') == True else 'unavailable', axis=1)
            selected = selected.sort_values('ks_distance', na_position='last') if 'ks_distance' in selected else selected
            table = _table(selected, ['distribution','n','events','censored','ks_distance','working-iid p',
                'ks_support_end','bootstrap','status','error'])
            if group == 'POOLED':
                parts.append('<h4>Pooled training cases</h4>'+table)
            else:
                parts.append(f'<details><summary>{group}</summary>'+table+'</details>')
        parts.append('</details>')
    return ''.join(parts)


def _ks_heatmap(results):
    frame = results['distributions']
    if frame.empty:
        return None
    matrix = frame.loc[frame.group.eq('POOLED')].pivot(index='family',columns='day',values='ks_distance')
    matrix = matrix.reindex(index=list(COLORS), columns=sorted(matrix.columns))
    fig, ax = plt.subplots(figsize=(9, 4.7))
    values = matrix.to_numpy(float)
    heat = ax.imshow(np.ma.masked_invalid(values), cmap='viridis_r', aspect='auto')
    for (i,j), value in np.ndenumerate(values):
        label = f'{value:.3f}' if np.isfinite(value) else '—'
        rgba = heat.to_rgba(value)
        color = 'black' if np.dot(rgba[:3],[.299,.587,.114]) > .52 else 'white'
        ax.text(j,i,label,ha='center',va='center',color=color)
    ax.set_xticks(range(len(matrix.columns)),[f'Day {v}' for v in matrix.columns])
    ax.set_yticks(range(len(matrix)),[LABELS[v] for v in matrix.index])
    ax.set(title='Pooled training KS distance · smaller means closer marginal fit', xlabel='Prediction checkpoint')
    fig.colorbar(heat, ax=ax, label='Maximum supported KM–model survival gap')
    fig.tight_layout()
    return _save(fig,'ks_distance')


def loglogistic_coefficients_html(results, encoders=None):
    frame = results['coefficients']
    frame = frame.loc[frame.family.eq('loglogistic') & frame.structure.eq('aft')]
    selected = loglogistic_scores(results).set_index(['day','arm','window'])
    parts = ['<p>Every fitted log-logistic AFT coefficient. Time ratio exp(β) > 1 means longer '
             'time to judgment for the displayed encoded contrast; these are descriptive conditional '
             'associations. No coefficient p-values or confidence intervals are estimated.</p>']
    for (day,arm,window), group in frame.groupby(['day','arm','window'],sort=True):
        encoder = (encoders or {}).get((day,arm))
        if encoders is None:
            task = load_task(OUT/f's{day}_{arm}'/'loglogistic_aft')
            encoder = task['encoder']
        def unit(name):
            if encoder is None:
                return 'See frozen encoder reference/scaling'
            if name.startswith('category__'):
                field, level = name.removeprefix('category__').split('=',1)
                return f'{level} versus {encoder.category_rules_[field]["reference"]}'
            if name.startswith('missing__'):
                return 'One fitting SD of the missingness indicator (raw 0→1 contrast spans 1/SD encoded units)'
            field = name.removeprefix('numeric__')
            return 'One fitting SD of '+('log1p('+field+')' if field in ('all_ledger_income_idr_to_date','all_ledger_outflow_idr_to_date') else field)
        baseline = group.loc[group.feature.str.startswith('baseline__')].copy()
        slopes = group.loc[~group.feature.str.startswith('baseline__')].copy()
        slopes['Time ratio'] = np.exp(slopes.coefficient)
        slopes['Unit / reference'] = slopes.feature.map(unit)
        alpha = selected.loc[(day,arm,window),'alpha']
        parts.append(f'<details><summary>Day {day} · {html.escape(arm)} · IBS 1–{window} · α={alpha:g} · '
                     f'{len(slopes)} coefficients</summary>'+_table(slopes,['feature','coefficient','Time ratio','Unit / reference']))
        baseline['Fitted scale / shape'] = np.exp(baseline.coefficient)
        parts.append('<details><summary>Baseline parameters</summary>'+_table(baseline,
                     ['feature','coefficient','Fitted scale / shape'])+'</details></details>')
    return ''.join(parts)


def display_catalog():
    rows = [dict(baseline=LABELS[name], structures='PH and AFT',
        interpretation='equivalent unpenalized PH/AFT family' if name in ('exponential', 'weibull')
        else 'PH specifies baseline family; AFT rescales event time') for name in COLORS]
    display(pd.DataFrame(rows))


def _table(frame, columns=None):
    if frame.empty:
        return '<p>No applicable records.</p>'
    frame = frame[[name for name in columns if name in frame]] if columns else frame
    return '<div class="table-wrap">'+frame.to_html(index=False, escape=True,
        float_format=lambda value:f'{value:.6f}', na_rep='unavailable', border=0)+'</div>'


def _save(fig, name):
    directory = OUT/'figures'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/(name+'.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def _absolute(results):
    selected, benchmarks = results['selection'], results['benchmarks']
    windows = sorted(set(selected.window) | set(benchmarks.window)) if len(selected) or len(benchmarks) else []
    fig, axes = plt.subplots(max(1, len(windows)), 1, figsize=(12, max(3, 2.8*len(windows))), squeeze=False)
    keys = sorted({(int(r.day), r.arm) for frame in (selected,benchmarks) for r in frame.itertuples()})
    positions = {key:j for j,key in enumerate(keys)}
    for ax, window in zip(axes[:, 0], windows):
        for family, marker, color in [('parametric', 'o', '#111827'), ('cox', 's', '#2563eb'),
                                       ('rsf', '^', '#059669'), ('km', 'x', '#d97706')]:
            frame = selected if family == 'parametric' else benchmarks.loc[benchmarks.family.eq(family)]
            frame = frame.loc[frame.window.eq(window)].sort_values(['day','arm'],kind='stable')
            ax.plot([positions[(int(r.day),r.arm)] for r in frame.itertuples()], frame.test_ibs,
                    marker=marker, color=color, alpha=.85, label=family, linewidth=1)
        ax.set(title=f'Residual days 1–{window}: matched held-out IBS (lower is better)', ylabel='IBS')
        ax.set_xticks(range(len(keys)), [f'Day {d}\n{a}' for d,a in keys], fontsize=8)
        ax.grid(axis='y', alpha=.2)
    axes[0, 0].legend(ncol=4, loc='upper right', fontsize=8)
    fig.tight_layout()
    return _save(fig, 'prediction_comparison')


def _families(results):
    frame = results['scores']
    primary = 90 if 90 in frame.window.unique() else int(frame.window.max())
    keys = sorted({(int(r.day), r.arm) for r in frame.itertuples()})
    fig, axes = plt.subplots(3, 3, figsize=(17, 13), squeeze=False)
    for ax, (day, arm) in zip(axes.ravel(), keys):
        group = frame.loc[frame.day.eq(day) & frame.arm.eq(arm) & frame.window.eq(primary)].copy()
        group = group.sort_values('validation_ibs', na_position='last')
        y = np.arange(len(group))
        ax.scatter(group.validation_ibs, y, label='validation', s=25, color='#2563eb')
        ax.scatter(group.test_ibs, y, label='test', marker='x', s=25, color='#d97706')
        ax.set_yticks(y, [f'{r.family} {r.structure.upper()}' for r in group.itertuples()], fontsize=7)
        ax.invert_yaxis()
        ax.set(title=f'Day {day} / {arm}', xlabel=f'IBS, 1–{primary}')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        ax.grid(axis='x', alpha=.2)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Parametric fits ordered by validation IBS; test scores do not select models', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, .97])
    return _save(fig, 'family_comparison')


def _distribution_curves(results, day):
    tasks = results['receipt'].get('diagnostics', [])
    if not tasks:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, group in zip(axes.ravel(), ('POOLED', 'PA', 'PN', 'MS')):
        km_drawn = False
        for task in tasks:
            if task['day'] != day or task['group'] != group:
                continue
            # Paths originate in a verified receipt, never arbitrary notebook input.
            from ..runtime import ROOT
            result = load_task(ROOT/task['directory'])
            curve = result['curve']
            if not curve:
                continue
            time = np.asarray(curve['time'])
            keep = time <= 180
            if not km_drawn:
                ax.step(np.r_[0.,time[keep]], np.r_[1.,np.asarray(curve['km'])[keep]], where='post',
                        color='black', linewidth=2, label='Kaplan–Meier')
                km_drawn = True
            ax.plot(time[keep], np.asarray(curve['fitted'])[keep], color=COLORS[task['family']],
                    linewidth=1.3, label=LABELS[task['family']])
        ax.set(title=group, xlabel='Residual days', ylabel='Probability still unresolved', ylim=(-.02, 1.02))
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=7, ncol=2)
    fig.suptitle(f'Training-only marginal distribution fits, checkpoint day {day}')
    fig.tight_layout()
    return _save(fig, f'distributions_day{day}')


def _contrasts(results):
    frame = results['contrasts']
    if frame.empty:
        return None
    frame = frame.loc[frame.comparison.str.endswith('_minus_parametric')].copy()
    keys = sorted({(int(r.day),r.arm) for r in frame.itertuples()})
    positions = {key:j for j,key in enumerate(keys)}
    fig, ax = plt.subplots(figsize=(12, 5))
    for offset, family, color in [(-.18,'cox','#2563eb'),(0,'rsf','#059669'),(.18,'km','#d97706')]:
        group = frame.loc[frame.comparison.eq(family+'_minus_parametric')]
        x = np.array([positions[(int(r.day),r.arm)] for r in group.itertuples()])+offset
        values = group.delta_ibs.to_numpy(float)
        ax.scatter(x, values, s=23, label=family, color=color)
        for position, row in zip(x,group.itertuples()):
            if np.isfinite(row.lower) and np.isfinite(row.upper):
                ax.vlines(position,row.lower,row.upper,color=color,linewidth=1.4)
    ax.axhline(0,color='#64748b',linewidth=.8)
    ax.set_xticks(range(len(keys)), [f'Day {day}\n{arm}' for day,arm in keys], fontsize=8)
    ax.set(ylabel='IBS(reference) − IBS(selected parametric)',
        title='90-day paired court intervals; positive differences favor the parametric winner')
    ax.legend(ncol=3,fontsize=8)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    return _save(fig, 'paired_comparison')


def _calibration(results):
    if results['calibration'].empty:
        return None
    keys = ['day','arm','window','family','structure']
    frame = results['calibration'].merge(results['selection'][keys], on=keys, how='inner')
    primary = 90 if 90 in frame.window.unique() else int(frame.window.max())
    checkpoint = 30 if 30 in frame.day.unique() else int(frame.day.min())
    frame = frame.loc[frame.day.eq(checkpoint) & frame.window.eq(primary)]
    times = sorted(frame.time.unique())
    fig, axes = plt.subplots(1,len(times),figsize=(5*len(times),4),squeeze=False)
    for ax, t in zip(axes[0],times):
        for arm,color in [('context','#2563eb'),('process','#059669')]:
            group = frame.loc[frame.arm.eq(arm) & frame.time.eq(t)]
            group = group.loc[np.isfinite(group.observed_km_risk)]
            ax.plot(group.predicted_risk,group.observed_km_risk,'o-',label=arm,color=color)
            ax.vlines(group.predicted_risk,group.lower,group.upper,color=color,alpha=.5)
        ax.plot([0,1],[0,1],'--',color='#64748b',linewidth=.8)
        ax.set(title=f'Day {checkpoint}, judgment by residual day {int(t)}',
            xlabel='Predicted probability',ylabel='Observed within-bin KM probability',xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.tight_layout()
    return _save(fig, 'calibration')


def make_figures(results):
    paths = [_absolute(results), _families(results), _contrasts(results), _calibration(results)]
    paths.append(_ks_heatmap(results))
    for day in (0, 30):
        paths.append(_distribution_curves(results, day))
    return [path for path in paths if path is not None]


def build_report(results):
    OUT.mkdir(parents=True, exist_ok=True)
    figures = make_figures(results)
    selected = results['selection'].sort_values(['day','arm','window'],kind='stable')
    sections = [
        '<h1>Parametric survival comparison</h1>',
        '<p>Exploratory retained-cohort analysis after earlier test results were examined. '
        'Training and validation choose models; held-out scores describe internal performance.</p>',
        '<p>Seven baseline families, PH and AFT effects, five checkpoints and four residual-time windows. '
        'PH versions describe the baseline family; their conditional distributions generally change family. '
        'Exponential and Weibull PH/AFT are equivalent model classes before regularization. '
        'Ridge penalties act on their different coefficient scales and can yield different fitted predictions.</p>',
        '<p>KS calibration is a working independent-case bootstrap with censoring, re-estimated parameters '
        'and nearest-day rounding. Its p-values are not court-cluster-valid inference and do not choose '
        'regression models. Univariate AIC/BIC use ordinary MLE. Penalized regression criteria use nominal '
        'parameter counts and are descriptive. Cox partial likelihood AIC is never compared with full-likelihood AIC.</p>',
        '<h2>Validation-selected parametric winners</h2>',
        _table(selected, ['day','arm','window','family','structure','alpha','validation_ibs','test_ibs','n','boundary_parameters'])]
    for path in figures:
        sections.append('<figure><img alt="'+html.escape(path.stem.replace('_',' '))+'" src="data:image/png;base64,'
                        +base64.b64encode(path.read_bytes()).decode()+'"></figure>')
    if len(results['distributions']):
        sections.append('<h2>Censoring-aware KS tests for every distribution</h2>'+distribution_html(results))
    if 'alphas' in results['receipt'].get('settings',{}):
        sections.append('<h2>Hyperparameter grid and validation selection</h2>'+tuning_html(results))
    if len(results['coefficients']):
        sections.append('<h2>Every fitted log-logistic AFT coefficient</h2>'+loglogistic_coefficients_html(results))
    for title, name in [('All fitted model comparisons','scores'), ('Saved primary benchmarks','benchmarks'),
        ('Paired court contrasts','contrasts'), ('Training-only marginal distribution checks','distributions'),
        ('Every tuning candidate, including failures','candidates'), ('Additional numerical failures','failures')]:
        sections.append(f'<details><summary>{title}</summary>'+_table(results[name])+'</details>')
    sections.append('<p>Machine-readable evidence: '+ ' · '.join(
        f'<a href="{name}.csv">{name}</a>' for name in ('scores','candidates','failures','distributions','selection',
            'benchmarks','contrasts','daily','calibration','coefficients'))+'</p>')
    sections.append('<details><summary>Settings and provenance</summary><pre>'+html.escape(json.dumps(
        dict(receipt=results['receipt'],report_producer_sha256=sha256(Path(__file__))),indent=2))+'</pre></details>')
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Parametric survival comparison</title><style>'
    document += 'body{font:15px/1.65 system-ui,sans-serif;color:#172033;max-width:1320px;margin:36px auto;padding:0 24px} '
    document += 'h1,h2{line-height:1.25} img{width:100%;height:auto} figure{margin:24px 0} .table-wrap{overflow:auto;max-height:650px} '
    document += 'table{border-collapse:collapse;white-space:nowrap;font-size:12px} th,td{padding:6px 10px;border-bottom:1px solid #dde3ec} '
    document += 'th{position:sticky;top:0;background:#edf2f7;text-align:left} details{margin:20px 0;padding:12px;border:1px solid #dbe2ea} '
    document += 'summary{cursor:pointer;font-weight:650} pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}</style></head><body>'
    path = OUT/'report.html'
    path.write_text(document+''.join(sections)+'</body></html>',encoding='utf8')
    return path


def display_overview(results):
    display(results['selection'].sort_values(['day','arm','window'],kind='stable')[[c for c in
        ('day','arm','window','family','structure','alpha','validation_ibs','test_ibs','n') if c in results['selection']]])
    for name in ('prediction_comparison','family_comparison'):
        path = OUT/'figures'/f'{name}.png'
        if path.is_file():
            display(Image(filename=str(path)))


def display_distribution_results(results):
    path = OUT/'figures/ks_distance.png'
    if path.is_file():
        display(Image(filename=str(path)))
    for day in (0,30):
        path = OUT/'figures'/f'distributions_day{day}.png'
        if path.is_file():
            display(Image(filename=str(path)))
    display(HTML(distribution_html(results)))


def display_validation_results(results):
    for name in ('paired_comparison','calibration'):
        path = OUT/'figures'/f'{name}.png'
        if path.is_file():
            display(Image(filename=str(path)))
    display(HTML(_table(results['contrasts'])))


def display_fit_details(results):
    for name in ('scores','candidates','failures'):
        display(HTML(f'<details><summary>{name}</summary>'+_table(results[name])+'</details>'))
    display(HTML('<p>All fitted coefficients and settings are retained in the linked report and CSV evidence.</p>'))
