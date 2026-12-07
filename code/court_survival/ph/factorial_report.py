"""Explicit linear/spline by constant/time-varying prediction comparison."""
import html
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..runtime import ROOT,sha256,write_json
from .linear_time_varying import OUT,producers

REQUESTED = ('saved_cox','form_spline','linear_time_varying','time_varying')
FACTORIAL = ('form_linear','form_spline','linear_time_varying','time_varying')
LABELS = dict(saved_cox='Original Coxnet',form_linear='Ordinary linear ridge control',
              form_spline='Spline-only Cox',linear_time_varying='Time-varying only (linear)',
              time_varying='Splines + time variation')
COLORS = dict(zip(REQUESTED,('#6852a3','#167e9b','#c66a16','#29816b')))


def _table(comparison,models):
    data=comparison.loc[comparison.formulation.isin(models)].copy()
    data['order']=data.formulation.map(dict(zip(models,range(len(models)))))
    data=data.sort_values(['day','order'])
    data['Model']=data.formulation.map(LABELS)
    return data.rename(columns=dict(day='Checkpoint',ibs='IBS',harrell_c='Harrell C',uno_c='Uno C',auc='AUC at 90 days',n='Cases'))[
        ['Checkpoint','Model','IBS','Harrell C','Uno C','AUC at 90 days','Cases']]


def render_comparison(results,directory):
    directory.mkdir(parents=True,exist_ok=True)
    comparison,contrasts=results['comparison'],results['contrasts']
    fig,axes=plt.subplots(1,3,figsize=(18,5.4))
    for model in REQUESTED:
        rows=comparison.loc[comparison.formulation.eq(model)].sort_values('day')
        axes[0].plot(rows.day,rows.ibs,'o-',color=COLORS[model],label=LABELS[model])
        axes[2].plot(rows.day,rows.auc,'o-',color=COLORS[model],label=LABELS[model])
    axes[0].set(title='Held-out 90-day IBS (lower is better)',ylabel='Integrated Brier score')
    axes[2].set(title='90-day AUC (higher is better)',ylabel='Cumulative/dynamic AUC')
    for kind,color,label,shift in (('time_in_linear','#c66a16','Add time effects to linear Cox',-1.),
                                    ('extension','#29816b','Add time effects to spline Cox',1.)):
        rows=contrasts.loc[contrasts.kind.eq(kind)].copy()
        if rows.empty:
            continue
        if kind=='extension':
            rows=rows.loc[rows.left.eq('ordinary / process') & rows.right.eq('time_varying / process')]
        rows=rows.sort_values('day')
        x=rows.day.to_numpy(float)+shift
        axes[1].plot(x,rows.delta_ibs,'o-',color=color,label=label)
        supported=rows.supported.eq(True) & np.isfinite(rows.lower) & np.isfinite(rows.upper)
        axes[1].vlines(x[supported],rows.loc[supported,'lower'],rows.loc[supported,'upper'],color=color,lw=1.6)
    axes[1].axhline(0,color='gray',ls='--',lw=1)
    axes[1].set(title='Gain from time-varying effects',ylabel='IBS(constant) − IBS(time-varying)')
    for ax in axes:
        ax.set_xticks([15,30,45,60])
        ax.set_xlabel('Filing checkpoint (days)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7,loc='best')
    fig.suptitle('Context + process · identical held-out cases within each checkpoint\nPositive IBS gains favour time variation; 95% paired court intervals; exploratory internal comparison',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.88))
    path=directory/'comparison.png'
    fig.savefig(path,dpi=135,bbox_inches='tight')
    plt.close(fig)
    return dict(figure=path,requested=_table(comparison,REQUESTED),factorial=_table(comparison,FACTORIAL))


def display_comparison(results):
    from IPython.display import HTML,Image,display
    receipt=results['receipt']
    if receipt['bindings']['producer_sha256']!=producers():
        raise ValueError('Linear-TV producers changed')
    for name,digest in receipt['artifacts'].items():
        if sha256(OUT/name)!=digest:
            raise ValueError('Four-way comparison artifact changed')
    rendered=render_comparison(results,OUT/'figures')
    display(HTML('<h3>Original Coxnet, splines, time variation, and their combination</h3>'
                 '<p>Matched held-out context-plus-process cases; exact residual days 1–90. '
                 'IBS is the validation tuning criterion (lower is better); Harrell/Uno concordance and day-90 AUC are supporting discrimination measures (higher is better). '
                 'Coxnet is a native benchmark. The expandable linear-ridge control gives the ordinary corner of the same-backend shape-by-time comparison.</p>'))
    display(HTML(rendered['requested'].to_html(index=False,float_format=lambda x:f'{x:.4f}',escape=True)))
    display(Image(filename=str(rendered['figure'])))
    display(HTML('<p>The new linear time-varying arm chooses its own ridge penalty on validation IBS, then refits on development before test scoring. '
                 'Its baseline encoding has no splines; ledger values retain the existing log1p transform. '
                 'Time interactions use the same checkpoint history/joint hearing directions and residual cuts at 30/60 as the spline time-varying comparator. '
                 'Every candidate/refit failure is retained. A grid-edge penalty is only best among tested settings. '
                 'Intervals condition on fitted models, and cross-checkpoint populations differ. These prediction metrics do not establish that all remaining time variation has been treated.</p>'))
    tables=[('Same-backend linear/spline × constant/time-varying controls',rendered['factorial']),
            ('Paired IBS contrasts: read the stated difference direction',results['contrasts']),
            ('Linear time-varying selected settings',results['scores']),
            ('Linear time-varying candidates and failures',results['candidates'])]
    for title,table in tables:
        display(HTML('<details><summary>'+html.escape(title)+'</summary>'+table.to_html(index=False,escape=True)+'</details>'))
    # Presentation metadata does not alter scientific fit or comparison bindings.
    path=OUT/'receipt.json'
    current=json.loads(path.read_text('utf8'))
    current['presentation']=dict(producer_sha256=sha256(ROOT/'code/court_survival/ph/factorial_report.py'),
                                figures={str(rendered['figure'].relative_to(OUT)):sha256(rendered['figure'])})
    write_json(path,current)
    receipt['presentation']=current['presentation']
