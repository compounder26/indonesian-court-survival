"""Conditional source-predictor time-interaction diagnostics of saved Coxnet fits.

Unpenalized auxiliary Breslow calibration models jointly estimate constant
effects of numeric columns, supported small-factor contrasts, and one frozen
score direction per large categorical factor. Production fits are untouched.
Thus large-factor tests are directional, not exhaustive tests of every level.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

from ..runtime import ROOT, sha256, write_json
from ..pooled.diagnostics import _blocks
from ..pooled.encoding import rank_columns
from ..pooled.utils import _bh_adjust, signature
from .proportional_hazards import BOUNDS, WINDOWS, diagnostic_tasks, interval_support

HEARING_PAIR=('past_scheduled_hearing_day_count','past_scheduled_hearing_row_count')
JOINT_HEARING='hearing_activity_joint'


class BreslowDesign:
    """Small dense diagnostic design; exact tied risk sets and case scores."""
    def __init__(self, x, time, event, offset=None):
        self.x0 = np.asarray(x, float)
        self.time0, self.event0 = np.asarray(time, float), np.asarray(event, bool)
        self.order = np.argsort(-self.time0, kind='stable')
        self.x, self.time, self.event = self.x0[self.order], self.time0[self.order], self.event0[self.order]
        self.offset = np.zeros(len(x)) if offset is None else np.asarray(offset, float)[self.order]
        self.starts = np.r_[0, 1+np.flatnonzero(np.diff(self.time))]
        self.ends = np.r_[self.starts[1:], len(self.time)]
        self.group = np.repeat(np.arange(len(self.starts)), self.ends-self.starts)
        self.d = np.add.reduceat(self.event.astype(float), self.starts)
        self.total_x = self.x[self.event].sum(axis=0)

    def evaluate(self, beta, *, details=False):
        eta = self.offset + self.x @ beta
        shift = eta.max()
        w = np.exp(eta-shift)
        s0 = np.cumsum(w)[self.ends-1]
        if (s0 <= 0).any():
            raise ValueError('Numerical underflow in a diagnostic risk set')
        first = np.cumsum(np.add.reduceat(w[:, None]*self.x, self.starts, axis=0), axis=0)
        mean = first/s0[:, None]
        inc = self.d/s0
        a = np.cumsum(inc[::-1])[::-1]
        information = self.x.T @ (self.x*(w*a[self.group])[:, None]) - mean.T @ (mean*self.d[:, None])
        information = (information+information.T)/2
        score = self.total_x - self.d @ mean
        result = dict(loglike=float(eta[self.event].sum()-self.d @ (np.log(s0)+shift)),
                      score=score, information=information)
        if details:
            result.update(weight=w, increment=inc, mean=mean)
        return result

    def case_scores(self, result, g=None):
        g = np.ones(len(self.starts)) if g is None else np.asarray(g, float)
        a = np.cumsum((result['increment']*g)[::-1])[::-1]
        b = np.cumsum((result['increment'][:, None]*g[:, None]*result['mean'])[::-1], axis=0)[::-1]
        answer = self.event[:, None]*g[self.group, None]*(self.x-result['mean'][self.group])
        answer -= result['weight'][:, None]*(self.x*a[self.group, None]-b[self.group])
        original = np.empty_like(answer)
        original[self.order] = answer
        return original

    def fit(self, initial):
        # Exact concave partial likelihood: diagonally preconditioned Newton
        # steps avoid BFGS precision loss with correlated ledger predictors.
        beta=np.asarray(initial,float).copy()
        converged=False
        for iteration in range(150):
            r=self.evaluate(beta)
            scale=np.sqrt(np.diag(r['information']))
            correlation=r['information']/np.outer(scale,scale)
            step=linalg.solve(correlation,r['score']/scale,assume_a='pos')/scale
            decrement=float(r['score'] @ step)
            if decrement<1e-12 or np.max(np.abs(step))<1e-10:
                converged=True
                break
            # Let the likelihood, rather than negligible-risk extreme cases,
            # determine step length. A cap on max(X*step) can stall ledger fits.
            fraction=1.
            for backtrack in range(40):
                trial=beta+fraction*step
                try:
                    value=self.evaluate(trial)['loglike']
                except ValueError:
                    value=-np.inf
                tolerance=np.finfo(float).eps*max(1.,abs(r['loglike']))*20
                if value>=r['loglike']+1e-4*fraction*decrement-tolerance:
                    beta=trial
                    break
                fraction*=.5
            else:
                raise ValueError('Diagnostic Newton line search failed')
        r = self.evaluate(beta, details=True)
        chol = linalg.cho_factor(r['information'])
        inverse = linalg.cho_solve(chol, np.eye(self.x.shape[1]))
        step = inverse @ r['score']
        if not converged or not np.isfinite(beta).all() or np.max(np.abs(step)) > 1e-4:
            raise ValueError(f'Diagnostic calibration did not converge; step={np.max(np.abs(step))}; '
                             f'index={int(np.argmax(np.abs(step)))}; decrement={float(r["score"] @ step)}; '
                             f'iterations={iteration+1}; coefficients={beta.tolist()}')
        r.update(beta=beta, inverse=inverse, iterations=iteration+1,
                 max_newton_step=float(np.max(np.abs(step))), optimizer_success=converged)
        return r


def window_diagnostics(x, time, event, offset, initial, court, blocks, bounds):
    """Jointly varying effects; per-source Wald contrasts with court sandwich."""
    court, labels = pd.factorize(court, sort=True)
    clusters = len(labels)
    if clusters < 20:
        raise ValueError('At least 20 courts required')
    fits, influences = [], []
    for left,right in zip(bounds[:-1],bounds[1:]):
        active = time > left
        observed = event[active] & (time[active] <= right)
        design = BreslowDesign(x[active],np.minimum(time[active],right)-left,observed,offset[active])
        fitted = design.fit(initial)
        cluster_matrix = sparse.csr_matrix((np.ones(active.sum()),(court[active],np.arange(active.sum()))),
                                          shape=(clusters,active.sum()))
        scores = cluster_matrix @ design.case_scores(fitted)
        influence = scores @ fitted['inverse']
        covariance = influence.T @ influence*clusters/(clusters-1)
        fits.append(dict(start=int(left),end=int(right),cases=int(active.sum()),events=int(observed.sum()),
                         coefficients=fitted['beta'].tolist(),standard_errors=np.sqrt(np.diag(covariance)).tolist(),
                         max_newton_step=fitted['max_newton_step'],iterations=fitted['iterations']))
        influences.append(influence)
    result = []
    for field, positions in blocks.items():
        differences = [np.array(f['coefficients'])[positions]-np.array(fits[0]['coefficients'])[positions] for f in fits[1:]]
        score = np.concatenate(differences)
        psi = np.concatenate([a[:,positions]-influences[0][:,positions] for a in influences[1:]],axis=1)
        covariance = psi.T @ psi*clusters/(clusters-1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        tolerance = max(1., eigenvalues.max())*1e-10
        keep = eigenvalues > tolerance
        rank = int(keep.sum())
        if rank != len(score):
            result.append(dict(source_feature=field, status='unsupported cluster covariance',
                               nominal_df=len(score), covariance_rank=rank))
            continue
        statistic = float(np.sum((eigenvectors[:, keep].T @ score)**2/eigenvalues[keep]))
        result.append(dict(source_feature=field, status='estimable', statistic=statistic,
                           df=rank, p=float(stats.chi2.sf(statistic, rank))))
    return result,fits


def make_design(model, frame, bounds, courts):
    """Preserve frozen encoding; do not invent rare-level pooling or new X."""
    x = model['encoder'].transform(frame)
    beta = np.asarray(model['fit']['coefficients'])
    eta = np.asarray(x @ beta).ravel()
    time=frame.residual_days.to_numpy(float)
    event=frame.event.to_numpy(bool)
    names, columns, initial, metadata, omitted = [], [], [], [], []
    source_blocks=_blocks(model['names'])
    if all(field in source_blocks for field in HEARING_PAIR):
        # These overlapping measurements can have an unidentifiable difference
        # in a follow-up window. Preserve their saved combined contribution;
        # never assign its diagnostic finding to either member separately.
        positions=sum((source_blocks.pop(field) for field in HEARING_PAIR),[])
        source_blocks[JOINT_HEARING]=positions
    for field, positions in source_blocks.items():
        encoded = [model['names'][j] for j in positions]
        large = len(positions) > 8 or field==JOINT_HEARING
        candidates = [(field+'::fitted_category_score', np.asarray(x[:, positions] @ beta[positions]).ravel(),
                       1., 'fitted category-score direction')]
        if not large:
            candidates = [(name, x[:, j].toarray().ravel(), float(beta[j]),
                           'category contrast' if name.startswith('category__') else
                           'missingness indicator' if name.startswith('missing__') else 'numeric value')
                          for name, j in zip(encoded, positions)]
        for name, values, coefficient, kind in candidates:
            sd = values.std()
            reason = None
            if sd <= 1e-10:
                reason = 'constant in matched evaluation cases'
            if kind in ('category contrast', 'missingness indicator'):
                yes = values != 0
                for left,right in zip(bounds[:-1],bounds[1:]):
                    active=time>left
                    observed=event & active & (time<=right)
                    exposed=int((yes & active).sum())
                    exposed_events=int((yes & observed).sum())
                    control_events=int((~yes & observed).sum())
                    exposed_courts=int(pd.Series(courts).loc[yes & observed].nunique())
                    control_courts=int(pd.Series(courts).loc[~yes & observed].nunique())
                    if min(exposed, int(active.sum())-exposed)<100 or min(exposed_events,control_events)<30 or min(exposed_courts,control_courts)<20:
                        reason=f'sparse contrast in ({left},{right}]: requires 100 cases, 30 events and 20 event-bearing courts on each side'
                        break
            if reason:
                omitted.append(dict(source_feature=field, column=name, reason=reason))
                continue
            names.append(name)
            columns.append((values-values.mean())/sd)
            initial.append(coefficient*sd)
            metadata.append(dict(source_feature=field, column=name, kind=kind, sd=float(sd),
                                 original_encoded_columns=len(positions), original_coefficient=coefficient,
                                 joint_members=list(HEARING_PAIR) if field==JOINT_HEARING else []))
    if not columns:
        raise ValueError('No supported diagnostic columns')
    design = np.column_stack(columns)
    dropped=set()
    for left,right in zip(bounds[:-1],bounds[1:]):
        active=time>left
        centred=design[active]-design[active].mean(axis=0)
        _,constants,aliases=rank_columns(centred.T @ centred)
        dropped.update(constants+aliases)
    indices=[j for j in range(design.shape[1]) if j not in dropped]
    for j in dropped:
        omitted.append(dict(source_feature=metadata[j]['source_feature'], column=names[j],
                            reason='constant or exact alias in at least one follow-up window'))
    design = design[:, indices]
    initial = np.asarray(initial)[indices]
    metadata = [metadata[j] for j in indices]
    # Unsupported/aliased pieces keep their saved effect as an offset.
    offset = eta-design @ initial
    blocks = {}
    for j, item in enumerate(metadata):
        blocks.setdefault(item['source_feature'], []).append(j)
    return design, offset, initial, metadata, omitted, blocks


def diagnose_predictors(model, frame, bounds):
    courts = (frame.court_type.astype(str)+'|'+frame.court_name.astype(str)).reset_index(drop=True)
    frame = frame.reset_index(drop=True)
    time=frame.residual_days.to_numpy(float)
    event=frame.event.to_numpy(bool)
    support=interval_support(time,event,courts,bounds)
    detail=dict(horizon=int(bounds[-1]), supported_horizon=support['supported_horizon'],
                cases=len(frame), events=int((event & (time<=bounds[-1])).sum()),
                courts=int(courts.nunique()), support=support)
    if support['status'] != 'complete' or len(bounds) < 3:
        return dict(detail,status='unsupported',reason='Required follow-up intervals fail prespecified support gates',
                    calibration_columns=[],fits=[],tests=[],omitted_columns=[],hearing_pair_correlation=None)
    metadata,omitted=[],[]
    try:
        x,offset,initial,metadata,omitted,blocks=make_design(model,frame,bounds,courts)
        if not x.shape[1]:
            raise ValueError('No supported diagnostic columns after within-window alias checks')
        tests,fits=window_diagnostics(x,time,event,offset,initial,courts,blocks,bounds)
    except (ValueError,np.linalg.LinAlgError) as error:
        return dict(detail,status='unsupported',reason=f'Auxiliary diagnostic unavailable: {error}',
                    calibration_columns=metadata,fits=[],tests=[],omitted_columns=omitted,
                    hearing_pair_correlation=None)
    for test in tests:
        field = test['source_feature']
        idx = blocks[field]
        kinds = [metadata[j]['kind'] for j in idx]
        test.update(interpretation=('directional joint hearing-block check' if field==JOINT_HEARING else
                    'directional large-factor check') if 'fitted category-score direction' in kinds else 'supported encoded coefficient block',
                    diagnostic_columns=[metadata[j]['column'] for j in idx],
                    original_encoded_columns=metadata[idx[0]]['original_encoded_columns'],
                    partial_block=any(o['source_feature']==field for o in omitted))
        if len(idx) == 1:
            j = idx[0]
            test['beta_0_15']=fits[0]['coefficients'][j]
            test['beta_15_30']=fits[1]['coefficients'][j]
            test['hr_0_15']=float(np.exp(fits[0]['coefficients'][j]))
            test['hr_15_30']=float(np.exp(fits[1]['coefficients'][j]))
            test['window_effects']=[dict(start=f['start'],end=f['end'],beta=f['coefficients'][j],
                                         hr=float(np.exp(f['coefficients'][j]))) for f in fits]
    hearing_correlation=None
    if all(field in frame for field in HEARING_PAIR):
        hearing_correlation=float(frame[list(HEARING_PAIR)].corr().iloc[0,1])
    return dict(detail,status='estimable',calibration_columns=metadata,
                fits=fits, tests=tests, omitted_columns=omitted,hearing_pair_correlation=hearing_correlation)


def adjust_predictor_tests(models, windows=WINDOWS):
    """Separate BH families over every estimable model-by-source test."""
    for window in windows:
        tests=[t for m in models for t in m[window]['tests'] if t['status']=='estimable']
        for test,q in zip(tests,_bh_adjust([t['p'] for t in tests])):
            test['q']=float(q)


def saved_predictor_diagnostics(window=90):
    from joblib import load
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from ..pooled.training import OUT, fitted_config, select_cohort, directory_for, checked_receipt
    path = OUT/'proportional_hazards.json'
    receipt = json.loads(path.read_text('utf-8'))
    if receipt.get('status') != 'complete':
        raise ValueError('Complete overall PH receipt required')
    diagnostic_tasks([('complete_case',r['origin_days'],r['specification'],'cox',r['arm'])
                      for r in receipt['results']],window)
    if any(r.get('tuning_window_days') != window for r in receipt['results']):
        raise ValueError('Overall PH diagnostics for the requested explicit tuning window required')
    cfg = fitted_config()
    rows, _ = load_checkpoint_rows(cfg)
    digest = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    if digest != receipt['checkpoint_rows_sha256']:
        raise ValueError('Checkpoint rows changed since overall PH analysis')
    producers = {name:sha256(ROOT/'code/court_survival'/name) for name in (
        'presentation/predictor_ph.py','presentation/proportional_hazards.py','pooled/encoding.py','pooled/diagnostics.py',
        'pooled/checkpoints.py','pooled/cohort.py','pooled/dataset.py')}
    settings = dict(max_direct_factor_columns=8, min_binary_cases_each_side=100,
                    min_binary_events_each_side=30, min_event_courts_each_side=20,
                    tuning_window_days=int(window),primary_horizon=int(window),short_term_horizon=30,
                    primary_basis='omnibus joint fits over every prespecified interval through the exact primary horizon',
                    unsupported_policy='No truncated primary test or adjusted p value when required interval support is absent',
                    followup_basis='joint fits in the supported overall-diagnostic intervals',
                    multiplicity='BH across every estimable model-by-source test over all nine checkpoint/arms, separately for primary/short_term/followup',
                    inference='court-cluster Wald contrasts; all supported auxiliary effects vary jointly by window',
                    hearing_policy='If both hearing measures occur, test their saved joint contribution; their separate window coefficients can be unidentifiable',
                    production_estimators_refitted=False)
    current = signature(dict(models=receipt['model_receipt_sha256'], rows=digest,
                             producers=producers, settings=settings,
                             horizons=[(r['origin_days'],r['arm'],r['specification'],r['tuning_window_days'],
                                        r['support']['supported_horizon']) for r in receipt['results']]))
    if receipt.get('predictor_diagnostics',{}).get('signature') == current and receipt['predictor_diagnostics'].get('status') == 'complete':
        return receipt['predictor_diagnostics']
    result = dict(status='running', signature=current, producer_sha256=producers,
                  model_receipt_sha256=receipt['model_receipt_sha256'], checkpoint_rows_sha256=digest,
                  settings=settings, exploratory_after_previous_results=True,
                  scope='Numeric and supported small factors tested directly; large categorical factors and the overlapping hearing pair tested in their frozen fitted-score direction; all supported auxiliary effects vary jointly by window; sparse/aliased pieces held at saved effects as offset.',
                  limitations='Not an exhaustive coefficient-level test of high-dimensional categories, not exact inference for the penalized development fit, and not proof of causality. Remaining misspecification, selected cohorts and fixed category weights can affect results. Court sandwich is conditional on saved encoding/contributions and omits development uncertainty.',
                  models=[])
    receipt['predictor_diagnostics'] = result
    for day in (0,15,30,45,60):
        frame = pooled_frames(select_cohort(rows,'complete_case',day,cfg), day, cfg)['test_evaluation']
        for previous in [r for r in receipt['results'] if r['origin_days']==day]:
            spec, arm = previous['specification'], previous['arm']
            directory = directory_for(('complete_case',day,spec,'cox',arm,window))
            if checked_receipt(directory) is None or sha256(directory/'receipt.json') != receipt['model_receipt_sha256'][str(directory.relative_to(ROOT))]:
                raise ValueError('Saved model changed')
            model = load(directory/'model.joblib')
            if model.get('tuning_window_days') != window:
                raise ValueError('Saved model tuning-window key differs')
            print(f'Conditional predictor PH: day{day}/{arm}/{spec}/window{window}, {len(frame):,} cases',flush=True)
            bounds=dict(primary=[b for b in BOUNDS if b <= window],short_term=[0,15,30],
                        followup=[0]+[b['end'] for b in previous['bins']])
            cache={}
            for label in WINDOWS:
                key=tuple(bounds[label])
                if key not in cache:
                    cache[key]=diagnose_predictors(model,frame,bounds[label])
            # Each family owns its own q values even if its numerical horizon is identical.
            entry = dict(origin_days=day, specification=spec, arm=arm,tuning_window_days=int(window),
                         model_key=str(directory.relative_to(ROOT)),
                         **{label:copy.deepcopy(cache[tuple(bounds[label])]) for label in WINDOWS})
            result['models'].append(entry)
            write_json(path,receipt)
            del model
            gc.collect()
    adjust_predictor_tests(result['models'])
    result.update(status='complete',completed_utc=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(path,receipt)
    return result


def notebook_predictor_ph(window=90):
    import matplotlib.pyplot as plt
    from IPython.display import display
    from ..pooled.display import LABEL
    LABEL=dict(LABEL,hearing_activity_joint='Joint hearing activity (directional)')
    result = saved_predictor_diagnostics(window=window)
    records=[]
    for model in result['models']:
        for label in WINDOWS:
            for row in model[label]['tests']:
                records.append(dict(day=model['origin_days'],specification=model['specification'],
                    arm=model['arm'],tuning_window_days=model['tuning_window_days'],model_key=model['model_key'],
                    window=label,horizon=model[label]['horizon'],**row))
    table=pd.DataFrame(records,columns=list(dict.fromkeys(
        ['day','specification','arm','tuning_window_days','model_key','window','horizon','source_feature','status','q']+
        [key for row in records for key in row])))
    table.attrs['support']=[dict(day=m['origin_days'],arm=m['arm'],window=label,
        status=m[label]['status'],horizon=m[label]['horizon'],supported_horizon=m[label]['supported_horizon'])
        for m in result['models'] for label in WINDOWS]
    fields=list(dict.fromkeys(table.source_feature)) or ['__unsupported__']
    keys=[(m['origin_days'],m['arm']) for m in result['models']]
    fig,axes=plt.subplots(1,3,figsize=(24,max(7,.4*len(fields))),sharey=True)
    cmap=plt.get_cmap('YlOrRd').with_extremes(bad='#e5e7eb')
    titles=dict(primary=f'Primary: exact next {window} days',short_term='Short term: next 30 days',
                followup='Longer supported follow-up')
    for ax,label in zip(axes,WINDOWS):
        matrix=np.full((len(fields),len(keys)),np.nan)
        for row in table.loc[table.window.eq(label) & table.status.eq('estimable')].itertuples():
            matrix[fields.index(row.source_feature),keys.index((row.day,row.arm))]=row.q
        heat=ax.imshow(np.ma.masked_invalid(-np.log10(np.maximum(matrix,1e-12))),
                       vmin=0,vmax=8,cmap=cmap,aspect='auto')
        for i in range(len(fields)):
            for j in range(len(keys)):
                if np.isfinite(matrix[i,j]):
                    ax.text(j,i,'*' if matrix[i,j]<.05 else '·',ha='center',va='center',
                            color='white' if matrix[i,j]<1e-4 else 'black',fontsize=15)
        tick_labels=[]
        for model in result['models']:
            info=model[label]
            horizon=f"{info['horizon']}d" if info['status']=='estimable' else f"unavailable (support {info['supported_horizon']}d)"
            tick_labels.append(f"Day {model['origin_days']} {model['arm']}\n{horizon}")
        ax.set_xticks(range(len(keys)),tick_labels,fontsize=8,rotation=65,ha='right')
        ax.set_yticks(range(len(fields)),[LABEL.get(f,'No supported predictor tests' if f=='__unsupported__' else f) for f in fields])
        ax.set_title(titles[label]+'\nOmnibus coefficient contrasts')
    fig.colorbar(heat,cax=fig.add_axes([.915,.19,.015,.62]),label='−log10(BH q); * q < 0.05')
    fig.suptitle(f'Conditional predictor time-variation diagnostics · all nine {window}-day-tuned Cox models\nGrey/blank: absent or unsupported; large categorical factors are directional checks',fontsize=14)
    fig.subplots_adjust(left=.16,right=.88,bottom=.27,top=.86,wspace=.10)
    fig.savefig(ROOT/'outputs/figures/cox_ph_predictors.png',dpi=145,bbox_inches='tight')
    display(fig)
    plt.close(fig)
    # Direct numeric coefficient diagnostics for both retained information arms.
    show=['history_event_count_to_date','all_ledger_transaction_count_to_date',
          'all_ledger_outflow_idr_to_date','first_hearing_setting_delay_days']
    fig,axes=plt.subplots(4,5,figsize=(22,13),squeeze=False)
    for i,field in enumerate(show):
        for j,day in enumerate((0,15,30,45,60)):
            ax=axes[i,j]
            for arm,color in [('context','#155e75'),('process','#b45309')]:
                model=next((m for m in result['models'] if m['origin_days']==day and m['arm']==arm),None)
                if model is None:
                    continue
                info=model['followup']
                if info['status'] != 'estimable' or not info['fits']:
                    continue
                columns=[k for k,c in enumerate(info['calibration_columns'])
                         if c['source_feature']==field and c['kind']=='numeric value']
                if not columns:
                    continue
                k=columns[0]
                estimates=np.array([f['coefficients'][k] for f in info['fits']])
                errors=np.array([f['standard_errors'][k] for f in info['fits']])
                midpoint=np.array([(f['start']+f['end'])/2 for f in info['fits']])
                ax.errorbar(midpoint,np.exp(estimates),yerr=[np.exp(estimates)-np.exp(estimates-1.96*errors),
                    np.exp(estimates+1.96*errors)-np.exp(estimates)],fmt='o-',markersize=3,color=color,capsize=2,
                    label=f"{arm} (through {info['horizon']}d)")
            ax.axhline(1,color='gray',ls='--',lw=1)
            ax.set_yscale('log')
            ax.set_title(f'Day {day} · {LABEL[field]}',fontsize=10)
            ax.set_xlabel('Residual follow-up days')
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
            else:
                ax.text(.5,.5,'No supported numeric column',ha='center',va='center',transform=ax.transAxes,fontsize=8)
            if j==0:
                ax.set_ylabel('Judgment HR per 1 SD of predictor')
    fig.suptitle('Conditional numeric-predictor effects by follow-up window\nAll supported auxiliary effects vary jointly; pointwise 95% court-cluster intervals',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(ROOT/'outputs/figures/cox_ph_predictor_effects.png',dpi=135,bbox_inches='tight')
    display(fig)
    plt.close(fig)
    path=ROOT/'outputs/expanded_pooled/proportional_hazards.json'
    receipt=json.loads(path.read_text('utf-8'))
    receipt['predictor_diagnostics']['figure_sha256']={f'outputs/figures/{name}.png':sha256(ROOT/f'outputs/figures/{name}.png')
        for name in ('cox_ph_predictors','cox_ph_predictor_effects')}
    write_json(path,receipt)
    return table
