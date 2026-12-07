"""Linear-only time-varying Cox sensitivity arm; existing fits are read-only.

Uses the existing pure-ridge/Breslow backend, frozen cohorts and checkpoint
time directions. A separate current cache avoids invalidating completed
spline/stratified fits merely to add the missing shape-by-time combination.
"""
import gc
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..runtime import ROOT, sha256, write_json, configure_environment
from ..pooled.utils import signature, _json_safe
from ..pooled.training import fitted_config, select_cohort
from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.dataset import pooled_frames
from ..pooled.metrics import prepare_brier, _calibration, survival_target
from ..pooled.comparisons import paired_curve_bootstrap
from ..pooled.windows import load_curves
from . import analysis
from .analysis import _fit, _decorate, score, settings, versions
from .data import PredictorView, model_matrix
from .models import curves

OUT = analysis.OUT/'linear_time_varying'
LABEL = 'linear_time_varying'
DAYS = (15,30,45,60)


def producers():
    return dict(analysis.producers(), **{'code/court_survival/ph/linear_time_varying.py':
                                         sha256(ROOT/'code/court_survival/ph/linear_time_varying.py')})


def read_task(directory, expected=None):
    directory = Path(directory)
    path = directory/'receipt.json'
    if not path.exists():
        return None
    receipt = json.loads(path.read_text('utf8'))
    if receipt.get('status') != 'complete' or expected is not None and receipt.get('signature') != expected:
        return None
    for name, digest in receipt['artifacts'].items():
        if not (directory/name).is_file() or sha256(directory/name) != digest:
            raise ValueError(f'Changed linear time-varying artifact: {directory/name}')
    return receipt


def _resource_error(error):
    if 'Insufficient available memory' in str(error):
        raise MemoryError(str(error)) from error


def fit_task(frames, cfg, options, directory):
    """Train/tune each linear-TV penalty; refit development before test scoring."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {name: signature(pd.util.hash_pandas_object(f,index=False).tolist())
                for name,f in frames.items() if isinstance(f,pd.DataFrame) and name != 'inventory'}
    current = signature(dict(rows=identity, cfg=cfg, settings=options, producers=producers(), versions=versions()))
    old = read_task(directory,current)
    if old:
        return old
    train,tune,dev,test = (frames[k] for k in ('train','tune_evaluation','development','test_evaluation'))
    times = np.arange(1,91,dtype=float)
    view = PredictorView('process','linear').fit(train)
    matrix = model_matrix(view,train,'time_varying',options['cuts'])
    if view.splines or any(name.startswith('spline__') for name in matrix['names']):
        raise ValueError('Linear time-varying arm must not contain spline bases')
    prepared = prepare_brier(tune,tune,times,cfg)
    records, candidates = [], {}
    warm = None
    for alpha in sorted(options['alphas'],reverse=True):
        tick = time.monotonic()
        try:
            fitted = _decorate(_fit(matrix,alpha,warm),matrix,'time_varying',options['cuts'])
            warm = fitted['coefficients']
            value,_ = score(tune,curves(view,tune,fitted,times),cfg,times,prepared)
            if not np.isfinite(value):
                raise ValueError('Unsupported exact 90-day validation window')
            candidates[alpha] = fitted
            row = dict(alpha=alpha,status='complete',validation_ibs=value,iterations=fitted['iterations'],
                       max_gradient=fitted['max_gradient'],seconds=time.monotonic()-tick)
        except (ValueError,np.linalg.LinAlgError) as error:
            _resource_error(error)
            row = dict(alpha=alpha,status='failed',error=str(error),seconds=time.monotonic()-tick)
        records.append(row)
        print(directory.name,'linear time-varying',alpha,row.get('validation_ibs',row.get('error')),flush=True)
    del matrix
    gc.collect()
    choices = sorted([r for r in records if r['status']=='complete'],key=lambda r:r['validation_ibs'])
    if not choices:
        pd.DataFrame(records).to_csv(directory/'candidates.csv',index=False)
        raise ValueError('No converged linear time-varying training candidate')
    dev_view = PredictorView('process','linear').fit(dev)
    development = model_matrix(dev_view,dev,'time_varying',options['cuts'])
    fitted = None
    for rank,best in enumerate(choices,1):
        initial = dict(zip(candidates[best['alpha']]['names'],candidates[best['alpha']]['coefficients']))
        try:
            fitted = _decorate(_fit(development,best['alpha'],np.array([initial.get(n,0.) for n in development['names']])),
                               development,'time_varying',options['cuts'])
            fitted.update(validation_ibs=best['validation_ibs'],validation_rank=rank)
            break
        except (ValueError,np.linalg.LinAlgError) as error:
            _resource_error(error)
            records.append(dict(alpha=best['alpha'],status='development_failed',error=str(error)))
    pd.DataFrame(records).to_csv(directory/'candidates.csv',index=False)
    if fitted is None:
        raise ValueError('No converged development linear time-varying fit')
    del development,candidates
    gc.collect()
    # All development decisions are complete before test curves are evaluated.
    probability = curves(dev_view,test,fitted,times)
    value,daily = score(test,probability,cfg,times)
    prediction = pd.DataFrame(probability,columns=[f's_{int(t)}' for t in times])
    prediction.insert(0,'case_id',test.case_id.to_numpy())
    prediction.to_parquet(directory/'predictions.parquet',index=False)
    pd.DataFrame([dict(formulation=LABEL,arm='process',selected_form='linear',alpha=fitted['alpha'],
        validation_ibs=fitted['validation_ibs'],test_ibs=value,n=len(test),n_cases=fitted['n_cases'],
        n_rows=fitted['n_rows'],iterations=fitted['iterations'],max_gradient=fitted['max_gradient'],
        validation_rank=fitted['validation_rank'],alpha_at_grid_edge=fitted['alpha'] in (min(options['alphas']),max(options['alphas']))) ]).to_csv(directory/'scores.csv',index=False)
    daily.to_csv(directory/'daily.csv',index=False)
    pd.concat([_calibration(survival_target(test),1-probability[:,h-1],h) for h in (30,60,90)],ignore_index=True).to_csv(directory/'calibration.csv',index=False)
    pd.DataFrame(dict(feature=fitted['names'],coefficient=fitted['coefficients'])).to_csv(directory/'coefficients.csv',index=False)
    joblib.dump(dict(view=dev_view,fit=fitted),directory/'model.joblib',compress=3)
    receipt = dict(status='complete',signature=current,cfg_signature=signature(cfg),form='linear',formulation=LABEL,arm='process',settings=options,
                   rows=identity,producer_sha256=producers(),versions=versions(),
                   fit_policy='own validation-selected alpha; development refit; no inherited spline penalty or test-based fallback',
                   time_effects='same checkpoint history/joint hearing directions and 30/60 residual cuts as saved spline TV; no future covariates',
                   predictor_policy='existing linear encoding (ledger already log1p); no spline bases; full source predictors',
                   artifacts={p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.name!='receipt.json'})
    write_json(directory/'receipt.json',_json_safe(receipt))
    return receipt


def _bindings(options):
    existing = analysis.read_results(options)
    old = existing['receipt']
    cfg = fitted_config()
    cfg['resources']['bootstrap_replicates'] = options['bootstrap_replicates']
    if old['inputs'] != analysis.input_bindings(cfg):
        raise ValueError('PH source inventory changed')
    keys = ('settings','producer_sha256','task_receipts','artifacts','versions','inputs','references')
    return dict(settings=options,cfg_signature=signature(cfg),producer_sha256=producers(),versions=versions(),
                existing_ph={key:old[key] for key in keys}), existing


def read_results(value=None):
    options = settings(value)
    binding,existing = _bindings(options)
    path = OUT/'receipt.json'
    if not path.exists():
        raise FileNotFoundError('Run the linear time-varying study deliberately before reading its results')
    receipt = json.loads(path.read_text('utf8'))
    if receipt.get('status') != 'complete' or receipt.get('bindings') != binding:
        raise ValueError('Linear time-varying results are incomplete or stale')
    for name,digest in receipt['task_receipts'].items():
        directory = OUT/name
        task = read_task(directory)
        if task is None or sha256(directory/'receipt.json') != digest:
            raise ValueError('Changed linear time-varying task receipt')
    for name,digest in receipt['artifacts'].items():
        if sha256(OUT/name) != digest:
            raise ValueError('Changed linear time-varying comparison artifact')
    return dict(receipt=receipt,comparison=pd.read_csv(OUT/'comparison.csv'),contrasts=pd.read_csv(OUT/'contrasts.csv'),
                scores=pd.concat([pd.read_csv(OUT/name/'scores.csv').assign(day=int(name[1:])) for name in receipt['task_receipts']],ignore_index=True),
                candidates=pd.concat([pd.read_csv(OUT/name/'candidates.csv').assign(day=int(name[1:])) for name in receipt['task_receipts']],ignore_index=True))


def _evaluate(binding,existing,options):
    from sksurv.metrics import cumulative_dynamic_auc,concordance_index_ipcw
    from ..pooled.followup import _harrell
    cfg = fitted_config()
    cfg['resources']['bootstrap_replicates'] = options['bootstrap_replicates']
    rows,_ = load_checkpoint_rows(cfg)
    times = np.arange(1,91,dtype=float)
    selected = existing['comparison'].loc[existing['comparison'].arm.eq('process') & existing['comparison'].formulation.isin(
        ['saved_cox','form_linear','form_spline','time_varying'])]
    comparison = selected.merge(existing['discrimination'],on=['day','arm','formulation'],validate='one_to_one').to_dict('records')
    contrasts = []
    for day in DAYS:
        frames = pooled_frames(select_cohort(rows,'complete_case',day,cfg),day,cfg)
        frame = frames['test_evaluation']
        directory = OUT/f's{day}'
        task = read_task(directory)
        identity = signature(pd.util.hash_pandas_object(frame,index=False).tolist())
        if task['rows']['test_evaluation'] != identity:
            raise ValueError('Linear TV task differs from matched evaluation cases')
        saved = pd.read_parquet(directory/'predictions.parquet').set_index('case_id')
        if not saved.index.is_unique or set(saved.index) != set(frame.case_id):
            raise ValueError('Linear TV prediction case identities differ')
        p = saved.loc[frame.case_id,[f's_{int(t)}' for t in times]].to_numpy()
        if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or np.any(np.diff(p,axis=1)>1e-12):
            raise ValueError('Invalid saved linear TV survival curves')
        value,_ = score(frame,p,cfg,times)
        score_row = pd.read_csv(directory/'scores.csv').iloc[0]
        np.testing.assert_allclose(value,score_row.test_ibs,rtol=1e-12,atol=1e-12)
        risk = 1-p[:,-1]
        y = survival_target(frame)
        secondary = dict(harrell_c=_harrell(frame,risk,tau=90),uno_c=np.nan,auc=np.nan)
        errors = []
        try: secondary['uno_c'] = float(concordance_index_ipcw(y,y,risk,tau=90)[0])
        except (ValueError,ZeroDivisionError) as error: errors.append('Uno: '+str(error))
        try: secondary['auc'] = float(cumulative_dynamic_auc(y,y,risk,[90])[0][0])
        except (ValueError,ZeroDivisionError) as error: errors.append('AUC: '+str(error))
        comparison.append(dict(day=day,arm='process',formulation=LABEL,ibs=value,n=len(frame),metric_errors='; '.join(errors),**secondary))
        reference = pd.read_parquet(analysis.OUT/f's{day}_process'/'predictions.parquet').set_index('case_id').loc[frame.case_id]
        vectors = {key:reference[[f'{key}__s_{int(t)}' for t in times]].to_numpy() for key in ('form_linear','form_spline','time_varying')}
        vectors[LABEL] = p
        vectors['saved_cox'] = load_curves(('complete_case',day,'full','cox','process',90),frames['test'],frame,times)
        for left,right,kind in (('form_linear',LABEL,'time_in_linear'),(LABEL,'time_varying','spline_with_time'),('saved_cox',LABEL,'native_vs_time_only')):
            summary = paired_curve_bootstrap(frame,vectors[left],vectors[right],times,cfg,window=90)['summary']
            summary['difference_direction'] = f'{left} minus {right}; positive favors {right}'
            contrasts.append(dict(day=day,kind=kind,left=left,right=right,**summary))
        print(f'Compared four model variants at checkpoint {day}',flush=True)
        del frames,frame,reference,vectors
        gc.collect()
    # Reuse existing same-backend shape and spline-TV paired evidence honestly.
    for row in existing['contrasts'].to_dict('records'):
        if row['kind']=='functional_form' or row['kind']=='extension' and row['left']=='ordinary / process' and row['right']=='time_varying / process':
            contrasts.append(dict(row,evidence_reused=True))
    pd.DataFrame(comparison).sort_values(['day','formulation']).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    receipt = dict(status='complete',bindings=binding,settings=options,scope='four positive checkpoints, context plus process, exact 90 days',
        exploratory_after_previous_results=True,primary_models_refitted=False,existing_ph_models_refitted=False,
        task_receipts={f's{day}':sha256(OUT/f's{day}'/'receipt.json') for day in DAYS},
        artifacts={name:sha256(OUT/name) for name in ('comparison.csv','contrasts.csv')},
        caveat='Native Coxnet is an additional benchmark; form_linear supplies the matched pure-ridge backend control. Test results do not select settings. Bootstrap conditions on fitted models.',
        completed_utc=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(OUT/'receipt.json',_json_safe(receipt))


def run_study(value=None, *, max_workers=2, math_threads=6, ram_headroom_gib=3.):
    """Fit only the missing linear-TV arm; safely reuse all original PH fits."""
    from .runner import Job,schedule,peak_memory
    import psutil
    configure_environment()
    if max_workers*math_threads > (psutil.cpu_count() or 1):
        raise ValueError('Worker/thread product exceeds logical CPUs')
    options = settings(value)
    binding,existing = _bindings(options)
    if (OUT/'receipt.json').exists():
        prior = json.loads((OUT/'receipt.json').read_text('utf8'))
        if prior.get('status')=='complete' and prior.get('bindings')==binding:
            return read_results(options)
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = fitted_config()
    cfg['resources']['bootstrap_replicates'] = options['bootstrap_replicates']
    rows,_ = load_checkpoint_rows(cfg)
    jobs = []
    with threadpool_limits(limits=math_threads):
        for day in reversed(DAYS):
            frames = pooled_frames(select_cohort(rows,'complete_case',day,cfg),day,cfg)
            directory = OUT/f's{day}'
            old = read_task(directory)
            if old and old['producer_sha256']==producers() and old['settings']==options and old['versions']==versions() and old.get('cfg_signature')==signature(cfg):
                identity = {name:signature(pd.util.hash_pandas_object(f,index=False).tolist()) for name,f in frames.items()
                            if isinstance(f,pd.DataFrame) and name!='inventory'}
                if old['rows']==identity:
                    continue
            jobs.append(Job(f'linear_tv_s{day}',peak_memory(frames,'process'),
                            lambda frames=frames,directory=directory:fit_task(frames,cfg,options,directory)))
    del rows,frames
    gc.collect()
    retry = None
    tick = time.monotonic()
    try:
        schedule(jobs,max_workers=max_workers,math_threads=math_threads,headroom_bytes=int(ram_headroom_gib*2**30))
    except MemoryError as error:
        retry = str(error)
        schedule(jobs,max_workers=1,math_threads=math_threads,headroom_bytes=int(ram_headroom_gib*2**30))
    del jobs
    gc.collect()
    with threadpool_limits(limits=math_threads):
        _evaluate(binding,existing,options)
    path = OUT/'receipt.json'
    receipt = json.loads(path.read_text('utf8'))
    receipt['execution'] = dict(max_workers=max_workers,math_threads=math_threads,ram_headroom_gib=ram_headroom_gib,
                                resource_retry=retry,seconds=time.monotonic()-tick)
    write_json(path,receipt)
    return read_results(options)


if __name__ == '__main__':
    run_study()
