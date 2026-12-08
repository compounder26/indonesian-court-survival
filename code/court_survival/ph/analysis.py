"""Resumable 90-day controlled sensitivity study; primary fits are read-only."""
import gc
import importlib.metadata
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from ..runtime import ROOT, sha256, write_json, configure_environment
from ..pooled.utils import signature, _json_safe
from ..pooled.training import fitted_config, select_cohort, directory_for, checked_receipt
from ..pooled.dataset import pooled_frames
from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.metrics import prepare_brier, brier_curve, _calibration, survival_target
from ..pooled.comparisons import paired_curve_bootstrap
from ..pooled.windows import load_curves
from .data import PredictorView, model_matrix, intervals
from .models import fit_ridge, curves

OUT = ROOT/'outputs/expanded_pooled/ph_assumptions'
FORMULATIONS = ('ordinary', 'stratified', 'time_varying', 'combined')
DEFAULT = dict(window=90, cuts=[30,60], alphas=[.0001,.001,.01], bootstrap_replicates=200)


def settings(value=None):
    result = dict(DEFAULT, **(value or {}))
    if set(result)-set(DEFAULT):
        raise ValueError('Unknown PH study settings')
    if result['window'] != 90 or result['cuts'] != [30,60]:
        raise ValueError('This initial sensitivity study supports window90 and cuts30/60')
    if not result['alphas'] or any(a <= 0 for a in result['alphas']):
        raise ValueError('Require positive ridge penalties')
    if result['bootstrap_replicates'] < 2:
        raise ValueError('Require at least two court resamples')
    return result


def producers():
    names = ['ph/data.py','ph/models.py','ph/analysis.py','runtime.py',
             'pooled/encoding.py','pooled/diagnostics.py','pooled/utils.py',
             'pooled/training.py','pooled/dataset.py','pooled/cohort.py','pooled/checkpoints.py',
             'pooled/metrics.py','pooled/comparisons.py','pooled/windows.py','pooled/followup.py']
    return {f'code/court_survival/{name}':sha256(ROOT/'code/court_survival'/name) for name in names}


def versions():
    return {p:importlib.metadata.version(p) for p in ('statsmodels','scipy','numpy','scikit-survival','scikit-learn','pandas')}


def reference_bindings(window):
    paths=[]
    for day in (0,15,30,45,60):
        for arm in (('context',) if day==0 else ('context','process')):
            paths.extend(directory_for(('complete_case',day,'full',family,arm,window))/'receipt.json' for family in ('cox','rsf'))
        paths.append(directory_for(('complete_case',day,'full','km','context',0))/'receipt.json')
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths}


def input_bindings(cfg):
    if cfg.get("input_format") == "replication_parquet":
        from ..data.replication import BUNDLE_HASHES, verify_bundle
        verify_bundle()
        return {f"replication/{name}": digest for name, digest in BUNDLE_HASHES.items()}
    source=Path(cfg['_source_root'])
    paths=list((source/cfg['analysis_dir']).glob('*/landmarks.parquet'))
    paths += [ROOT/'data/pooled_checkpoints.parquet', ROOT/'data/predictor_availability.parquet',
              source/cfg.get('partition_manifest','data/splits/partition_manifest.parquet')]
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths if p.is_file()}


def input_bindings_match(bindings):
    if any(name.startswith("replication/") for name in bindings):
        return bindings == input_bindings({"input_format": "replication_parquet"})
    return all(sha256(ROOT / name) == digest for name, digest in bindings.items())


def contrast_metadata(left, right):
    return f'{left[0]}/{left[1]} minus {right[0]}/{right[1]}; positive favors {right[0]}/{right[1]}'


def score(frame, probability, cfg, times, prepared=None):
    daily = brier_curve(frame, frame, probability, times, cfg, prepared=prepared)
    valid = bool(daily.supported.all())
    return (float(np.trapezoid(daily.brier,times)/(times[-1]-times[0])) if valid else np.nan), daily


def _fit(matrix, alpha, previous=None):
    return fit_ridge(matrix['x'],matrix['time'],matrix['event'],matrix['strata'],alpha,
                     start=matrix['start'],n_cases=matrix['n_cases'],initial=previous)


def _decorate(fit, matrix, formulation, cuts):
    fit.update(base_keep=matrix['base_keep'], time_names=matrix['time_names'], cuts=list(cuts),
               stratified=formulation in ('stratified','combined'), names=matrix['names'])
    return fit


def _verified(directory, expected=None):
    path=directory/'receipt.json'
    if not path.exists():return None
    receipt=json.loads(path.read_text('utf8'))
    if receipt.get('status')!='complete' or expected and receipt.get('signature')!=expected:return None
    if any(not (directory/name).exists() or sha256(directory/name)!=digest
           for name,digest in receipt['artifacts'].items()):
        raise ValueError(f'Changed sensitivity artifact: {directory}')
    return receipt


def fit_task(frames, arm, cfg, options, directory):
    """Tune on validation; refit each winner on development; never choose on test."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    times=np.arange(1,options['window']+1,dtype=float)
    identity={name:signature(pd.util.hash_pandas_object(frame,index=False).tolist())
              for name,frame in frames.items() if isinstance(frame,pd.DataFrame) and name!='inventory'}
    current=signature(dict(rows=identity,arm=arm,options=options,cfg=cfg,producer=producers(),versions=versions()))
    old=_verified(directory,current)
    if old:return old
    train, tune, dev, test=(frames[k] for k in ('train','tune_evaluation','development','test_evaluation'))
    prepared=prepare_brier(tune,tune,times,cfg)
    records=[]; cached={}; form_views={}
    # Checkpoint-only functional form selection, shared by all four formulations.
    for form in (('linear','spline') if arm=='process' else ('linear',)):
        view=PredictorView(arm,form).fit(train);form_views[form]=view
        matrix=model_matrix(view,train,'ordinary',options['cuts'])
        warm=None
        for alpha in sorted(options['alphas'],reverse=True):
            tick=time.monotonic()
            try:
                fit=_decorate(_fit(matrix,alpha,warm),matrix,'ordinary',options['cuts'])
                warm=fit['coefficients']
                value,_=score(tune,curves(view,tune,fit,times),cfg,times,prepared)
                if not np.isfinite(value):raise ValueError('Unsupported exact validation window')
                cached[form,'ordinary',alpha]=fit
                row=dict(form=form,formulation='ordinary',alpha=alpha,validation_ibs=value,status='complete',
                         iterations=fit['iterations'],max_gradient=fit['max_gradient'],seconds=time.monotonic()-tick)
            except (ValueError,np.linalg.LinAlgError) as exc:
                row=dict(form=form,formulation='ordinary',alpha=alpha,status='failed',error=str(exc))
            records.append(row)
            print(directory.name,form,'ordinary',alpha,row.get('validation_ibs',row.get('error')),flush=True)
        del matrix;gc.collect()
    eligible=[r for r in records if r['status']=='complete']
    if not eligible:raise ValueError(f'No converged ordinary candidate: {directory}')
    selected_form=min(eligible,key=lambda r:(r['validation_ibs'],r['form']!='linear'))['form']
    view=form_views[selected_form]
    dev_view=PredictorView(arm,selected_form).fit(dev)
    final_models={}; final_views={}
    # Context has no time-effect terms, so the time-varying variants are exact aliases.
    for formulation in FORMULATIONS:
        base_alias={'time_varying':'ordinary','combined':'stratified'}.get(formulation) if arm=='context' else None
        if base_alias:
            final_models[formulation]=final_models[base_alias]
            final_views[formulation]=dev_view
            continue
        matrix=model_matrix(view,train,formulation,options['cuts'])
        warm=None
        for alpha in sorted(options['alphas'],reverse=True):
            if (selected_form,formulation,alpha) in cached:continue
            tick=time.monotonic()
            try:
                fit=_decorate(_fit(matrix,alpha,warm),matrix,formulation,options['cuts'])
                warm=fit['coefficients']
                value,_=score(tune,curves(view,tune,fit,times),cfg,times,prepared)
                if not np.isfinite(value):raise ValueError('Unsupported exact validation window')
                cached[selected_form,formulation,alpha]=fit
                row=dict(form=selected_form,formulation=formulation,alpha=alpha,validation_ibs=value,
                         status='complete',iterations=fit['iterations'],max_gradient=fit['max_gradient'],seconds=time.monotonic()-tick)
            except (ValueError,np.linalg.LinAlgError) as exc:
                row=dict(form=selected_form,formulation=formulation,alpha=alpha,status='failed',error=str(exc))
            records.append(row)
            print(directory.name,selected_form,formulation,alpha,row.get('validation_ibs',row.get('error')),flush=True)
        del matrix;gc.collect()
        choices=sorted([r for r in records if r['form']==selected_form and r['formulation']==formulation
                        and r['status']=='complete'],key=lambda r:r['validation_ibs'])
        if not choices:raise ValueError(f'No converged {formulation} candidate: {directory}')
        development=model_matrix(dev_view,dev,formulation,options['cuts'])
        fitted=None
        for best in choices:
            train_fit=cached[selected_form,formulation,best['alpha']]
            start=dict(zip(train_fit['names'],train_fit['coefficients']))
            initial=np.array([start.get(name,0.) for name in development['names']])
            try:
                fitted=_decorate(_fit(development,best['alpha'],initial),development,formulation,options['cuts'])
                fitted['validation_ibs']=best['validation_ibs']
                break
            except (ValueError,np.linalg.LinAlgError) as exc:
                records.append(dict(form=selected_form,formulation=formulation,alpha=best['alpha'],
                                    status='development_failed',error=str(exc)))
        if fitted is None:raise ValueError(f'No converged development {formulation}')
        final_models[formulation]=fitted
        final_views[formulation]=dev_view
        del development;gc.collect()
    # Retain an explicit shape-only experiment, independently tuned on validation.
    # This is distinct from the common representation selected for the PH 2x2.
    if arm == 'process':
        for form in ('linear','spline'):
            label='form_'+form
            if form==selected_form:
                final_models[label]=final_models['ordinary'];final_views[label]=dev_view
                continue
            alternate_view=PredictorView(arm,form).fit(dev)
            development=model_matrix(alternate_view,dev,'ordinary',options['cuts'])
            choices=sorted([r for r in records if r['form']==form and r['formulation']=='ordinary'
                            and r['status']=='complete'],key=lambda r:r['validation_ibs'])
            fitted=None
            for best in choices:
                previous=cached[form,'ordinary',best['alpha']]
                start=dict(zip(previous['names'],previous['coefficients']))
                try:
                    fitted=_decorate(_fit(development,best['alpha'],np.array([start.get(n,0.) for n in development['names']])),development,'ordinary',options['cuts'])
                    fitted['validation_ibs']=best['validation_ibs']
                    break
                except (ValueError,np.linalg.LinAlgError) as exc:
                    records.append(dict(form=form,formulation=label,alpha=best['alpha'],status='development_failed',error=str(exc)))
            if fitted is None:raise ValueError(f'No converged development shape comparator: {form}')
            final_models[label]=fitted;final_views[label]=alternate_view
            del development;gc.collect()
    predictions={'case_id':test.case_id.to_numpy()}; scores=[]; dailies=[]; calibration=[]; coefficients=[]
    ptest=prepare_brier(test,test,times,cfg)
    for formulation,model in final_models.items():
        probability=curves(final_views[formulation],test,model,times)
        for j,t in enumerate(times):predictions[f'{formulation}__s_{int(t)}']=probability[:,j]
        value,daily=score(test,probability,cfg,times,ptest)
        scores.append(dict(formulation=formulation,arm=arm,selected_form=final_views[formulation].form,alpha=model['alpha'],
                           validation_ibs=model['validation_ibs'],test_ibs=value,n=len(test),
                           n_rows=model['n_rows'],n_cases=model['n_cases'],iterations=model['iterations'],
                           max_gradient=model['max_gradient'],context_alias=bool(arm=='context' and formulation in ('combined','time_varying'))))
        dailies.append(daily.assign(formulation=formulation,arm=arm))
        for h in (30,60,90):
            if h<=options['window']:
                calibration.append(_calibration(survival_target(test),1-probability[:,h-1],h).assign(formulation=formulation,arm=arm))
        coefficients += [dict(formulation=formulation,arm=arm,feature=name,coefficient=float(beta))
                         for name,beta in zip(model['names'],model['coefficients'])]
    pd.DataFrame(predictions).to_parquet(directory/'predictions.parquet',index=False)
    pd.DataFrame(records).to_csv(directory/'candidates.csv',index=False)
    pd.DataFrame(scores).to_csv(directory/'scores.csv',index=False)
    pd.concat(dailies,ignore_index=True).to_csv(directory/'daily.csv',index=False)
    pd.concat(calibration,ignore_index=True).to_csv(directory/'calibration.csv',index=False)
    pd.DataFrame(coefficients).to_csv(directory/'coefficients.csv',index=False)
    joblib.dump(dict(view=dev_view,models=final_models,views=final_views),directory/'models.joblib',compress=3)
    receipt=dict(status='complete',signature=current,arm=arm,settings=options,selected_form=selected_form,cfg_signature=signature(cfg),versions=versions(),
                 rows=identity,producer_sha256=producers(),
                 artifact_policy='one current result per checkpoint/information arm; original pooled artifacts read-only',
                 functional_form_policy='ordinary-model validation IBS selects linear or degree2 quantile spline with3knots; shared across four formulations',
                 time_effects='checkpoint history and mean of fitting-scaled hearing-day/row counts; changes at30/60; last epoch60+',
                 penalty_policy='pure ridge; minus Breslow loglike divided by original case count plus alpha*sum(beta**2)/2',
                 artifacts={p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.name!='receipt.json'})
    write_json(directory/'receipt.json',_json_safe(receipt))
    return receipt


def run_study(value=None):
    """Deliberately fit/resume sensitivity models; no primary run entrypoint changes."""
    configure_environment()
    from threadpoolctl import threadpool_limits
    options=settings(value);cfg=fitted_config()
    cfg['resources']['bootstrap_replicates']=options['bootstrap_replicates']
    OUT.mkdir(parents=True,exist_ok=True)
    print('Reading verified frozen checkpoint rows',flush=True)
    rows,data_receipt=load_checkpoint_rows(cfg)
    input_digest=signature(pd.util.hash_pandas_object(rows,index=False).tolist())
    tasks=[]
    # Later checkpoints provide bounded feasibility evidence before the largest filing fit.
    with threadpool_limits(limits=3):
        for day in (60,45,30,15,0):
            selected=select_cohort(rows,'complete_case',day,cfg)
            frames=pooled_frames(selected,day,cfg)
            for arm in (('context',) if day==0 else ('context','process')):
                print(f'PH sensitivity day{day}/{arm}: {len(frames["train"]):,} training cases',flush=True)
                directory=OUT/f's{day}_{arm}'
                fit_task(frames,arm,cfg,options,directory)
                tasks.append(dict(day=day,arm=arm,directory=str(directory.relative_to(ROOT))))
            del frames,selected;gc.collect()
    del rows;gc.collect()
    receipt=dict(status='fitted',settings=options,tasks=tasks,checkpoint_rows_digest=input_digest,
                 producer_sha256=producers(),primary_receipt_sha256=sha256(ROOT/'outputs/expanded_pooled/receipt.json'),
                 versions=versions(),inputs=input_bindings(cfg),references=reference_bindings(options['window']),
                 exploratory_after_previous_results=True,fit_scope='90 days, all checkpoints, both information arms')
    write_json(OUT/'receipt.json',receipt)
    evaluate_study(options)
    return read_results(options)


def evaluate_study(value=None):
    options=settings(value);receipt=json.loads((OUT/'receipt.json').read_text('utf8'))
    cfg=fitted_config();cfg['resources']['bootstrap_replicates']=options['bootstrap_replicates']
    rows,_=load_checkpoint_rows(cfg);times=np.arange(1,options['window']+1,dtype=float)
    contrasts=[];reference_scores=[];discrimination=[]
    from sksurv.metrics import cumulative_dynamic_auc,concordance_index_ipcw
    from ..pooled.followup import _harrell
    for day in (0,15,30,45,60):
        frames=pooled_frames(select_cohort(rows,'complete_case',day,cfg),day,cfg)
        frame=frames['test_evaluation'];vectors={}
        for arm in (('context',) if day==0 else ('context','process')):
            directory=OUT/f's{day}_{arm}';table=pd.read_parquet(directory/'predictions.parquet').set_index('case_id').reindex(frame.case_id)
            if table.isna().any().any():raise ValueError('Sensitivity prediction identities differ')
            for form in FORMULATIONS+(('form_linear','form_spline') if arm=='process' else ()):
                vectors[form,arm]=table[[f'{form}__s_{int(t)}' for t in times]].to_numpy()
            for family in ('cox','rsf','km'):
                if family=='km' and arm!='context':continue
                task=('complete_case',day,'full',family,arm,0 if family=='km' else options['window'])
                vectors['saved_'+family,arm]=load_curves(task,frames['test'],frame,times)
        p=prepare_brier(frame,frame,times,cfg);y=survival_target(frame)
        for (form,arm),probability in vectors.items():
            value,_=score(frame,probability,cfg,times,p)
            reference_scores.append(dict(day=day,arm=arm,formulation=form,ibs=value,n=len(frame)))
            risk=1-probability[:,-1]
            secondary=dict(day=day,arm=arm,formulation=form,harrell_c=_harrell(frame,risk,tau=options['window']),uno_c=np.nan,auc=np.nan)
            try:secondary['uno_c']=float(concordance_index_ipcw(y,y,risk,tau=options['window'])[0])
            except (ValueError,ZeroDivisionError):pass
            try:secondary['auc']=float(cumulative_dynamic_auc(y,y,risk,[options['window']])[0][0])
            except (ValueError,ZeroDivisionError):pass
            discrimination.append(secondary)
        pairs=[((base,arm),(other,arm),'extension') for arm in (('context',) if day==0 else ('context','process'))
               for base in ('ordinary',) for other in ('stratified','time_varying','combined')]
        if day>0:pairs += [((form,'context'),(form,'process'),'information') for form in FORMULATIONS]
        if day>0:pairs += [(('form_linear','process'),('form_spline','process'),'functional_form')]
        for left,right,kind in pairs:
            result=paired_curve_bootstrap(frame,vectors[left],vectors[right],times,cfg,window=options['window'])
            result['summary']['difference_direction']=contrast_metadata(left,right)
            contrasts.append(dict(day=day,kind=kind,left=' / '.join(left),right=' / '.join(right),**result['summary']))
        print(f'Evaluated PH sensitivity day{day}',flush=True)
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(reference_scores).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(discrimination).to_csv(OUT/'discrimination.csv',index=False)
    receipt.update(status='complete',task_receipts={t['directory']:sha256(ROOT/t['directory']/'receipt.json') for t in receipt['tasks']},
                   artifacts={name:sha256(OUT/name) for name in ('contrasts.csv','comparison.csv','discrimination.csv')})
    write_json(OUT/'receipt.json',_json_safe(receipt))


def read_results(value=None):
    options=settings(value);path=OUT/'receipt.json'
    if not path.exists():raise FileNotFoundError('No sensitivity results. Set REFIT=True to deliberately run this study.')
    receipt=json.loads(path.read_text('utf8'))
    if receipt.get('status')!='complete' or receipt['settings']!=options:raise ValueError('Complete PH results matching notebook settings required')
    if receipt['producer_sha256']!=producers():raise ValueError('PH producers changed; deliberately refit before displaying results')
    if receipt['versions']!=versions():raise ValueError('PH runtime versions changed')
    if receipt['primary_receipt_sha256']!=sha256(ROOT/'outputs/expanded_pooled/receipt.json'):
        raise ValueError('Primary study changed; regenerate sensitivity comparison')
    if receipt['references']!=reference_bindings(options['window']):raise ValueError('Saved reference fits changed')
    if not input_bindings_match(receipt['inputs']):raise ValueError('PH checkpoint source inputs changed')
    for relative,digest in receipt['task_receipts'].items():
        if sha256(ROOT/relative/'receipt.json')!=digest:raise ValueError('Changed PH task receipt')
        _verified(ROOT/relative)
    if any(sha256(OUT/name)!=digest for name,digest in receipt['artifacts'].items()):raise ValueError('Changed PH comparison')
    result=dict(receipt=receipt)
    for name in ('comparison','contrasts','discrimination'):result[name]=pd.read_csv(OUT/f'{name}.csv')
    for name in ('scores','daily','calibration','candidates','coefficients'):
        result[name]=pd.concat([pd.read_csv(ROOT/t['directory']/f'{name}.csv').assign(day=t['day']) for t in receipt['tasks']],ignore_index=True)
    return result
