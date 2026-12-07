"""A separately tuned linear time-varying arm completes the shape/time design."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest

from court_survival.ph.linear_time_varying import fit_task, read_task
from court_survival.ph.analysis import settings
from court_survival.ph.data import HISTORY, HEARING


def frames():
    rng = np.random.default_rng(871)
    n = 480
    f = pd.DataFrame(dict(case_id=np.arange(n).astype(str),court_type=np.where(np.arange(n)%2,'PA','PN'),
        court_name=np.where(np.arange(n)%2,'A','B'),province='P',court_class='I',
        case_classification=np.where(np.arange(n)%3,'C','D'),earliest_day_recorded_judge_count=3.,
        residual_days=rng.integers(1,180,n).astype(float),event=rng.random(n)<.8))
    for name in [HISTORY,*HEARING,'all_ledger_income_idr_to_date','all_ledger_outflow_idr_to_date',
                 'all_ledger_transaction_count_to_date','first_hearing_setting_delay_days']:
        f[name] = rng.integers(0,20,n).astype(float)
    return dict(train=f.iloc[:240].copy(),tune_evaluation=f.iloc[240:360].copy(),
                development=f.iloc[:360].copy(),test_evaluation=f.iloc[360:].copy())


def test_linear_tv_fit_tunes_own_grid_refits_and_preserves_case_identity(tmp_path):
    f = frames()
    cfg = dict(support=dict(minimum_G=.05,max_ipcw_weight=20,min_effective_n=5))
    options = settings(dict(alphas=[.01,.1]))
    receipt = fit_task(f,cfg,options,tmp_path)
    assert receipt['status']=='complete' and receipt['form']=='linear'
    candidates=pd.read_csv(tmp_path/'candidates.csv')
    assert set(candidates.alpha)=={.01,.1}
    best=candidates.loc[candidates.status.eq('complete')].sort_values('validation_ibs').iloc[0]
    model=joblib.load(tmp_path/'model.joblib')
    assert model['fit']['alpha']==best.alpha
    assert model['fit']['n_cases']==len(f['development'])
    assert model['fit']['n_rows']>model['fit']['n_cases']
    assert model['view'].form=='linear' and model['view'].splines=={}
    assert all(not name.startswith('spline__') for name in model['fit']['names'])
    assert len(model['fit']['time_names'])==2
    predicted=pd.read_parquet(tmp_path/'predictions.parquet')
    assert predicted.case_id.tolist()==f['test_evaluation'].case_id.tolist()
    s=predicted.filter(like='s_').to_numpy()
    assert s.shape==(120,90) and np.isfinite(s).all()
    assert ((s>=0)&(s<=1)).all() and (np.diff(s,axis=1)<=1e-12).all()
    assert fit_task(f,cfg,options,tmp_path)==receipt
    assert read_task(tmp_path)==receipt
    (tmp_path/'scores.csv').write_text('corrupted')
    with pytest.raises(ValueError,match='artifact'):
        read_task(tmp_path)


def test_fit_failure_does_not_silently_remove_a_memory_blocked_penalty(tmp_path,monkeypatch):
    from court_survival.ph import linear_time_varying as module
    def reject(*args,**kwargs):
        raise ValueError('Insufficient available memory for exact PHReg design')
    monkeypatch.setattr(module,'_fit',reject)
    with pytest.raises(MemoryError):
        module.fit_task(frames(),dict(support={}),settings(dict(alphas=[.1])),tmp_path)
    assert not (tmp_path/'receipt.json').exists()


def test_four_way_report_does_not_mislabel_spline_tv_as_linear_tv(tmp_path):
    from court_survival.ph.factorial_report import render_comparison, REQUESTED
    comparison = pd.DataFrame([dict(day=day,arm='process',formulation=model,ibs=.1+i*.01,
        harrell_c=.7,uno_c=.71,auc=.8,n=120) for day in (15,30,45,60)
        for i,model in enumerate((*REQUESTED,'form_linear'))])
    contrasts=pd.DataFrame([dict(day=day,kind='time_in_linear',delta_ibs=.01,lower=-.01,upper=.02,supported=True)
                            for day in (15,30,45,60)])
    result=render_comparison(dict(comparison=comparison,contrasts=contrasts),tmp_path)
    assert len(result['requested'])==16 and len(result['factorial'])==16
    assert 'Time-varying only (linear)' in result['requested'].Model.tolist()
    assert 'Splines + time variation' in result['requested'].Model.tolist()
    assert result['figure'].is_file()
    np.testing.assert_allclose(result['requested'].loc[result['requested'].Model.eq('Time-varying only (linear)'),'IBS'],.12)


def test_notebook_imports_linear_tv_helpers_without_implicit_refit():
    import ast
    import nbformat
    from court_survival.runtime import ROOT
    notebook=nbformat.read(ROOT/'code/notebooks/04_cox_ph_assumptions.ipynb',as_version=4)
    trees=[ast.parse(c.source) for c in notebook.cells if c.cell_type=='code']
    nodes=[n for tree in trees for n in ast.walk(tree)]
    flags=[n.value for n in nodes if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='TIME_ONLY_REFIT']
    assert len(flags)==1 and ast.literal_eval(flags[0]) is False
    assert not any(isinstance(n,(ast.FunctionDef,ast.ClassDef)) for n in nodes)
    calls=[n for tree in trees for statement in tree.body if isinstance(statement,ast.If)
           and isinstance(statement.test,ast.Name) and statement.test.id=='TIME_ONLY_REFIT'
           for n in ast.walk(statement) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run_linear_tv_study']
    assert len(calls)==1
