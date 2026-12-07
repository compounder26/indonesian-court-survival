import json
import numpy as np
from court_survival.runtime import ROOT


def test_cli_all_feature_candidate_has_float_semantics():
    cfg=json.loads((ROOT/"config/expanded_pooled.json").read_text("utf8"))
    options=cfg["analysis_settings"]["rsf_grid"]["max_features"]
    assert isinstance(options[-1],float) and options[-1]==1.0


def test_native_early_stop_does_not_skip_requested_alphas(monkeypatch):
    from court_survival.pooled import cox
    calls=[]
    class EarlyStop:
        def __init__(self,**options):self.options=options
        def fit(self,x,y):
            calls.append(self.options["alphas"])
            self.alphas_=np.asarray(self.options["alphas"][:1])
            self.coef_=np.zeros((x.shape[1],1))
            return self
    monkeypatch.setattr(cox,"CoxnetSurvivalAnalysis",EarlyStop)
    result=cox.fit_cox_path(np.ones((4,2)),[1,0,1,1],[1,2,3,4],[1,.1,.01])
    assert [fit["alpha"] for fit in result]==[1,.1,.01]
    assert calls==[[1,.1,.01],[.1],[.01]]


def test_development_selection_skips_infeasible_settings_and_keeps_validation_order():
    from court_survival.pooled.training import choose_development_fit
    candidates=[dict(candidate=i,alpha=a,l1_ratio=1.,supported_30=True,supported_60=True,
        ibs_30=s,ibs_60=s) for i,(a,s) in enumerate([(1e-6,.1),(.001,.11),(.1,.2)])]
    calls=[]
    def fit(options):
        calls.append(options['alpha'])
        if options['alpha']==1e-6:raise ArithmeticError('weights too large')
        return dict(ok=True)
    failed={}
    result=choose_development_fit(candidates,30,'cox',fit,failed)
    assert result['options']['alpha']==.001 and result['validation_rank']==2
    assert len(result['failures'])==1
    again=choose_development_fit(candidates,60,'cox',fit,failed)
    assert again['validation_rank']==2 and calls==[1e-6,.001,.001]


def test_resume_checkpoint_rejects_changed_scientific_producers(monkeypatch):
    from court_survival.pooled import training as t
    import pytest
    sources={'encoding.py':'a','training.py':'old','report.py':'old'}
    checkpoint=dict(prior_config={'grid':1},prior_source_sha256=sources,critical_functions={'fit':'same'})
    monkeypatch.setattr(t,'critical_functions',lambda:{'fit':'same'})
    previous=dict(numerical_retry_checkpoint=checkpoint)
    changed=dict(sources,**{'training.py':'new','report.py':'new'})
    assert t.verified_numerical_resume(previous,{'grid':1},changed)==checkpoint
    with pytest.raises(ValueError):t.verified_numerical_resume(previous,{'grid':2},changed)
    with pytest.raises(ValueError):t.verified_numerical_resume(previous,{'grid':1},dict(changed,**{'encoding.py':'different'}))


def test_native_initialization_paths_are_short_and_use_only_successful_stronger_grid_values():
    from court_survival.pooled.training import cox_initialization_path
    grid=np.geomspace(1e-6,1.,25)[::-1]
    targets=list(grid[-2:])
    successful=list(grid[:-2])
    path=cox_initialization_path(grid,targets,successful)
    assert len(path)==5 and path[-2:]==targets
    assert path[:3]==list(grid[-5:-2])
    assert cox_initialization_path(grid,list(grid[:4]),[])==list(grid[:4])


def test_single_target_initialization_includes_strong_start_and_grid_bridges():
    from court_survival.pooled.training import cox_initialization_path
    grid=np.geomspace(1e-6,1.,25)[::-1]
    successful=list(grid[grid>1e-4])
    path=cox_initialization_path(grid,[1e-4],successful,strong_start=True)
    assert len(path)==5 and path[0]==1 and path[-2]==successful[-1] and path[-1]==1e-4
    assert path==sorted(path,reverse=True)
    assert all(a in successful for a in path[:-1])


def test_changed_grid_gets_fresh_fit_when_refit_is_authorized(monkeypatch):
    from court_survival.pooled import training as t
    import pytest
    sources={'encoding.py':'same','training.py':'current'}
    checkpoint=dict(prior_config={'grid':1},prior_source_sha256=sources,critical_functions={'fit':'same'})
    monkeypatch.setattr(t,'critical_functions',lambda:{'fit':'same'})
    previous=dict(numerical_retry_checkpoint=checkpoint)
    assert t.numerical_resume_for_run(previous,{'grid':2},sources,refit=True)=={}
    with pytest.raises(ValueError):t.numerical_resume_for_run(previous,{'grid':2},sources,refit=False)


def test_saved_diagnostic_window_uses_recorded_fit_configuration(tmp_path,monkeypatch):
    from court_survival.pooled import training as t
    import pytest
    monkeypatch.setattr(t,'OUT',tmp_path)
    cfg=dict(analysis_settings=dict(target=dict(diagnostic_window=180)))
    (tmp_path/'receipt.json').write_text(json.dumps(dict(status='complete',config=cfg)),encoding='utf8')
    assert t.fitted_config()==cfg
    assert t.directory_for(('complete_case',30,'full','cox','context')).name=='window_180'
    assert t.directory_for(('complete_case',30,'full','cox','context',60)).name=='window_60'
    (tmp_path/'receipt.json').write_text(json.dumps(dict(status='running',config=cfg)),encoding='utf8')
    with pytest.raises(ValueError,match='complete'):t.fitted_config()


def test_forest_reservation_counts_one_live_ensemble_and_real_time_axis():
    from court_survival.pooled.training import forest_memory_reservation
    cfg=dict(analysis_settings=dict(rsf_grid=dict(max_samples=[5000,10000],min_samples_leaf=[5,20,50])),
        models=dict(rsf_trees=200))
    reservation=forest_memory_reservation(cfg,300)
    assert 3.5*2**30<reservation<4.5*2**30
    assert forest_memory_reservation(cfg,500)>reservation
    assert reservation+6.43*2**30<13.13*2**30


def test_native_workers_share_cpu_budget_and_reserve_cox_candidate_processes():
    from court_survival.pooled.training import worker_threads
    assert worker_threads(dict(kind='fit',family='cox'),32)==3
    assert worker_threads(dict(kind='fit',family='rsf'),32)==8
    assert worker_threads(dict(kind='fit',family='rsf'),2)==2
    assert worker_threads(dict(kind='prepare'),32)==4


def test_cox_candidate_admission_reserves_three_dense_preprocessing_designs():
    import pytest
    from court_survival.pooled.training import cox_candidate_processes
    metadata=dict(fit_n=283673,effective_features=list(range(766)))
    count,reservation=cox_candidate_processes(3,metadata,15*2**30)
    assert count==2 and reservation>5*2**30
    assert cox_candidate_processes(3,metadata,8*2**30)[0]==1
    with pytest.raises(MemoryError):cox_candidate_processes(3,metadata,2*2**30)


def test_candidate_resume_replays_immutable_audit_baseline_after_new_rows(tmp_path,monkeypatch):
    import pandas as pd
    from court_survival.pooled import training as t
    from court_survival.runtime import sha256
    monkeypatch.setattr(t,'TEMP',tmp_path/'cache')
    controller=tmp_path/'controller';controller.mkdir()
    prepared=tmp_path/'prepared';prepared.mkdir()
    (prepared/'receipt.json').write_text('{}',encoding='utf8')
    pd.DataFrame([dict(candidate=0,alpha=.1,ibs_30=.12)]).to_csv(controller/'candidates.csv',index=False)
    (controller/'validation_support.csv').write_text('supported\nTrue\n',encoding='utf8')
    resume=dict(candidates_sha256=sha256(controller/'candidates.csv'),
        validation_support_sha256=sha256(controller/'validation_support.csv'),prepared_receipt_sha256=sha256(prepared/'receipt.json'))
    first=t.resumed_candidate_rows(controller,resume,prepared)
    pd.DataFrame(first+[dict(candidate=1,alpha=.01,ibs_30=.11)]).to_csv(controller/'candidates.csv',index=False)
    assert t.resumed_candidate_rows(controller,resume,prepared)==first


def test_cox_memory_admission_releases_only_completed_preprocessing_reservations():
    from court_survival.pooled.training import cox_can_launch
    gb=2**30;peak=5.36*gb
    starting=[dict(rss=0,reservation=peak)]*2
    assert not cox_can_launch(13*gb,peak,starting)
    optimizing=[dict(rss=2.27*gb,reservation=3*gb)]*2
    assert cox_can_launch(8.5*gb,peak,optimizing)
    assert not cox_can_launch(5*gb,peak,optimizing)
