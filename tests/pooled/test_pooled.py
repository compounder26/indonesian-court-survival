from copy import deepcopy
import numpy as np
import pandas as pd

from court_survival.pooled.training import expanded_config, planned_tasks, select_cohort, resource_plan


def test_task_plan_covers_every_combination_except_complete_process_day0():
    tasks = planned_tasks()
    assert len(tasks) == 23 and len(set(tasks)) == 23
    assert all(t[2] == "full" for t in tasks)
    assert sum(t[3] == "cox" for t in tasks) == 9
    assert sum(t[2] == "full" and t[3] == "km" for t in tasks) == 5
    assert not any(t[0] == "complete_case" and t[1] == 0 and t[4] == "process" for t in tasks)
    assert sum(t[3] == "rsf" for t in tasks) == 9


def test_context_includes_province_class_and_complete_day0_uses_only_context():
    cfg = expanded_config()
    cfg.pop("input_format", None)  # This fixture exercises source-stage membership.
    assert {"province", "court_class", "court_name", "case_classification"} == set(cfg["features"]["context"])
    assert len(cfg["features"]["process"]) == 8
    fields = [f for fs in cfg["features"].values() for f in fs]
    frame = pd.DataFrame({f: [1., 1., 1.] for f in fields})
    frame["origin_days"] = 0; frame["court_type"] = "PA"
    frame.loc[0, "province"] = np.nan; frame.loc[1, "first_hearing_setting_delay_days"] = np.nan
    assert list(select_cohort(frame, "complete_case", 0, cfg).index) == [1, 2]
    frame["origin_days"] = 15
    frame['event'] = True
    frame['observed_before_end__first_hearing_setting_delay_days'] = False
    assert list(select_cohort(frame, "complete_case", 15, cfg).index) == [2]
    import pytest
    with pytest.raises(ValueError):
        select_cohort(frame, "original", 15, cfg)


def test_worker_plan_reserves_ram_and_prevents_nested_cpu_oversubscription():
    plan = resource_plan(32, 10 * 2**30, 40)
    assert 1 <= plan["workers"] <= 4
    assert plan["workers"] * plan["threads_per_worker"] <= 32
    assert plan["workers"] * plan["estimated_worker_budget_bytes"] <= 10 * 2**30 * .7


def test_zero_predictor_models_are_explicit_baselines_not_failed_fits():
    from scipy import sparse
    from court_survival.pooled.training import fit_matrix,predict_matrix,coefficient_tables
    from types import SimpleNamespace
    frame=pd.DataFrame({"event":[True,False,True,True]*20,"residual_days":np.arange(1,81,dtype=float)})
    x=sparse.csr_matrix((len(frame),0))
    for family,parameter in [("cox",.01),("rsf",5)]:
        fit=fit_matrix(x,frame,family,parameter,1)
        predictions=predict_matrix(fit,family,x,[5,10,30])
        assert predictions.shape==(80,3) and np.isfinite(predictions).all()
        np.testing.assert_allclose(predictions,np.broadcast_to(predictions[0],predictions.shape))
        if family!="rsf":
            summary=coefficient_tables(fit,[],family,SimpleNamespace())
            assert list(summary["features"].columns)[:2]==["source_feature","df"]
            assert "nominal_p" in summary["features"]


def test_small_expanded_pipeline_saves_full_only_and_matching_evaluation(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    from court_survival.pooled import training as mod
    from court_survival.runtime import sha256
    from court_survival.pooled.encoding import CONTEXT, PROCESS
    rng = np.random.default_rng(903)
    n = 600
    index = np.arange(n)
    category = rng.integers(0, 3, n)
    latent = np.maximum(1, np.ceil(rng.weibull(1.4,n) * 20 * np.exp(category*.8)))
    censor = rng.integers(35, 100, n)
    frame = pd.DataFrame({"case_id":index.astype(str), "court_type":np.where(index%2,"PA","PN"),
        "court_name":[f"Court {i%8}" for i in index], "province":[f"Province {i%2}" for i in index],
        "court_class":"I", "case_classification":[f"Class {c}" for c in category],
        "registration_date":pd.Timestamp("2026-01-01"), "origin_days":30,
        "partition":np.resize(["train"]*7+["tune"]*2+["test"],n),
        "residual_days":np.minimum(latent,censor), "event":latent<=censor})
    frame["population_group"]=frame.court_type+"|first_instance"
    for field in PROCESS:
        frame[field]=rng.poisson(3,n).astype(float)
    cfg=mod.expanded_config()
    cfg["models"].update(cox_penalties=[.01],rsf_leaf_sizes=[5],rsf_trees=3,rsf_max_samples=100)
    cfg["analysis_settings"]["target"].update(windows=[30],diagnostic_window=30)
    cfg["analysis_settings"]["cox_grid"].update(l1_ratio=[.5],alpha_min=.01,alpha_max=.1,n_alphas=2)
    cfg["analysis_settings"]["rsf_grid"].update(min_samples_leaf=[5],max_features=["sqrt"],max_samples=[100])
    cfg["metrics"]["bootstrap_replicates"]=2
    cfg["resources"]["bootstrap_replicates"]=2
    monkeypatch.setattr(mod,"expanded_config",lambda:cfg)
    monkeypatch.setattr(mod,"OUT",tmp_path/"outputs")
    path=tmp_path/"input.parquet";frame.to_parquet(path,index=False)
    base=dict(input=str(path),input_sha256=sha256(path),scope="complete_case",origin=30,arm="process",
        prepared=str(tmp_path/"prepared"),threads=1,experiment_signature="test")
    mod.prepare_encoding(base)
    # Real isolated Python workers share the same effective settings/input and
    # persist each candidate independently, allowing a failed run to resume.
    import json
    config_path=tmp_path/"effective_config.json"
    config_path.write_text(json.dumps(cfg),encoding="utf8")
    with monkeypatch.context() as patch:
        patch.setenv("COURTS_POOLED_CONFIG",str(config_path))
        patch.setattr(mod,"TEMP",tmp_path/"candidate-cache")
        job=dict(base,family="cox",threads=2)
        candidate_rows=list(mod.parallel_cox_candidates(job,.5,[.1,.01],[.1,.01],[],0))
        assert len(candidate_rows)==2 and all(r["status"]=="complete" for r in candidate_rows)
        assert all(np.isfinite(r["ibs_30"]) for r in candidate_rows)
        phase_files=list((tmp_path/'candidate-cache').rglob('*.ready.json'))
        assert len(phase_files)==2
        assert all(json.loads(p.read_text('utf8'))['reservation_bytes']>0 for p in phase_files)
        # Resource observation must preserve native numerical results.
        from joblib import load
        from scipy import sparse
        from court_survival.pooled.cox import fit_cox_path
        from court_survival.pooled.dataset import pooled_frames
        from court_survival.pooled.metrics import score_ibs_windows
        encoder=load(Path(base['prepared'])/'train_encoder.joblib')
        x=sparse.load_npz(Path(base['prepared'])/'train.npz')[:,encoder.indices_]
        xt=sparse.load_npz(Path(base['prepared'])/'tune_evaluation.npz')[:,encoder.indices_]
        frames=pooled_frames(frame,30,cfg)
        native=fit_cox_path(x,frames['train'].event,frames['train'].residual_days,[.1],l1_ratio=.5)[0]
        query=np.arange(1,31)
        expected=score_ibs_windows(frames['tune_evaluation'],frames['tune_evaluation'],
            mod.predict_matrix(native,'cox',xt,query),query,[30],cfg)[30]['ibs']
        observed=next(r['ibs_30'] for r in candidate_rows if r['alpha']==.1)
        assert abs(expected-observed)<1e-12
        def no_repeat(*args,**kwargs):raise AssertionError("Cached candidate process repeated")
        patch.setattr(mod.subprocess,"run",no_repeat)
        repeated=list(mod.parallel_cox_candidates(job,.5,[.1,.01],[.1,.01],[],0))
        assert sorted(repeated,key=lambda r:r['candidate'])==sorted(candidate_rows,key=lambda r:r['candidate'])
        # Interruption after a new result changed the combined CSV: recover the
        # audited baseline, then replay the verified isolated result without fit.
        partial=tmp_path/'partial';partial.mkdir()
        ordered=sorted(candidate_rows,key=lambda r:r['candidate'])
        pd.DataFrame(ordered[:1]).to_csv(partial/'candidates.csv',index=False)
        (partial/'validation_support.csv').write_text('supported\nTrue\n',encoding='utf8')
        checkpoint=dict(candidates_sha256=sha256(partial/'candidates.csv'),
            validation_support_sha256=sha256(partial/'validation_support.csv'),
            prepared_receipt_sha256=sha256(Path(base['prepared'])/'receipt.json'))
        mod.resumed_candidate_rows(partial,checkpoint,Path(base['prepared']))
        pd.DataFrame(ordered).to_csv(partial/'candidates.csv',index=False)
        restored=mod.resumed_candidate_rows(partial,checkpoint,Path(base['prepared']))
        replayed=list(mod.parallel_cox_candidates(job,.5,[.01],[.1,.01],restored,0))
        assert len(restored)==1 and replayed==ordered[1:]
    # Forest fitting must not depend on a prior Cox selection or fit.
    for family in ("rsf","cox"):
        mod.fit_worker(dict(base,family=family))
        r=mod.checked_receipt(mod.directory_for(("complete_case",30,"full",family,"process")))
        assert r["status"]=="complete" and r["scoring_n"]==60
        assert set(r["model"]["preprocessing"]["source_features"])==set(CONTEXT+PROCESS)
        assert "selection" not in r
        assert not mod.directory_for(("complete_case",30,"reduced",family,"process")).exists()
        with monkeypatch.context() as patch:
            def no_data_reload(*args,**kwargs):raise AssertionError('Verified fit reloaded all cohort frames')
            patch.setattr(pd,'read_parquet',no_data_reload)
            mod.fit_worker(dict(base,family=family))
    # A partial numerical retry reuses audited validation scores, then refits
    # development without silently running a different validation search.
    controller=mod.controller_directory(("complete_case",30,"full","cox","process"))
    resume=dict(complete=False,input_sha256=sha256(path),
        candidates_sha256=sha256(controller/"candidates.csv"),
        validation_support_sha256=sha256(controller/"validation_support.csv"),
        prepared_receipt_sha256=sha256(Path(base["prepared"])/"receipt.json"))
    from court_survival.pooled import metrics
    def no_rescoring(*args,**kwargs):
        raise AssertionError("Verified validation candidates should not be scored again")
    with monkeypatch.context() as patch:
        patch.setattr(metrics,"score_ibs_windows",no_rescoring)
        mod.fit_worker(dict(base,family="cox",experiment_signature="resumed",refit=True,numerical_resume=resume))
    # The expanded evaluator consumes exactly the same saved predictions/metadata.
    mod.fit_worker(dict(base,family="km",arm="context"))
    selected=[t for t in mod.planned_tasks() if t[:2]==("complete_case",30) and (t[4]=="process" or t[3]=="km")]
    monkeypatch.setattr(mod,"planned_tasks",lambda:selected)
    mod.evaluation_worker(dict(base,spec="full"))
    receipt_path = mod.OUT/"evaluation/complete_case/s30/full/evaluation_receipt.json"
    before_resume = receipt_path.read_bytes()
    mod.evaluation_worker(dict(base,spec="full"))
    assert receipt_path.read_bytes() == before_resume
    score=pd.read_csv(mod.OUT/"evaluation/complete_case/s30/full/scorecard.csv")
    assert set(score.loc[score.evaluation_group.eq("ALL"),"family"])=={"cox","rsf","km","random"}
def test_day_zero_lasso_iteration_budget_rejects_native_partial_fit():
    import pytest
    from sksurv.linear_model.coxnet import call_fit_coxnet
    from court_survival.pooled import training

    options = dict(alpha=1e-5, l1_ratio=1.0)
    assert training.cox_candidate_iteration_limit(0, "context", options) == 1200
    assert training.cox_candidate_iteration_limit(15, "context", options) is None
    assert training.cox_candidate_iteration_limit(0, "context", dict(options, l1_ratio=.5)) is None
    assert training.cox_candidate_iteration_limit(0, "context", dict(options, alpha=3.1622776601683795e-5)) is None

    x = np.asfortranarray(np.linspace(-1, 1, 40).reshape(-1, 1))
    duration = np.arange(40, 0, -1, dtype=float)
    events = np.ones(40, dtype=np.uint8)
    args = (x, duration, events, np.ones(1), np.array([1e-5]), False, .0001, 1., 100000, 1e-9, False)
    with pytest.raises(training.CoxIterationLimit):
        training.call_native_cox_with_limit(call_fit_coxnet, 1, args, {})

