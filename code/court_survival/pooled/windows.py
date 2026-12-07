"""Evaluate separately tuned winners on matched cohorts and four fixed windows."""
import json
import gc
import numpy as np
import pandas as pd
from sksurv.metrics import cumulative_dynamic_auc, concordance_index_ipcw
from sksurv.exceptions import NoComparablePairException
from ..runtime import ROOT, sha256, write_json
from .metrics import prepare_brier, brier_curve, survival_target, _calibration
from .comparisons import paired_curve_bootstrap
from .followup import _harrell
from .utils import signature

MODEL_KEYS=["scope","origin_days","specification","family","arm","tuning_window_days"]
SCORE_KEYS=MODEL_KEYS+["evaluation_window_days","evaluation_group"]


def load_curves(task, test, evaluation, times):
    from .training import directory_for, checked_receipt
    directory=directory_for(task)
    receipt=checked_receipt(directory)
    if receipt is None:raise ValueError(f"Incomplete saved model: {task}")
    columns=[f"s_{int(t)}" for t in times]
    table=pd.read_parquet(directory/"survival.parquet",columns=["case_id"]+columns)
    if not table.case_id.is_unique or set(table.case_id)!=set(test.case_id):
        raise ValueError("Saved curve case identifiers differ from canonical test rows")
    saved=pd.read_parquet(directory/"predictions.parquet")
    from .scoring import align_horizon_predictions
    scalar=align_horizon_predictions(test,saved)
    ordered=table.set_index("case_id").reindex(test.case_id)
    if 30 in times:
        np.testing.assert_allclose(ordered["s_30"],scalar,rtol=1e-10,atol=1e-12)
    return ordered.reindex(evaluation.case_id).to_numpy(float)


def evaluate_windows(cfg, scope, origin, rows, frames):
    from .training import OUT, directory_for, checked_receipt, planned_models
    windows=cfg["analysis_settings"]["target"]["windows"]
    times=np.arange(1,max(windows)+1,dtype=float)
    tasks=[t for t in planned_models(cfg) if t[:2]==(scope,origin)]
    directory=OUT/"evaluation"/scope/f"s{origin}"/"full"
    directory.mkdir(parents=True,exist_ok=True)
    bindings={str(directory_for(t).relative_to(ROOT)):sha256(directory_for(t)/"receipt.json") for t in tasks}
    producers={name:sha256(ROOT/"code/court_survival"/name) for name in
        ("pooled/windows.py","pooled/comparisons.py","pooled/metrics.py","pooled/dataset.py","pooled/settings.py")}
    current=signature(dict(tasks=bindings,producers=producers,cfg=cfg,cohort=frames["inventory"].to_dict("records")))
    receipt_path=directory/"evaluation_receipt.json"
    if receipt_path.exists():
        old=json.loads(receipt_path.read_text("utf8"))
        if old.get("signature")==current and old.get("status")=="complete":
            if all(sha256(directory/name)==digest for name,digest in old["artifacts"].items()):return old
    test=frames["test"].sort_values("case_id").reset_index(drop=True)
    evaluation=frames["test_evaluation"].sort_values("case_id").reset_index(drop=True)
    groups={name:evaluation if name=="ALL" else evaluation.loc[evaluation.court_type.eq(name)]
            for name in ["ALL"]+cfg["populations"]}
    prepared={name:prepare_brier(frame,frame,times,cfg) for name,frame in groups.items() if len(frame)}
    scores,daily,calibration,support,contrasts,bands,errors=[],[],[],[],[],[],[]
    km_task=next(t for t in tasks if t[3]=="km")
    km=load_curves(km_task,test,evaluation,times)
    for name,p in prepared.items():
        support.append(p[2].assign(origin_days=origin,evaluation_group=name))
    for h in windows:
        selected=[t for t in tasks if t[5]==h]+[km_task,(scope,origin,"full","random","context",0)]
        vectors={}
        for task in selected:
            matrix=(km if task[3]=="km" else np.full_like(km,.5) if task[3]=="random" else load_curves(task,test,evaluation,times))
            family,arm=task[3:5]
            keys=dict(zip(MODEL_KEYS,task),evaluation_window_days=h)
            vectors[(family,arm)]=matrix
            for name,p in prepared.items():
                frame=groups[name]
                mask=evaluation.case_id.isin(frame.case_id).to_numpy()
                probability=matrix[mask]
                curve=brier_curve(frame,frame,probability,times,cfg,prepared=p)
                selected_curve=curve.loc[curve.time.le(h)]
                valid=bool(selected_curve.supported.all())
                score=dict(keys,evaluation_group=name,n=len(frame),n_courts=frame[["court_type","court_name"]].drop_duplicates().shape[0],
                    ibs_start=1,ibs_end=h,integrated_brier=float(np.trapezoid(selected_curve.brier,selected_curve.time)/(h-1)) if valid else np.nan,
                    supported_ibs=valid,brier=float(curve.loc[curve.time.eq(h),"brier"].iloc[0]),
                    auc=np.nan,uno_c=np.nan,harrell_c=_harrell(frame,1-probability[:,h-1],tau=h),
                    reason=";".join(selected_curve.loc[~selected_curve.supported,"reason"].unique()))
                y=survival_target(frame)
                if valid:
                    try:
                        yc=y.copy();yc["event"][yc["time"]>h]=False
                        score["auc"]=float(cumulative_dynamic_auc(y,yc,1-probability[:,h-1],[h])[0][0])
                    except (ValueError,ZeroDivisionError) as exc:
                        errors.append(dict(keys,evaluation_group=name,metric="auc",error=str(exc)))
                    try:score["uno_c"]=float(concordance_index_ipcw(y,y,1-probability[:,h-1],tau=h)[0])
                    except (ValueError,ZeroDivisionError,NoComparablePairException) as exc:
                        errors.append(dict(keys,evaluation_group=name,metric="uno_c",error=str(exc)))
                scores.append(score)
                daily.append(curve.assign(**keys,evaluation_group=name))
                for u in cfg["analysis_settings"]["target"]["report_horizons"]:
                    if u<=times[-1]:
                        calibration.append(_calibration(y,1-probability[:,u-1],u).assign(**keys,evaluation_group=name))
            print(f"Scored day{origin}, tuning window 1-{h}: {family}/{arm}",flush=True)
        for family in ("cox","rsf"):
            if (family,"process") not in vectors or (family,"context") not in vectors:continue
            for name,p in prepared.items():
                frame=groups[name]
                mask=evaluation.case_id.isin(frame.case_id).to_numpy()
                # A subgroup with an unsupported exact window stays unavailable.
                if not p[2].loc[p[2].time.le(h),"supported"].all():
                    contrasts.append(dict(scope=scope,origin_days=origin,family=family,evaluation_group=name,
                        tuning_window_days=h,evaluation_window_days=h,delta_ibs=np.nan,lower=np.nan,upper=np.nan,
                        supported=False,reason="unsupported_exact_window",n=len(frame)))
                    continue
                result=paired_curve_bootstrap(frame,vectors[(family,"context")][mask,:h],
                    vectors[(family,"process")][mask,:h],times[:h],cfg,window=h)
                keys=dict(scope=scope,origin_days=origin,family=family,evaluation_group=name,
                    tuning_window_days=h,evaluation_window_days=h)
                contrasts.append(dict(keys,**result["summary"]))
                bands.append(result["daily"].assign(**keys))
        del vectors
        gc.collect()
    tables={"scorecard.csv":pd.DataFrame(scores),"window_daily.csv":pd.concat(daily,ignore_index=True),
        "window_support.csv":pd.concat(support,ignore_index=True),
        "calibration.csv":pd.concat(calibration,ignore_index=True),"paired_ibs.csv":pd.DataFrame(contrasts),
        "paired_brier_daily.csv":pd.concat(bands,ignore_index=True) if bands else pd.DataFrame(),
        "errors.csv":pd.DataFrame(errors,columns=MODEL_KEYS+["evaluation_window_days","evaluation_group","metric","error"])}
    for name,table in tables.items():table.to_csv(directory/name,index=False)
    receipt=dict(status="complete",signature=current,task_receipts=bindings,producer_sha256=producers,
        windows=windows,lower_bound=1,tuning_policy="separate_windows",scope=scope,origin_days=origin,
        cohort_policy="same retained, represented-court test cases for every model/window; positive follow-up; censoring retained",
        metric_policy="IBS probability error supported independently of AUC/concordance; exact window, no silent truncation",
        artifacts={name:sha256(directory/name) for name in tables})
    write_json(receipt_path,receipt)
    return receipt
