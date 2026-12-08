"""Retained-cohort pooled training at days 0, 15, 30, 45 and 60.

Fit and evaluate native scikit-survival Coxnet and forests with KM references.
Batch orchestration lives here to keep the analysis notebook short.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED, as_completed
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from ..runtime import ROOT, configure_environment, load_pooled_config as load_config, sha256, write_json

OUT = ROOT / "outputs/expanded_pooled"
TEMP = ROOT / ".cache/expanded-pooled"
ORIGINS = (0, 15, 30, 45, 60)
FAMILIES = ("cox", "rsf")
KEYS = ["scope", "origin_days", "specification", "family", "arm"]
DAY_ZERO_LASSO_BUDGET = {
    "origin_days": 0,
    "arm": "context",
    "l1_ratio": 1.0,
    "alphas": [1.778279410038923e-5, 1e-5, 5.623413251903491e-6,
               3.162277660168379e-6, 1.778279410038923e-6, 1e-6],
    "max_iter": 1200,
}


def expanded_config(settings=None):
    from .settings import resolve_settings, alpha_grid
    effective = os.environ.get("COURTS_POOLED_CONFIG")
    if effective and settings is None:
        return json.loads(Path(effective).read_text("utf-8"))
    cfg = load_config()
    cfg.update(json.loads((ROOT / "config/expanded_pooled.json").read_text("utf-8")))
    from ..data.replication import use_replication_inputs
    if use_replication_inputs():
        cfg["input_format"] = "replication_parquet"
        del cfg["_source_root"], cfg["_study_root"]
    resolved = resolve_settings(settings if settings is not None else cfg.get("analysis_settings"))
    cfg["analysis_settings"] = resolved
    cfg["models"]["cox_penalties"] = list(map(float, alpha_grid(resolved)))
    cfg["models"]["rsf_trees"] = resolved["rsf_trees"]
    cfg["metrics"].update(days=list(range(1,max(resolved["target"]["windows"])+1)),
        primary_horizon=resolved["target"]["diagnostic_window"])
    return cfg


def arms(scope, origin):
    return ("context",) if scope == "complete_case" and origin == 0 else ("context", "process")


def planned_tasks():
    return [(scope, day, spec, family, arm)
        for scope in ("complete_case",) for day in ORIGINS
        for family, arm in [("km", "context")] + [(f, a) for a in arms(scope, day) for f in FAMILIES]
        for spec in ("full",)]


def planned_models(cfg=None):
    cfg = expanded_config() if cfg is None else cfg
    windows = cfg["analysis_settings"]["target"]["windows"]
    return [task+(window,) for task in planned_tasks()
            for window in ([0] if task[3]=="km" else windows)]


def controller_directory(task):
    scope, day, spec, family, arm = task[:5]
    return OUT / scope / "tasks" / f"POOLED_s{day}" / f"{family}_{arm}" / spec


def directory_for(task):
    directory = controller_directory(task)
    if task[3]=="km":return directory
    if len(task)>5:
        window=task[5]
    else:
        try:cfg=fitted_config()
        except (FileNotFoundError,ValueError):cfg=expanded_config()
        window=cfg["analysis_settings"]["target"]["diagnostic_window"]
    return directory/f"window_{window}"


def fitted_config():
    receipt=json.loads((OUT/"receipt.json").read_text("utf8"))
    if receipt.get("status")!="complete":raise ValueError("A complete saved fit is required")
    return receipt["config"]


def select_cohort(rows, scope, origin, cfg=None):
    if scope != "complete_case":
        raise ValueError("Only the retained cohort (internal scope complete_case) is supported")
    cfg = expanded_config() if cfg is None else cfg
    from .cohort import classify_cohort
    selected = rows.loc[rows.origin_days.eq(origin)].copy()
    if cfg.get("input_format") == "replication_parquet":
        # The export has already applied membership and preserved the original missing X.
        return selected
    membership = classify_cohort(selected, cfg)
    selected["retention_reason"] = membership.retention_reason
    return selected.loc[membership.retained].copy()


def resource_plan(cpus, available_bytes, jobs):
    budget = 1536 * 2**20
    workers = min(jobs, 6, max(1, int(available_bytes * .65 // budget)), max(1, cpus // 2))
    return dict(workers=workers, threads_per_worker=max(1, cpus // workers), cpu_limit=cpus,
        available_ram_bytes=int(available_bytes), estimated_worker_budget_bytes=budget, memory_fraction=.65)


def forest_memory_reservation(cfg,n_times):
    # One ensemble is live: candidate/development replacements release the old fit.
    grid=cfg["analysis_settings"]["rsf_grid"]
    nodes=2*max(grid["max_samples"])/min(grid["min_samples_leaf"])
    return int(nodes*cfg["models"]["rsf_trees"]*max(1,n_times)*16)+512*2**20


def worker_threads(job,free_cpus):
    limit=8 if job["kind"]=="fit" and job.get("family")=="rsf" else 4 if job["kind"]=="prepare" else 3 if job["kind"]=="fit" and job.get("family")=="cox" else 1
    return min(limit,max(1,free_cpus))


def safe(value):
    from .utils import _json_safe
    return _json_safe(value)


def signature(value):
    return hashlib.sha256(json.dumps(safe(value), sort_keys=True, default=str).encode()).hexdigest()


def source_binding():
    return {str(path.relative_to(ROOT)): sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))}


def critical_functions():
    """Bindings required before reusing an audited numerical-retry checkpoint."""
    import inspect
    from . import cox, metrics
    functions=dict(fit_cox_path=cox.fit_cox_path,fit_matrix=fit_matrix,predict_matrix=predict_matrix,
        prepare_brier=metrics.prepare_brier,brier_curve=metrics.brier_curve,
        score_ibs_windows=metrics.score_ibs_windows,select_cohort=select_cohort,
        prepare_encoding=prepare_encoding,save_task=save_task,expanded_config=expanded_config)
    return {name:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() for name,fn in functions.items()}


def verified_numerical_resume(previous,cfg,current_source):
    checkpoint=previous.get("numerical_retry_checkpoint")
    if not checkpoint:return {}
    if signature(cfg)!=signature(checkpoint["prior_config"]):
        raise ValueError("Numerical retry cannot reuse changed scientific settings")
    original=checkpoint["prior_source_sha256"]
    if set(original)!=set(current_source) or any(original[name]!=digest and Path(name).name not in
        {"training.py","report.py","display.py"} for name,digest in current_source.items()):
        raise ValueError("Numerical retry cannot reuse changed scientific producers")
    if checkpoint["critical_functions"]!=critical_functions():
        raise ValueError("Numerical retry cannot reuse changed candidate fitting/scoring functions")
    if checkpoint.get("resume_iteration_budget", DAY_ZERO_LASSO_BUDGET) != DAY_ZERO_LASSO_BUDGET:
        raise ValueError("Numerical retry cannot reuse a changed Coxnet iteration budget")
    return checkpoint


def numerical_resume_for_run(previous,cfg,current_source,*,refit):
    try:return verified_numerical_resume(previous,cfg,current_source)
    except ValueError:
        if refit:return {}
        raise


def candidate_options(row,family):
    if family=="cox":return dict(alpha=float(row["alpha"]),l1_ratio=float(row["l1_ratio"]))
    features=row["max_features"]
    if isinstance(features,str) and features not in ("sqrt","log2"):
        features=float(features) if "." in features else int(features)
    if features!=features:features=None
    return dict(min_samples_leaf=int(row["min_samples_leaf"]),max_features=features,max_samples=int(row["max_samples"]))


def cox_initialization_path(alphas,targets,successful,*,strong_start=False):
    """At most five native alphas, with successful stronger-grid anchors."""
    import numpy as np
    targets=list(map(float,targets))
    if not targets or len(targets)>5:raise ValueError("Native path batches require one to five targets")
    anchors=[float(a) for a in alphas if a>targets[0] and
        any(np.isclose(a,value,rtol=1e-10,atol=0) for value in successful)]
    if strong_start:
        if len(targets)!=1:raise ValueError("Strong-start paths require one new target")
        if len(anchors)>4:
            bridge=max(anchors[-1],anchors[0]/100)
            wanted=[anchors[0],bridge,np.sqrt(bridge*anchors[-1]),anchors[-1]]
            selected=[]
            for value in wanted:
                remaining=[a for a in anchors if a not in selected]
                selected.append(min(remaining,key=lambda a:abs(np.log(a/value))))
            anchors=sorted(selected,reverse=True)
        return anchors+targets
    room=5-len(targets)
    return (anchors[-room:] if room else [])+targets


class CoxIterationLimit(RuntimeError):
    def __init__(self, iterations, limit):
        self.iterations = int(iterations)
        super().__init__(f"Native Coxnet reached its {limit}-iteration candidate budget")


def cox_candidate_iteration_limit(origin, arm, options):
    policy = DAY_ZERO_LASSO_BUDGET
    if (origin == policy["origin_days"] and arm == policy["arm"]
            and options["l1_ratio"] == policy["l1_ratio"] and options["alpha"] in policy["alphas"]):
        return policy["max_iter"]
    return None


def call_native_cox_with_limit(native_call, limit, args, kwargs):
    from inspect import signature as call_signature

    bound = call_signature(native_call).bind(*args, **kwargs)
    bound.arguments["max_iter"] = limit
    result = native_call(*bound.args, **bound.kwargs)
    if result[-1] >= limit:
        raise CoxIterationLimit(result[-1], limit)
    return result


def cox_candidate_worker(job):
    """One native candidate in an isolated process; no shared CSV writes."""
    import numpy as np
    import pandas as pd
    from joblib import load
    from scipy import sparse
    from sklearn.exceptions import ConvergenceWarning
    from .cox import fit_cox_path
    from .dataset import pooled_frames
    from .metrics import prepare_brier,score_ibs_windows
    cfg=expanded_config();windows=cfg["analysis_settings"]["target"]["windows"]
    query=np.arange(1,max(windows)+1)
    frames=pooled_frames(pd.read_parquet(job["input"]),job["origin"],cfg)
    prepared=Path(job["prepared"]);checked_receipt(prepared)
    encoder=load(prepared/"train_encoder.joblib")
    x=sparse.load_npz(prepared/"train.npz")[:,encoder.indices_]
    xt=sparse.load_npz(prepared/"tune_evaluation.npz")[:,encoder.indices_]
    options=job["candidate_options"];row=dict(candidate=job["candidate_index"],**options,
        initialization_alphas=json.dumps(job["initialization_alphas"]))
    iteration_limit = cox_candidate_iteration_limit(job["origin"], job["arm"], options)
    if iteration_limit is not None:
        row["solver_max_iter"] = iteration_limit
    solver_iterations = 0
    print(f"Native Cox process {os.getpid()}: shape={x.shape}, options={options}",flush=True)
    # Observe memory after native preprocessing and apply the scoped budget.
    from sksurv.linear_model import coxnet as native_module
    native_call=native_module.call_fit_coxnet
    if job.get("native_ready") or iteration_limit is not None:
        def marked_native_call(*args,**kwargs):
            nonlocal solver_iterations
            if job.get("native_ready"):
                import psutil
                resident=psutil.Process().memory_info().rss
                buffers=max(512*2**20,64*len(frames["train"]))+2*len(frames["tune_evaluation"])*len(query)*8
                write_json(Path(job["native_ready"]),dict(signature=job["candidate_signature"],pid=os.getpid(),
                    reservation_bytes=resident+buffers))
            if iteration_limit is None:
                return native_call(*args, **kwargs)
            remaining = iteration_limit - solver_iterations
            try:
                result = call_native_cox_with_limit(native_call, remaining, args, kwargs)
            except CoxIterationLimit as exc:
                solver_iterations += exc.iterations
                raise CoxIterationLimit(solver_iterations, iteration_limit) from exc
            solver_iterations += int(result[-1])
            return result
        native_module.call_fit_coxnet=marked_native_call
    tick=time.monotonic()
    try:
        fits=fit_cox_path(x,frames["train"].event,frames["train"].residual_days,
            job["initialization_alphas"],l1_ratio=options["l1_ratio"])
        fit=next(f for f in fits if np.isclose(f["alpha"],options["alpha"],rtol=1e-10,atol=0))
        row["fit_seconds"]=time.monotonic()-tick;tick=time.monotonic()
        tune=frames["tune_evaluation"]
        support=prepare_brier(tune,tune,query,cfg)
        scores=score_ibs_windows(tune,tune,predict_matrix(fit,"cox",xt,query),query,windows,cfg,prepared=support)
        row.update(status="complete",error="",seconds=time.monotonic()-tick)
        for h,result in scores.items():row.update({f"ibs_{h}":result["ibs"],f"supported_{h}":result["supported"],f"reason_{h}":result["reason"]})
    except (ValueError, ArithmeticError, ConvergenceWarning, CoxIterationLimit) as exc:
        limited = isinstance(exc, CoxIterationLimit)
        row.update(status="iteration_limit" if limited else "failed", error=f"{type(exc).__name__}: {exc}",
                   seconds=None, fit_seconds=time.monotonic()-tick)
        reason = "iteration_limit" if limited else "candidate_failure"
        for h in windows:
            row.update({f"ibs_{h}": None, f"supported_{h}": False, f"reason_{h}": reason})
    finally:native_module.call_fit_coxnet=native_call
    if iteration_limit is not None:
        row["solver_iterations"] = solver_iterations or None
    result=Path(job["result"]);temporary=result.with_suffix(".tmp.json")
    write_json(temporary,safe(dict(signature=job["candidate_signature"],row=row,row_sha256=signature(row))))
    temporary.replace(result)


def cox_candidate_peak(metadata):
    # Native preprocessing can hold input, sorted C-order temporary and
    # Fortran output simultaneously, in addition to each process's frames.
    return 3*metadata["fit_n"]*max(1,len(metadata["effective_features"]))*8+512*2**20


def cox_candidate_processes(cpu_slots,metadata,available):
    per_worker=cox_candidate_peak(metadata)
    capacity=int(available*.85//per_worker)
    if capacity<1:raise MemoryError("Insufficient available RAM for one native Cox candidate")
    return min(3,cpu_slots,capacity),per_worker


def cox_can_launch(available,peak,active):
    unallocated=sum(max(0,state["reservation"]-state["rss"]) for state in active)
    return (available-unallocated)*.85>=peak


def resumed_candidate_rows(controller,resume,prepared):
    """Replay immutable audited rows; new rows replay from isolated caches."""
    import pandas as pd
    if sha256(controller/"validation_support.csv")!=resume["validation_support_sha256"]:
        raise ValueError("Retry validation support changed")
    if sha256(prepared/"receipt.json")!=resume["prepared_receipt_sha256"]:
        raise ValueError("Retry encoding changed")
    baseline=TEMP/"candidate-baselines"/f'{resume["candidates_sha256"]}.csv'
    baseline.parent.mkdir(parents=True,exist_ok=True)
    if not baseline.exists() or sha256(baseline)!=resume["candidates_sha256"]:
        current=controller/"candidates.csv"
        if sha256(current)!=resume["candidates_sha256"]:raise ValueError("Retry candidate baseline changed")
        baseline.write_bytes(current.read_bytes())
    if sha256(baseline)!=resume["candidates_sha256"]:raise ValueError("Retry immutable baseline changed")
    return pd.read_csv(baseline).to_dict("records")


def parallel_cox_candidates(job,ratio,targets,alphas,candidates,offset):
    """Bounded process parallelism: native Coxnet holds the Python GIL."""
    import numpy as np
    import psutil
    prepared=Path(job["prepared"])
    metadata=json.loads((prepared/"receipt.json").read_text("utf8"))["encoders"]["train"]
    count=min(3,job["threads"]);per_worker=cox_candidate_peak(metadata)
    directory=TEMP/"cox-candidates"/job["experiment_signature"]/f'{job["origin"]}_{job["arm"]}'
    directory.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env["PYTHONPATH"]=str(ROOT/"code")
    def identity(alpha):
        options=dict(alpha=float(alpha),l1_ratio=float(ratio))
        sig=signature(dict(experiment=job["experiment_signature"],input=job["input_sha256"],
            prepared=sha256(prepared/"receipt.json"),options=options))
        return options,sig
    def execute(alpha,path,meta):
        options,sig=identity(alpha)
        result=directory/f"{sig}.result.json"
        if not result.exists():
            payload=dict(job,kind="cox_candidate",threads=1,candidate_options=options,
                candidate_index=offset+next(i for i,a in enumerate(alphas) if np.isclose(a,alpha,rtol=1e-10,atol=0)),
                initialization_alphas=path,candidate_signature=sig,result=str(result),native_ready=str(meta["ready"]))
            payload_path=directory/f"{sig}.job.json";write_json(payload_path,safe(payload))
            with (directory/f"{sig}.log").open("w",encoding="utf8") as stream:
                process=subprocess.run([sys.executable,"-B","-u","-m","court_survival.pooled.training","--worker",str(payload_path)],
                    cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError((directory/f"{sig}.log").read_text("utf8")[-4000:])
        saved=json.loads(result.read_text("utf8"))
        if saved["signature"]!=sig or saved["row_sha256"]!=signature(saved["row"]):raise ValueError("Changed candidate cache")
        return saved["row"]
    def memory_states(active):
        states=[]
        for meta in active.values():
            state=dict(rss=0,reservation=per_worker)
            try:
                phase=json.loads(meta["ready"].read_text("utf8"))
                if phase["signature"]==meta["signature"]:
                    state.update(rss=psutil.Process(phase["pid"]).memory_info().rss,reservation=phase["reservation_bytes"])
            except (OSError,ValueError,KeyError,psutil.NoSuchProcess,psutil.AccessDenied):pass
            states.append(state)
        return states
    print(f"Cox candidate process limit: {count}; preprocessing reservation {per_worker/2**30:.2f} GiB; live phase admission",flush=True)
    stop=threading.Event()
    def monitor():
        prior={};last=time.monotonic()
        while not stop.wait(45):
            current={};rss=0
            for process in psutil.Process().children(recursive=True):
                try:
                    current[process.pid]=sum(process.cpu_times()[:2]);rss+=process.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            now=time.monotonic()
            used=sum(max(0,value-prior.get(pid,value)) for pid,value in current.items())/(now-last)
            print(f"Cox process resources: {used:.2f} CPU cores, {rss/2**30:.2f} GiB child RSS; available RAM {psutil.virtual_memory().available/2**30:.2f} GiB",flush=True)
            prior=current;last=now
    observer=threading.Thread(target=monitor,daemon=True);observer.start()
    try:
        with ThreadPoolExecutor(max_workers=count) as pool:
            pending=list(targets);active={}
            while pending or active:
                while pending and len(active)<count:
                    alpha=pending[0];_,sig=identity(alpha)
                    cached=(directory/f"{sig}.result.json").exists()
                    if not cached and not cox_can_launch(psutil.virtual_memory().available,per_worker,memory_states(active)):
                        if not active:raise MemoryError("Insufficient available RAM for one native Cox candidate")
                        break
                    pending.pop(0)
                    successful=[r["alpha"] for r in candidates if r["status"]=="complete" and np.isclose(r["l1_ratio"],ratio,rtol=1e-10,atol=0)]
                    path=cox_initialization_path(alphas,[alpha],successful,strong_start=True)
                    meta=dict(ready=directory/f"{sig}.ready.json",signature=sig)
                    meta["ready"].unlink(missing_ok=True)
                    print(f"Started isolated Cox candidate ratio={ratio:g}, alpha={alpha:g}; path={path}",flush=True)
                    active[pool.submit(execute,alpha,path,meta)]=meta
                finished,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
                for future in finished:
                    active.pop(future)
                    yield future.result()
    finally:stop.set();observer.join(timeout=1)


def choose_development_fit(candidates,window,family,fit,failed):
    """Lowest validation IBS among configurations that can be fitted on development."""
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    choices=sorted((r for r in candidates if r.get(f"supported_{window}") and np.isfinite(r[f"ibs_{window}"])),
        key=lambda row:(row[f"ibs_{window}"],row["candidate"]))
    failures=[]
    for rank,best in enumerate(choices,1):
        options=candidate_options(best,family);key=signature(options)
        if key not in failed:
            try:
                fitted=fit(options)
                return dict(fit=fitted,best=best,options=options,validation_rank=rank,failures=failures)
            except (ValueError,ArithmeticError,ConvergenceWarning) as exc:
                failed[key]=f"{type(exc).__name__}: {exc}"
        failures.append(dict(window=window,validation_rank=rank,**options,error=failed[key]))
        print(f"Development refit unavailable for window {window}: {options}: {failed[key]}",flush=True)
    raise ValueError(f"No numerically feasible development fit for IBS 1-{window}; {len(failures)} failed settings")



def checked_receipt(directory, expected=None, *, refit=False):
    path = directory / "receipt.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text("utf-8"))
    if r.get("status") != "complete":
        return None
    if expected is not None and r.get("signature") != expected:
        if refit:
            return None
        raise ValueError(f"Stale expanded task; inspect before replacement: {directory}")
    for name, digest in r["artifacts"].items():
        if not (directory / name).is_file() or sha256(directory / name) != digest:
            raise ValueError(f"Changed expanded artifact: {directory/name}")
    return r


def write_tables(directory, prefix, tables):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{prefix}_{name}.csv", index=False)


def coefficient_tables(fit, names, family, encoder):
    import numpy as np
    import pandas as pd
    from scipy.linalg import cho_factor, cho_solve
    from scipy.stats import chi2, norm
    from .encoding import grouped_gvif
    from .diagnostics import encoded_source
    from .utils import _bh_adjust
    beta, covariance = fit["coefficients"], fit["covariance"]
    encoded = list(names)
    rows = []
    for i, (name, value) in enumerate(zip(encoded, beta)):
        field = encoded_source(name)
        role = "predictor" if field else "intercept" if name == "Intercept" else "ancillary"
        se = float(np.sqrt(covariance[i, i]))
        factor, unit = 1., "distribution parameter"
        if field:
            if name.startswith("category__"):
                unit = f'{name.split("=",1)[1]} versus {encoder.category_rules_[field]["reference"]}'
            elif name.startswith("missing__"):
                j = encoder.raw_names_.index(name) - sum(len(r["levels"]) - 1 for r in encoder.category_rules_.values())
                factor = 1 / encoder.scales_[j]
                unit = "missing (1) versus observed (0)"
            else:
                unit = "one fitting SD of log1p(amount)" if "_idr_" in field else "one fitting SD of recorded value"
        interval = np.array([value, value - norm.ppf(.975)*se, value + norm.ppf(.975)*se]) * factor
        with np.errstate(over="ignore"):
            ratio = np.exp(interval)
        rows.append(dict(parameter="log_hazard",
            encoded_feature=name, source_feature=field or "", parameter_role=role, coefficient=value,
            standard_error=se, nominal_p=2*norm.sf(abs(value/se)), unit=unit,
            ratio_type="hazard_ratio",
            ratio=ratio[0], ratio_ci_lower=ratio[1], ratio_ci_upper=ratio[2],
            uncertainty=fit.get("uncertainty", "Approximate nominal Wald; no selection or court-cluster adjustment")))
    columns=["parameter","encoded_feature","source_feature","parameter_role","coefficient","standard_error","nominal_p","unit","ratio_type","ratio","ratio_ci_lower","ratio_ci_upper","uncertainty"]
    coefficients = pd.DataFrame(rows,columns=columns)
    coefficients["bh_adjusted_nominal_p"] = _bh_adjust(coefficients.nominal_p.to_numpy())
    groups = []
    for field in dict.fromkeys(encoded_source(n) for n in names):
        positions = [i for i, n in enumerate(names) if encoded_source(n) == field]
        b = beta[positions]
        cov = covariance[np.ix_(positions, positions)]
        stat = float(b @ cho_solve(cho_factor(cov), b)) if np.isfinite(cov).all() else np.nan
        groups.append(dict(source_feature=field, df=len(positions), wald_chi2=stat, nominal_p=chi2.sf(stat, len(positions))))
    features = pd.DataFrame(groups,columns=["source_feature","df","wald_chi2","nominal_p"])
    if len(features) and np.isfinite(covariance).all():
        features["bh_adjusted_nominal_p"] = _bh_adjust(features.nominal_p.to_numpy())
        cov = covariance[:len(names), :len(names)]
        corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        gvif = grouped_gvif(corr, names)
        features = features.merge(gvif[["source_feature", "vif_equivalent"]].rename(columns={"vif_equivalent": "penalized_covariance_gvif_equivalent"}), on="source_feature")
    return {"coefficients": coefficients, "features": features}


def fit_matrix(x, frame, family, parameter, threads, initial=None):
    options = parameter if isinstance(parameter,dict) else {}
    if family == "cox":
        if x.shape[1]==0:
            import numpy as np
            from sksurv.nonparametric import SurvivalFunctionEstimator
            from .metrics import survival_target
            estimator = SurvivalFunctionEstimator().fit(survival_target(frame))
            return dict(coefficients=np.empty(0),covariance=np.empty((0,0)),estimator=estimator,no_predictor_fit=True)
        from .cox import fit_cox
        return fit_cox(x, frame.event.to_numpy(bool), frame.residual_days.to_numpy(float), options.get("alpha",parameter),
                       l1_ratio=options.get("l1_ratio",expanded_config()["models"]["cox_l1_ratio"]))
    if family != "rsf":
        raise ValueError(f"Unsupported survival family: {family}")
    from sksurv.ensemble import RandomSurvivalForest
    from .metrics import survival_target
    cfg = expanded_config()
    no_predictors=x.shape[1]==0
    if no_predictors:
        from scipy import sparse
        x=sparse.csr_matrix((len(frame),1))
    estimator = RandomSurvivalForest(n_estimators=cfg["models"]["rsf_trees"], min_samples_leaf=int(options.get("min_samples_leaf",parameter)),
        min_samples_split=6, max_features=options.get("max_features","sqrt"), bootstrap=True,
        max_samples=min(options.get("max_samples",cfg["models"]["rsf_max_samples"]), len(frame)), n_jobs=threads,
        random_state=cfg["seed"], low_memory=False).fit(x, survival_target(frame))
    return {"estimator": estimator, "parameter": parameter,"computational_zero_column":no_predictors}


def predict_matrix(fit, family, x, times):
    import numpy as np
    times = np.asarray(times, dtype=float)
    est = fit["estimator"]
    if fit.get("no_predictor_fit"):
        return np.broadcast_to(est.predict_proba(times), (x.shape[0], len(times))).copy()
    result = np.ones((x.shape[0], len(times)))
    if fit.get("computational_zero_column"):
        from scipy import sparse
        x=sparse.csr_matrix((x.shape[0],1))
    j = np.searchsorted(est.unique_times_, times, side="right") - 1
    for start in range(0, len(result), 1024):
        if family == "cox":
            curves = est.predict_survival_function(x[start:start+1024].toarray(), alpha=fit["alpha"], return_array=True)
        else:
            curves = est.predict_survival_function(x[start:start+1024], return_array=True)
        result[start:start+len(curves)] = np.where(j[None, :] >= 0, curves[:, np.maximum(j, 0)], 1.)
    return result


def prepare_encoding(job):
    import joblib
    from joblib import load as load_model
    import pandas as pd
    from scipy import sparse
    from .encoding import ExpandedEncoder
    from .dataset import pooled_frames
    directory = Path(job["prepared"])
    binding = {"input": job["input_sha256"], "arm": job["arm"], "encoding": sha256(ROOT / "code/court_survival/pooled/encoding.py"), "encoder_class": "court_survival.pooled.encoding.ExpandedEncoder", "dataset": sha256(ROOT/"code/court_survival/pooled/dataset.py")}
    sig = signature(binding)
    old = checked_receipt(directory, sig, refit=job.get("refit", False))
    if old:
        return old
    directory.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(job["input"])
    frames = pooled_frames(rows, job["origin"], expanded_config())
    encoders = {}
    for scope, frame in [("train", frames["train"]), ("development", frames["development"])]:
        tick = time.monotonic()
        encoder = ExpandedEncoder(job["arm"]).fit(frame)
        encoders[scope] = encoder
        joblib.dump(encoder, directory / (scope + "_encoder.joblib"), compress=3)
        sparse.save_npz(directory / (scope + ".npz"), encoder._raw_transform(frame))
        print(f'Encoded {job["scope"]} day{job["origin"]}/{job["arm"]} {scope}: {len(frame)} rows, {len(encoder.names_)} columns, {time.monotonic()-tick:.1f}s', flush=True)
    for name, encoder in [("tune_evaluation", encoders["train"]), ("test", encoders["development"])]:
        sparse.save_npz(directory / (name + ".npz"), encoder._raw_transform(frames[name]))
    receipt = dict(status="complete", signature=sig, source=binding,
        encoders={k: e.metadata() for k, e in encoders.items()},
        unseen={"tune": encoders["train"].unseen_counts(frames["tune_evaluation"]), "test": encoders["development"].unseen_counts(frames["test"])},
        artifacts={p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.name != "receipt.json"})
    write_json(directory / "receipt.json", safe(receipt))
    return receipt


def save_task(task, fit, encoder, names, test, x_test, parameter, candidates, sig, extra=None):
    import joblib
    import numpy as np
    import pandas as pd
    scope, origin, spec, family, arm = task[:5]
    window = task[5] if len(task)>5 else 0
    directory = directory_for(task)
    directory.mkdir(parents=True, exist_ok=True)
    query = np.arange(1,max(expanded_config()["analysis_settings"]["target"]["windows"])+1)
    if family == "km":
        pos = np.searchsorted(fit["times"], query, side="right")-1
        curve = np.where(pos>=0,fit["survival"][np.maximum(pos,0)],1.)
        survival = np.broadcast_to(curve,(len(test),len(query))).copy()
    else:
        survival = predict_matrix(fit,family,x_test,query)
    assert np.isfinite(survival).all() and ((survival>=0)&(survival<=1)).all()
    assert (np.diff(survival,axis=1)<=1e-10).all()
    columns=["case_id","court_name","court_type","source_population_group","population_group",
        "origin_days","event","residual_days","partition","registration_date","known_court","calendar_supported","score_member"]
    # Store metadata once per case and daily curves as compact wide columns.
    curves=pd.DataFrame(survival,columns=[f"s_{int(t)}" for t in query])
    curves.insert(0,"case_id",test.case_id.to_numpy())
    curves.to_parquet(directory/"survival.parquet",index=False)
    predictions=test[columns].copy().reset_index(drop=True)
    predictions["family"],predictions["arm"],predictions["time"]=family,arm,30
    predictions["survival"]=survival[:,29]
    predictions.to_parquet(directory/"predictions.parquet",index=False)
    joblib.dump(dict(fit=fit,encoder=encoder,names=names,family=family,arm=arm,
        tuning_window_days=window),directory/"model.joblib",compress=3)
    pd.DataFrame(candidates).to_csv(directory/"candidates.csv",index=False)
    options=parameter if isinstance(parameter,dict) else {}
    selected=options.get("alpha",options.get("min_samples_leaf",parameter))
    receipt=dict(status="complete",signature=sig,scope=scope,origin_days=origin,specification=spec,
        family=family,arm=arm,tuning_window_days=window,selected_parameter=selected,
        selected_hyperparameters=options,
        model={"effective_features":names,"preprocessing":None if encoder is None else encoder.metadata(),
            "estimator_parameters":fit["estimator"].get_params() if "estimator" in fit else {},
            "estimator_class":type(fit["estimator"]).__module__+"."+type(fit["estimator"]).__name__ if "estimator" in fit else "sksurv.nonparametric.kaplan_meier_estimator"},
        numerical={k:v for k,v in fit.items() if k not in ("estimator","coefficients","covariance","times","survival")},
        test_n=len(test),scoring_n=int(test.score_member.sum()),**(extra or {}))
    receipt["artifacts"]={p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.name!="receipt.json"}
    write_json(directory/"receipt.json",safe(receipt))
    return receipt


def fit_worker(job):
    from itertools import product
    from joblib import load
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from .dataset import pooled_frames
    from .encoding import gram_diagnostics
    from .metrics import prepare_brier, score_ibs_windows
    from .settings import alpha_grid
    cfg=expanded_config()
    settings=cfg["analysis_settings"]
    windows=settings["target"]["windows"]
    query=np.arange(1,max(windows)+1)
    family,arm,scope,origin=job["family"],job["arm"],job["scope"],job["origin"]
    task=(scope,origin,"full",family,arm)
    controller=controller_directory(task)
    sig=signature({"experiment":job["experiment_signature"],"input":job["input_sha256"],"task":task})
    resume=job.get("numerical_resume",{})
    if resume:
        if resume["input_sha256"]!=job["input_sha256"]:raise ValueError("Retry input changed")
        if resume["complete"]:
            if sha256(controller/"receipt.json")!=resume["receipt_sha256"]:raise ValueError("Retry fit receipt changed")
            if checked_receipt(controller,resume["controller_signature"]) is None:raise ValueError("Retry fit is incomplete")
            print(f"Reused verified original-producer fit: {task}",flush=True)
            return
    if checked_receipt(controller,sig,refit=job.get("refit",False)):
        return
    rows=pd.read_parquet(job["input"])
    frames=pooled_frames(rows,job["origin"],cfg)
    if family=="km":
        from sksurv.nonparametric import kaplan_meier_estimator
        dev=frames["development"]
        times,survival=kaplan_meier_estimator(dev.event.to_numpy(bool),dev.residual_days.to_numpy(float))
        save_task(task+(0,),dict(times=times,survival=survival),None,[],frames["test"].reset_index(drop=True),
            None,None,[],sig,{"train_n":len(frames["train"]),"development_n":len(dev)})
        return
    prepared=Path(job["prepared"])
    checked_receipt(prepared)
    train_encoder,dev_encoder=load(prepared/"train_encoder.joblib"),load(prepared/"development_encoder.joblib")
    x_train=sparse.load_npz(prepared/"train.npz")[:,train_encoder.indices_]
    x_tune=sparse.load_npz(prepared/"tune_evaluation.npz")[:,train_encoder.indices_]
    x_dev=sparse.load_npz(prepared/"development.npz")[:,dev_encoder.indices_]
    x_test=sparse.load_npz(prepared/"test.npz")[:,dev_encoder.indices_]
    tune=frames["tune_evaluation"]
    resumed_candidates=[]
    if resume and not resume["complete"]:
        resumed_candidates=resumed_candidate_rows(controller,resume,prepared)
        if family=="cox":
            for row in resumed_candidates:
                row["alpha"]=float(next(a for a in alpha_grid(settings) if np.isclose(a,row["alpha"],rtol=1e-10,atol=0)))
    support=prepare_brier(tune,tune,query,cfg)
    controller.mkdir(parents=True,exist_ok=True)
    support[2].to_csv(controller/"validation_support.csv",index=False)
    if not support[2].supported.all():
        bad=support[2].loc[~support[2].supported,["time","reason"]]
        raise ValueError(f"Unsupported pooled validation window before tuning: {bad.to_dict('records')}")
    if frames["train"].residual_days.max()<max(windows):
        raise ValueError("Training follow-up does not cover the requested prediction windows")
    resumed_count=len(resumed_candidates)
    candidates=resumed_candidates
    def attempted(options):
        return any(signature(candidate_options(row,family))==signature(options) for row in candidates)
    def failed_candidate(options,exc):
        row=dict(candidate=len(candidates),**options,status="failed",error=f"{type(exc).__name__}: {exc}",seconds=np.nan)
        for h in windows:row.update({f"ibs_{h}":np.nan,f"supported_{h}":False,f"reason_{h}":"candidate_failure"})
        candidates.append(row)
        pd.DataFrame(candidates).to_csv(controller/"candidates.csv",index=False)
        print(f"Candidate failed: {options}: {exc}",flush=True)
    def score_candidate(fit,options):
        tick=time.monotonic()
        probabilities=predict_matrix(fit,family,x_tune,query)
        scores=score_ibs_windows(tune,tune,probabilities,query,windows,cfg,prepared=support)
        row=dict(candidate=len(candidates),**options,status="complete",error="",seconds=time.monotonic()-tick)
        for h,result in scores.items():
            row.update({f"ibs_{h}":result["ibs"],f"supported_{h}":result["supported"],f"reason_{h}":result["reason"]})
        candidates.append(row)
        pd.DataFrame(candidates).to_csv(controller/"candidates.csv",index=False)
        print(f'{scope} day{origin} {family}/{arm} {options}: '+str({h:round(scores[h]["ibs"],6) for h in windows}),flush=True)
    if family=="cox":
        from .cox import fit_cox_path
        alphas=alpha_grid(settings)
        for ratio in settings["cox_grid"]["l1_ratio"]:
            pending_alphas=[a for a in alphas if not attempted(dict(alpha=float(a),l1_ratio=float(ratio)))]
            if not pending_alphas:continue
            if ratio==1.:
                offset=settings["cox_grid"]["l1_ratio"].index(ratio)*len(alphas)
                for row in parallel_cox_candidates(job,ratio,pending_alphas,alphas,candidates,offset):
                    candidates.append(row)
                    pd.DataFrame(candidates).sort_values("candidate").to_csv(controller/"candidates.csv",index=False)
                    print(f"Isolated Cox candidate completed: {row}",flush=True)
                continue
            from sklearn.exceptions import ConvergenceWarning
            def initialization(targets):
                successful=[r["alpha"] for r in candidates if r["status"]=="complete" and
                    np.isclose(r["l1_ratio"],ratio,rtol=1e-10,atol=0)]
                return cox_initialization_path(alphas,targets,successful)
            for start in range(0,len(pending_alphas),4):
                targets=pending_alphas[start:start+4]
                native_alphas=initialization(targets)
                print(f"Native path ratio={ratio}, new alphas={list(map(float,targets))}, initialization={native_alphas}",flush=True)
                try:
                    path_fits=fit_cox_path(x_train,frames["train"].event,frames["train"].residual_days,native_alphas,l1_ratio=ratio)
                except (ValueError,ArithmeticError,ConvergenceWarning) as exc:
                    print(f"Batch failed; isolating its configured targets with stronger-grid initialization: {exc}",flush=True)
                    path_fits=[]
                    for alpha in targets:
                        options=dict(alpha=float(alpha),l1_ratio=float(ratio))
                        try:
                            fits=fit_cox_path(x_train,frames["train"].event,frames["train"].residual_days,initialization([alpha]),l1_ratio=ratio)
                            fitted=next(f for f in fits if np.isclose(f["alpha"],alpha,rtol=1e-10,atol=0))
                            score_candidate(fitted,options)
                        except (ValueError,ArithmeticError,ConvergenceWarning) as failure:
                            failed_candidate(options,failure)
                else:
                    for fit in path_fits:
                        options=dict(alpha=fit["alpha"],l1_ratio=float(ratio))
                        if attempted(options):continue  # Anchors initialize; never re-score existing candidates.
                        try:score_candidate(fit,options)
                        except (ValueError,ArithmeticError) as exc:failed_candidate(options,exc)
                path_fits=[]
                gc.collect()
    else:
        grid=settings["rsf_grid"]
        for leaf,features,samples in product(grid["min_samples_leaf"],grid["max_features"],grid["max_samples"]):
            options=dict(min_samples_leaf=leaf,max_features=features,max_samples=min(samples,len(frames["train"])))
            if attempted(options):continue
            try:
                fit=fit_matrix(x_train,frames["train"],family,options,job["threads"])
                score_candidate(fit,options)
                del fit
            except (ValueError,ArithmeticError) as exc:
                failed_candidate(options,exc)
            gc.collect()
    pd.DataFrame(candidates).to_csv(controller/"candidates.csv",index=False)
    design=gram_diagnostics(x_dev,dev_encoder.names_) if family=="cox" else None
    bindings={};refit_errors=[];cached={}
    failed_refits={signature(item["options"]):item["error"] for item in resume.get("failed_development_settings",[])}
    def development_fit(options):
        key=signature(options)
        if cached.get("key")!=key:
            cached.clear();gc.collect()
            cached.update(fit=fit_matrix(x_dev,frames["development"],family,options,job["threads"]),key=key)
        return cached["fit"]
    for h in windows:
        choice=choose_development_fit(candidates,h,family,development_fit,failed_refits)
        fit,best,options=choice["fit"],choice["best"],choice["options"]
        refit_errors.extend(choice["failures"])
        pd.DataFrame(refit_errors,columns=["window","validation_rank"]+list(options)+["error"]).to_csv(controller/"refit_failures.csv",index=False)
        final_task=task+(h,)
        child_sig=signature(dict(controller=sig,window=h,selected=options))
        directory=directory_for(final_task)
        old=checked_receipt(directory,child_sig,refit=job.get("refit",False))
        if old is None:
            if family=="cox":
                write_tables(directory,"full",coefficient_tables(fit,dev_encoder.names_,family,dev_encoder))
                write_tables(directory,"full_design",design)
            boundary=family=="cox" and (np.isclose(options["alpha"],alphas.min(),rtol=1e-8,atol=0) or np.isclose(options["alpha"],alphas.max(),rtol=1e-8,atol=0))
            save_task(final_task,fit,dev_encoder,dev_encoder.names_,frames["test"].reset_index(drop=True),x_test,
                options,candidates,child_sig,{"train_n":len(frames["train"]),"development_n":len(frames["development"]),
                    "tuning_ibs":best[f"ibs_{h}"],"alpha_boundary":bool(boundary),"selection_metric":f"validation IBS 1-{h} among numerically feasible development fits",
                    "validation_rank":choice["validation_rank"],"development_refit_failures":len(choice["failures"]),
                    "candidate_provenance":dict(reused_count=resumed_count,new_count=len(candidates)-resumed_count,
                        prior_experiment=job.get("resumed_experiment_signature"),current_controller=job["experiment_signature"])})
        del choice,fit
        gc.collect()
        bindings[f"window_{h}/receipt.json"]=sha256(directory/"receipt.json")
    bindings.update({name:sha256(controller/name) for name in ("candidates.csv","validation_support.csv","refit_failures.csv")})
    write_json(controller/"receipt.json",dict(status="complete",signature=sig,artifacts=bindings,
        tuning_windows=windows,candidate_scores_shared_across_windows=True,
        numerical_resume=bool(resumed_candidates),selection_policy="minimum validation IBS among convergent training/development configurations"))


def evaluation_worker(job):
    import pandas as pd
    from .dataset import pooled_frames
    from .scoring import evaluate_checkpoint
    cfg = expanded_config()
    rows = pd.read_parquet(job["input"])
    frames = pooled_frames(rows, job["origin"], cfg)
    records = {t: checked_receipt(directory_for(t)) for t in planned_models(cfg)
               if t[:2] == (job["scope"], job["origin"])}
    if any(value is None for value in records.values()):
        raise ValueError("Evaluation requires completed fitting tasks")
    evaluate_checkpoint(cfg, job["scope"], job["origin"], job["spec"], rows, frames, records)



def worker(path):
    configure_environment()
    job = json.loads(Path(path).read_text("utf-8"))
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(job["threads"])
    from threadpoolctl import threadpool_limits
    assert sha256(job["input"]) == job["input_sha256"]
    with threadpool_limits(limits=job["threads"]):
        {"prepare":prepare_encoding,"fit":fit_worker,"evaluate":evaluation_worker,"cox_candidate":cox_candidate_worker}[job["kind"]](job)


def run_parallel(*, refit=False, settings=None):
    configure_environment()
    import numpy as np
    import pandas as pd
    import psutil
    from .checkpoints import validate_frozen_partitions
    from .dataset import pooled_frames
    from .cohort import load_availability, RECEIPT as AVAILABILITY_RECEIPT
    from .metrics import prepare_brier
    from .checkpoints import load_checkpoint_rows
    cfg = expanded_config(settings)
    receipt_path = OUT/"receipt.json"
    previous = json.loads(receipt_path.read_text("utf-8")) if receipt_path.exists() else {}
    replication = cfg.get("input_format") == "replication_parquet"
    if previous and previous["config"].get("input_format") != cfg.get("input_format"):
        raise ValueError("The output directory belongs to a different input format. Use a separate checkout.")
    if replication:
        from ..data.replication import load_replication
        _, rows, data_receipt = load_replication(cfg)
        input_binding = {"replication_inputs": data_receipt}
    else:
        _, availability_receipt = load_availability(cfg, allow_build=True)
        input_binding = {
            "stage_availability_receipt_sha256": sha256(AVAILABILITY_RECEIPT),
            "stage_availability_data_sha256": availability_receipt["data_sha256"],
        }
    OUT.mkdir(parents=True,exist_ok=True);TEMP.mkdir(parents=True,exist_ok=True)
    effective_path=TEMP/"effective_config.json"
    write_json(effective_path,safe(cfg))
    source = source_binding()
    if replication:
        loader = ROOT / "code/court_survival/data/replication.py"
        source[loader.relative_to(ROOT).as_posix()] = sha256(loader)
    experiment_input = input_binding if replication else {
        "stage_availability_receipt_sha256": input_binding["stage_availability_receipt_sha256"]
    }
    experiment_sig = signature({"cfg": cfg, "source": source, **experiment_input})
    retry=numerical_resume_for_run(previous,cfg,source,refit=refit) if previous.get("numerical_retry_checkpoint") else {}
    if previous.get("experiment_signature") not in (None,experiment_sig):
        if not refit:
            raise ValueError("Historical fits use a different producer. Use 'expanded run --refit' to deliberately replace them, or 'expanded report' to read them.")
        previous = {}
    if not replication:
        rows, _ = load_checkpoint_rows(cfg)
        manifest = pd.read_parquet(Path(cfg["_source_root"]) / cfg["partition_manifest"],
                                   columns=["case_id", "partition", "court_type", "court_name", "case_classification"])
        validate_frozen_partitions(rows, manifest)
    inputs, inventories, cohort_counts, support_inventory = {}, [], [], []
    for scope in ("complete_case",):
        for day in ORIGINS:
            selected=select_cohort(rows,scope,day,cfg).reset_index(drop=True)
            path=TEMP/f"{scope}_{day}.parquet"
            selected.to_parquet(path,index=False,compression="zstd")
            pd.testing.assert_frame_equal(pd.read_parquet(path),selected)
            frame=pooled_frames(selected,day,cfg)
            # Check development support before evaluating candidate performance.
            for partition in ("train","tune_evaluation"):
                check=prepare_brier(frame[partition],frame[partition],np.arange(1,max(cfg["analysis_settings"]["target"]["windows"])+1),cfg)[2]
                support_inventory.append(check.assign(origin_days=day,partition=partition,n=len(frame[partition])))
                if not check.supported.all():
                    raise ValueError(f"Requested windows lack {partition} censoring support at checkpoint {day}")
            print(f"Support preflight day{day}: training n={len(frame['train'])}, validation n={len(frame['tune_evaluation'])}; days 1-{max(cfg['analysis_settings']['target']['windows'])} supported",flush=True)
            inputs[scope,day] = dict(input=str(path),input_sha256=sha256(path),development_n=len(frame["development"]),
                n_unique_times=max(frame["train"].residual_days.nunique(),frame["development"].residual_days.nunique()))
            reasons = selected.retention_reason.value_counts()
            inventories.append(frame["inventory"].assign(scope=scope,
                n_observed=int(reasons.get("observed", 0)),
                n_recovered_before_endpoint=int(reasons.get("recovered_before_endpoint", 0)),
                n_pending_unknown=int(reasons.get("pending_unknown", 0))))
            counts=selected.groupby("court_type").size().rename("n").reset_index().assign(scope=scope,origin_days=day)
            cohort_counts.append(counts)
    pd.concat(support_inventory,ignore_index=True).to_csv(OUT/"development_window_support.csv",index=False)
    pd.concat(inventories,ignore_index=True).to_csv(OUT/"cohort_inventory.csv",index=False)
    pd.concat(cohort_counts,ignore_index=True).to_csv(OUT/"cohort_counts.csv",index=False)
    del rows,selected,frame
    gc.collect()
    try:
        cpu = len(psutil.Process().cpu_affinity())
    except AttributeError:
        cpu = os.cpu_count() or 1
    plan=resource_plan(cpu,psutil.virtual_memory().available,42)
    plan["peak_memory_budget_bytes"] = int(psutil.virtual_memory().available*.8)
    receipt=dict(status="running",experiment_signature=experiment_sig,config=cfg,source_sha256=source,
        preserved_html_sha256={},resource_plan=plan,
        hardware=dict(logical_cpus=cpu,physical_cpus=psutil.cpu_count(logical=False),ram_bytes=psutil.virtual_memory().total),
        cohort_policy=cfg["cohort_later"], cohort_day0=cfg["cohort_day0"],
        numeric_methods="native Coxnet tuned alpha/L1 ratio, log-rank forests and KM; four separately tuned IBS windows from day 1; VIF/GVIF diagnostic only",
        cox_candidate_iteration_budget=DAY_ZERO_LASSO_BUDGET,
        completed_jobs=previous.get("completed_jobs",{}),started_utc=previous.get("started_utc",pd.Timestamp.now(tz="UTC").isoformat()),
        **input_binding)
    if retry:
        retry = dict(retry, resume_iteration_budget=DAY_ZERO_LASSO_BUDGET)
        receipt.update(numerical_retry_checkpoint=retry,
            model_producer_policy="Verified completed fits retain their original producer signatures; candidate scores retain audited prior provenance; new/refailed jobs use the current producer")
    write_json(receipt_path,safe(receipt))
    jobs=[]
    for scope in ("complete_case",):
        for day in ORIGINS:
            for arm in arms(scope,day):
                prep=f"prepare/{scope}/{day}/{arm}"
                prepared=str(TEMP/f"encoded_{scope}_{day}_{arm}")
                jobs.append(dict(id=prep,kind="prepare",scope=scope,origin=day,arm=arm,prepared=prepared,dependencies=[]))
                for family in FAMILIES:
                    dependencies=[prep]
                    jobs.append(dict(id=f"fit/{scope}/{day}/{family}/{arm}",kind="fit",scope=scope,origin=day,
                        family=family,arm=arm,prepared=prepared,dependencies=dependencies))
            km=f"fit/{scope}/{day}/km/context"
            jobs.append(dict(id=km,kind="fit",scope=scope,origin=day,family="km",arm="context",dependencies=[]))
            dependencies=[j["id"] for j in jobs if j["kind"]=="fit" and j["scope"]==scope and j["origin"]==day]
            for spec in ("full",):
                jobs.append(dict(id=f"evaluate/{scope}/{day}/{spec}",kind="evaluate",scope=scope,origin=day,spec=spec,dependencies=dependencies))
    def execute(job):
        name=job["id"].replace("/","_")
        payload=dict(job,**inputs[job["scope"],job["origin"]],experiment_signature=experiment_sig,refit=refit)
        if job["kind"]=="fit" and retry:
            task=(job["scope"],job["origin"],"full",job["family"],job["arm"])
            entry=retry["tasks"].get(str(controller_directory(task).relative_to(ROOT)))
            if entry:payload.update(numerical_resume=entry,resumed_experiment_signature=entry.get("candidate_producer_experiment",retry["prior_experiment_signature"]))
        path=TEMP/(name+".json");write_json(path,payload)
        log=TEMP/(name+".log")
        env=os.environ.copy();env["PYTHONPATH"]=str(ROOT/"code")
        env["COURTS_POOLED_CONFIG"]=str(effective_path)
        tick=time.monotonic()
        with log.open("w",encoding="utf-8") as stream:
            process=subprocess.run([sys.executable,"-B","-u","-m","court_survival.pooled.training","--worker",str(path)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError("\n".join(log.read_text("utf-8").splitlines()[-22:]))
        return dict(seconds=time.monotonic()-tick,log=str(log.relative_to(ROOT)))
    def memory_estimate(job):
        # Native Coxnet centers and sorts dense arrays; reserve three designs.
        if job["kind"] == "fit" and job.get("family") == "cox":
            encoded = json.loads((Path(job["prepared"])/"receipt.json").read_text("utf-8"))
            metadata = encoded["encoders"]["development"]
            copies=7 if 1. in cfg["analysis_settings"]["cox_grid"]["l1_ratio"] else 3
            margin=2048 if copies==7 else 512
            return copies*metadata["fit_n"]*max(1,len(metadata["effective_features"]))*8+margin*2**20
        if job["kind"]=="fit" and job.get("family")=="rsf":
            return forest_memory_reservation(cfg,inputs[job["scope"],job["origin"]]["n_unique_times"])
        return 2048*2**20 if job["kind"]=="evaluate" else 768*2**20
    pending={j["id"]:j for j in jobs};done={};failures={}
    try:
        print(f'Expanded parallel plan: {plan}; {len(planned_models(cfg))} retained fits, {len(jobs)} shared candidate/evaluation jobs',flush=True)
        with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
            active={}
            while pending or active:
                ready=[j for j in pending.values() if all(d in done for d in j["dependencies"])]
                # Prepare/fitting jobs precede evaluation while encodings can be reused.
                ready.sort(key=lambda j:(j["kind"]=="evaluate",j["kind"]=="prepare"))
                reserved = sum(j["memory_estimate"] for j in active.values())
                reserved_cpus=sum(j["threads"] for j in active.values())
                for job in ready:
                    if len(active) >= plan["workers"]:
                        break
                    if reserved_cpus>=cpu:break
                    demand = memory_estimate(job)
                    if active and reserved+demand > plan["peak_memory_budget_bytes"]:
                        continue
                    job["memory_estimate"] = demand
                    job["threads"]=worker_threads(job,cpu-reserved_cpus)
                    active[pool.submit(execute,job)]=job;del pending[job["id"]]
                    reserved += demand
                    reserved_cpus+=job["threads"]
                    print("Started "+job["id"],flush=True)
                if not active:break
                finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                for future in finished:
                    job=active.pop(future)
                    try:result=future.result()
                    except Exception as exc:
                        failures[job["id"]]=str(exc);print("FAILED "+job["id"]+": "+str(exc),flush=True)
                    else:
                        done[job["id"]]=result;receipt["completed_jobs"][job["id"]]=result
                        print("Completed "+job["id"],flush=True)
                    write_json(receipt_path,safe(receipt))
        if failures or pending:
            raise RuntimeError(json.dumps({"failures":failures,"blocked":list(pending)}))
        assemble(cfg)
        receipt.update(status="complete",completed_utc=pd.Timestamp.now(tz="UTC").isoformat(),fit_count=len(planned_models(cfg)))
    except BaseException as exc:
        receipt.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:write_json(receipt_path,safe(receipt))
    return receipt


def assemble(cfg=None):
    import pandas as pd
    cfg=expanded_config() if cfg is None else cfg
    records=[];scores=[]
    for task in planned_models(cfg):
        r=checked_receipt(directory_for(task))
        if r is None:raise ValueError(f"Incomplete model {task}")
        records.append(dict(zip(KEYS+["tuning_window_days"],task),status=r["status"],
            train_n=r["train_n"],test_n=r["test_n"],scoring_n=r["scoring_n"],
            selected_hyperparameters=json.dumps(r.get("selected_hyperparameters",{}),sort_keys=True),
            tuning_ibs=r.get("tuning_ibs"),alpha_boundary=r.get("alpha_boundary",False),
            artifact=str(directory_for(task).relative_to(ROOT))))
    for day in ORIGINS:
        directory=OUT/"evaluation/complete_case"/f"s{day}"/"full"
        receipt=json.loads((directory/"evaluation_receipt.json").read_text("utf8"))
        for name,digest in receipt["artifacts"].items():
            assert sha256(directory/name)==digest
        scores.append(pd.read_csv(directory/"scorecard.csv"))
    inventory=pd.DataFrame(records);score=pd.concat(scores,ignore_index=True)
    assert len(inventory)==len(planned_models(cfg))
    assert len(score.loc[score.evaluation_group.eq("ALL")])==(len(planned_tasks())+len(ORIGINS))*len(cfg["analysis_settings"]["target"]["windows"])
    inventory.to_csv(OUT/"model_inventory.csv",index=False)
    score.to_csv(OUT/"scorecard.csv",index=False)
    return inventory,score


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path);parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if args.worker:worker(args.worker)
    elif args.run:run_parallel()
    else:parser.error("Use --run for standalone fitting; notebooks only read saved results")
