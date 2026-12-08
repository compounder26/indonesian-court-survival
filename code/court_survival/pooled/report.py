"""Canonical four-window report from separately tuned, hash-verified saved fits."""
import json
import pandas as pd
from ..runtime import ROOT, sha256
from .training import OUT, ORIGINS, expanded_config, planned_models, planned_tasks, directory_for, checked_receipt
from .windows import MODEL_KEYS, SCORE_KEYS

HTML=ROOT/"outputs/model_results_expanded.html"


def load_results():
    receipt=json.loads((OUT/"receipt.json").read_text("utf8"))
    if receipt.get("status")!="complete":raise ValueError("The four-window run is not complete")
    if "analysis_settings" not in receipt.get("config",{}):
        raise ValueError("Saved results predate the separately tuned four-window revision; a deliberate refit is required")
    cfg=receipt["config"]
    if cfg.get("input_format") == "replication_parquet":
        from ..data.replication import BUNDLE_HASHES, verify_bundle
        verify_bundle()
        if receipt["replication_inputs"]["data_sha256"] != BUNDLE_HASHES:
            raise ValueError("The saved run belongs to a different replication bundle")
    inventory=pd.read_csv(OUT/"model_inventory.csv")
    score=pd.read_csv(OUT/"scorecard.csv")
    cohorts=pd.read_csv(OUT/"cohort_inventory.csv")
    assert set(map(tuple,inventory[MODEL_KEYS].itertuples(index=False,name=None)))==set(planned_models(cfg))
    assert not score.duplicated(SCORE_KEYS).any()
    expected=(len(planned_tasks())+len(ORIGINS))*len(cfg["analysis_settings"]["target"]["windows"])
    assert len(score.loc[score.evaluation_group.eq("ALL")])==expected
    bound=[]
    for day in ORIGINS:
        directory=OUT/f"evaluation/complete_case/s{day}/full"
        r=json.loads((directory/"evaluation_receipt.json").read_text("utf8"))
        assert r["status"]=="complete"
        for name,digest in r["artifacts"].items():assert sha256(directory/name)==digest
        bound.append(pd.read_csv(directory/"scorecard.csv"))
    pd.testing.assert_frame_equal(pd.concat(bound,ignore_index=True),score,check_dtype=False)
    return receipt,inventory,score,cohorts


def load_diagnostics(inventory):
    from .display import LABEL
    diagnostics,coefficients,categories,aliases={},{},[],[]
    hashes={}
    for row in inventory.itertuples():
        task=tuple(getattr(row,key) for key in MODEL_KEYS)
        directory=directory_for(task)
        r=checked_receipt(directory)
        if r is None:raise ValueError(f"Incomplete model {task}")
        hashes[str((directory/"receipt.json").relative_to(ROOT))]=sha256(directory/"receipt.json")
        if row.family!="cox":continue
        def read(name):
            assert sha256(directory/name)==r["artifacts"][name]
            hashes[str((directory/name).relative_to(ROOT))]=sha256(directory/name)
            return pd.read_csv(directory/name)
        key=(row.scope,row.origin_days,row.family,row.arm,row.specification,row.tuning_window_days)
        coefficients[key]=read("full_coefficients.csv")
        # Encodings are common across tuning windows; show each design once.
        cfg=json.loads((OUT/"receipt.json").read_text("utf8"))["config"]
        if row.tuning_window_days!=cfg["analysis_settings"]["target"]["diagnostic_window"]:continue
        metadata=r["model"]["preprocessing"]
        for field,rule in metadata["categorical"].items():
            categories.append(dict(cohort=row.scope,day=row.origin_days,arm=row.arm,feature=LABEL[field],
                observed_levels=len(rule["levels"]),pooled=rule["pooled_training_rows"],reference=rule["reference"]))
        for field,reason in (("dropped_aliases","exact linear alias"),("dropped_constant_columns","constant encoded column")):
            aliases.extend(dict(cohort=row.scope,day=row.origin_days,arm=row.arm,column=name,reason=reason) for name in metadata[field])
        groups=read("full_design_gvif.csv");groups["feature"]=groups.source_feature.map(LABEL)
        diagnostics[(row.scope,row.origin_days,row.family,row.arm)]=dict(gvif=groups,
            vif=read("full_design_vif.csv"),condition=read("full_design_condition.csv"),
            fitting_population="Development (train + validation)",fitting_n=metadata["fit_n"])
    return diagnostics,coefficients,pd.DataFrame(categories),pd.DataFrame(aliases),hashes


def load_window_tables():
    names=["window_daily","window_support","paired_ibs","paired_brier_daily","calibration","errors"]
    result={}
    for name in names:
        tables=[]
        for day in ORIGINS:
            path=OUT/f"evaluation/complete_case/s{day}/full/{name}.csv"
            try:tables.append(pd.read_csv(path))
            except pd.errors.EmptyDataError:continue
        result[name]=pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()
    return result


def render_parameters(inventory):
    from .display import FAMILY,table
    rows=[]
    for row in inventory.itertuples():
        task=tuple(getattr(row,key) for key in MODEL_KEYS)
        r=checked_receipt(directory_for(task))
        rows.append(dict(day=row.origin_days,family=FAMILY[row.family],arm=row.arm,
            window=row.tuning_window_days or "Shared KM",selected=json.dumps(r.get("selected_hyperparameters",{}),sort_keys=True),
            validation_ibs=r.get("tuning_ibs"),boundary=r.get("alpha_boundary",False),
            validation_rank=r.get("validation_rank",1),refit_failures=r.get("development_refit_failures",0),
            settings=json.dumps(r["model"]["estimator_parameters"],sort_keys=True)))
    return '<section id="parameters"><h2>Selected settings and every estimator parameter</h2>'+table(pd.DataFrame(rows),[
        ("day","Checkpoint","int"),("family","Model","text"),("arm","Arm","text"),("window","Tuned through residual day","text"),
        ("selected","Selected hyperparameters","text"),("validation_ibs","Validation IBS","number"),
        ("validation_rank","Validation rank among candidates","int"),("refit_failures","Failed higher-ranked development fits","int"),
        ("boundary","Alpha at grid boundary","text"),("settings","Estimator settings","text")])+'</section>'


def render_tuning(cfg):
    import matplotlib.pyplot as plt
    import numpy as np
    from .display import table,plot_image
    from .settings import describe_plan
    target=cfg["analysis_settings"]["target"]
    windows=target["windows"];view=target["calibration_checkpoint"]
    chunks=['<section id="tuning"><h2>Editable grids and validation selection</h2><p>Shared training candidate fits supply four validation IBS scores. Each window selects the smallest validation IBS among settings that can also be fitted on train plus validation. Numerical failures are recorded; a failed development refit advances to the next validation-ranked candidate, without using test performance. Identical winning settings can share the same development fit. These are validation scores, not final test performance.</p>',table(describe_plan(cfg["analysis_settings"]),[("setting","Setting","text"),("value","Value","text")])]
    for task in planned_tasks():
        if task[3]=="km":continue
        from .training import controller_directory
        candidates=pd.read_csv(controller_directory(task)/"candidates.csv")
        title=f"Day {task[1]} · {task[3]} · {task[4]}"
        budget_note = ""
        if "solver_max_iter" in candidates:
            bounded = candidates.loc[candidates.solver_max_iter.notna()]
            limited = int(bounded.status.eq("iteration_limit").sum())
            budget_note = (f"<p>{len(bounded)} day-zero LASSO candidates used the approved "
                           f"1,200-iteration native solver budget. {limited} reached the limit. "
                           "Only converged candidates receive validation IBS.</p>")
        chunks.append(f'<details><summary>{title} · all candidates</summary>'+budget_note+table(candidates,[(c,c,"text" if c in ("max_features","status","error","initialization_alphas") or c.startswith("reason_") else "number") for c in candidates.columns])+'</details>')
        failure_path=controller_directory(task)/"refit_failures.csv"
        if failure_path.exists():
            failures=pd.read_csv(failure_path)
            if len(failures):chunks.append(f'<details><summary>{title} · numerical development-refit failures</summary>'+table(failures,[(c,c,"text" if c in ("error","max_features") else "number") for c in failures.columns])+'</details>')
        if task[1]!=view:continue
        if task[3]=="cox":
            fig,axes=plt.subplots(1,len(windows),figsize=(4*len(windows),3.5),squeeze=False)
            for ax,h in zip(axes[0],windows):
                for ratio,part in candidates.groupby("l1_ratio"):
                    part=part.sort_values("alpha")
                    ax.semilogx(part.alpha,part[f"ibs_{h}"],"o-",ms=3,label=f"L1 ratio {ratio:g}")
                ax.set(title=f"IBS 1–{h}",xlabel="Alpha",ylabel="Validation IBS");ax.grid(alpha=.2);ax.legend(fontsize=7)
            fig.suptitle(title);fig.tight_layout()
        else:
            fig,ax=plt.subplots(figsize=(9,8))
            matrix=candidates[[f"ibs_{h}" for h in windows]].to_numpy()
            heat=ax.imshow(matrix,aspect="auto",cmap="viridis_r")
            for (row, column), value in np.ndenumerate(matrix):
                label, color = "—", "#172033"
                if np.isfinite(value):
                    red, green, blue, _ = heat.to_rgba(value)
                    brightness = .299 * red + .587 * green + .114 * blue
                    label = f"{value:.4f}"
                    color = "black" if brightness >= .52 else "white"
                ax.text(column, row, label, ha="center", va="center", color=color, fontsize=8)
            labels=[f'leaf {r.min_samples_leaf}; features {r.max_features}; sample {r.max_samples}' for r in candidates.itertuples()]
            ax.set_yticks(range(len(labels)),labels,fontsize=7);ax.set_xticks(range(len(windows)),[f"1–{h}" for h in windows]);ax.set_title(title+" · validation IBS")
            fig.colorbar(heat,ax=ax);fig.tight_layout()
        chunks.append(plot_image(fig,title,f"tuning-{task[1]}-{task[3]}-{task[4]}"))
    return ''.join(chunks)+'</section>'


def render_coefficients(coefficients):
    from .display import table,esc
    columns=[("encoded_feature","Encoded predictor","text"),("coefficient","Coefficient","number"),
        ("ratio","Hazard ratio","number"),("standard_error","Approximate SE","number"),
        ("nominal_p","Exploratory nominal p","p"),("ratio_ci_lower","Approximate lower","number"),
        ("ratio_ci_upper","Approximate upper","number"),("unit","Unit/contrast","text")]
    parts=['<section id="coefficients"><h2>Every fitted Coxnet coefficient</h2><p>Coefficients and hazard ratios are descriptive. Near-ridge uncertainty is approximate and ignores tuning and court clustering. For substantial L1 penalties, Wald standard errors, p-values and intervals are unavailable; zero coefficients are not significance tests. No diagnostic selects source predictors.</p>']
    for key,frame in coefficients.items():
        scope,day,family,arm,spec,h=key
        parts.append(f'<details><summary>Day {day} · {esc(arm)} · tuned on IBS 1–{h} · {len(frame)} coefficients</summary>'+table(frame,columns)+'</details>')
    return ''.join(parts)+'</section>'


def build_report(settings=None):
    import matplotlib
    matplotlib.use("Agg")
    from .display import CSS,LABEL,SCOPE,table,render_counts,render_plots,render_design_diagnostics,render_fixed_windows
    from .settings import resolve_settings
    receipt,inventory,score,cohorts=load_results()
    cfg=receipt["config"]
    if settings is not None and json.dumps(resolve_settings(settings),sort_keys=True)!=json.dumps(cfg["analysis_settings"],sort_keys=True):
        raise ValueError("Notebook settings differ from the fitted configuration; refit deliberately before relabelling results")
    diagnostics,coefficients,categories,aliases,hashes=load_diagnostics(inventory)
    from .display import load_cohorts
    outcomes,rows,summary,counts=load_cohorts(cfg)
    km,_=render_plots(outcomes,None,None)
    tables=load_window_tables()
    comparison,metrics,calibration=render_fixed_windows(score,tables,cfg)
    fields=[]
    for title,names in [("Context",["court_type"]+cfg["features"]["context"]),("Added process information",cfg["features"]["process"])]:
        fields.append('<h3>'+title+'</h3>'+table(pd.DataFrame({"feature":[LABEL[f] for f in names]}),[("feature","Predictor","text")]))
    features='<section id="features"><h2>Full source-predictor sets</h2><p>PA/PN/MS, checkpoints 0/15/30/45/60. Context only at day 0; both arms at later checkpoints. Four window-specific winners per model/arm; one shared development-fitted KM per checkpoint. Predictor values are observed by the checkpoint; future values never backfill X. No p-value/GVIF deletion.</p>'+''.join(fields)
    features+='<details><summary>Category dictionaries and reference levels</summary>'+table(categories,[("day","Day","int"),("arm","Arm","text"),("feature","Predictor","text"),("observed_levels","Levels","int"),("reference","Reference","text")])+'</details>'
    if len(aliases):features+='<details><summary>Constant columns and exact encoding aliases</summary>'+table(aliases,[("day","Day","int"),("arm","Arm","text"),("column","Encoded column","text"),("reason","Reason","text")])+'</details>'
    features+='</section>'
    forest_rows=[]
    for row in inventory.loc[inventory.family.eq("rsf")].itertuples():
        r=checked_receipt(directory_for(tuple(getattr(row,key) for key in MODEL_KEYS)))
        forest_rows.append(dict(day=row.origin_days,arm=row.arm,window=row.tuning_window_days,features=', '.join(LABEL[f] for f in r["model"]["preprocessing"]["source_features"])))
    forest='<section id="forest"><h2>Forest source predictors</h2>'+table(pd.DataFrame(forest_rows),[("day","Day","int"),("arm","Arm","text"),("window","Tuning endpoint","int"),("features","Source predictors","text")])+'</section>'
    content=[features,render_counts(summary,counts,cohorts),'<section id="km"><h2>Retrospective Kaplan–Meier descriptions</h2>'+km+'</section>',render_design_diagnostics(diagnostics),render_tuning(cfg),comparison,metrics,calibration,render_coefficients(coefficients),render_parameters(inventory),forest]
    for name in ("receipt.json","model_inventory.csv","scorecard.csv","cohort_inventory.csv"):
        hashes[str((OUT/name).relative_to(ROOT))]=sha256(OUT/name)
    for day in ORIGINS:
        rpath=OUT/f"evaluation/complete_case/s{day}/full/evaluation_receipt.json"
        r=json.loads(rpath.read_text("utf8"));hashes[str(rpath.relative_to(ROOT))]=sha256(rpath)
        for name in r["artifacts"]:hashes[str((rpath.parent/name).relative_to(ROOT))]=sha256(rpath.parent/name)
    hashes["config/expanded_pooled.json"]=sha256(ROOT/"config/expanded_pooled.json")
    provenance=dict(fit_experiment_signature=receipt["experiment_signature"],active_specifications=["full"],
        tuning_policy="separate_windows",analysis_settings=cfg["analysis_settings"],fit_count=len(inventory),
        coefficient_tables=len(coefficients),source_sha256=hashes,report_generator_sha256=sha256(__file__),
        shared_gallery_sha256=sha256(ROOT/"code/court_survival/pooled/display.py"),
        interpretation="exploratory internal validation after earlier results; retrospective retained cohort",
        comparison_direction="context minus process; positive favors process",lower_integration_bound=1)
    if "replication_inputs" in receipt:
        provenance["replication_inputs"] = receipt["replication_inputs"]
    links=''.join(f'<a href="#{key}">{title}</a>' for key,title in [("features","Predictors"),("tuning","Tuning"),("comparison","Incremental value"),("metrics","Metrics"),("calibration","Calibration"),("coefficients","Coefficients"),("parameters","Settings")])
    data=json.dumps(provenance,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    document='<!doctype html><html><head><meta charset="utf-8"><title>Checkpoint prediction · four tuning windows</title><style>'+CSS+'</style></head><body><h1>Checkpoint prediction · four separately tuned windows</h1><nav>'+links+'</nav>'+''.join(content)+'<script type="application/json" id="provenance">'+data+'</script></body></html>'
    from ..presentation.navigation import add_reading_navigation
    HTML.write_text(add_reading_navigation(document,"model_results_expanded.html"),encoding="utf8")
    print(f"Exported {HTML}: {len(inventory)} retained models, four windows from day 1")
    return HTML
