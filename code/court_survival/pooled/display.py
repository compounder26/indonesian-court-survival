"""Render retained-cohort pooled summaries, KM curves and coefficient tables."""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
from pathlib import Path

from ..runtime import ROOT, configure_environment, load_pooled_config as load_config

ORIGINS = (0, 15, 30, 45, 60)
COURTS = ("PA", "PN", "MS", "PTUN", "DILMIL")
SCOPES = ("complete_case",)
SCOPE = {"complete_case": "Retained cases"}
FAMILY = {"km": "KM", "random": "Random (constant 0.5)", "cox": "Coxnet PH", "rsf": "Survival forest"}
ARM = {"context": "Context", "process": "Context + process"}
LABEL = {
    "court_type": "Court type", "court_name": "Court name",
    "case_classification": "Case classification", "province": "Province",
    "court_class": "Court class", "history_event_count_to_date": "History entries",
    "past_scheduled_hearing_day_count": "Distinct hearing days",
    "earliest_day_recorded_judge_count": "Earliest recorded judge count",
    "all_ledger_income_idr_to_date": "Ledger inflow",
    "all_ledger_outflow_idr_to_date": "Ledger outflow",
    "all_ledger_transaction_count_to_date": "Ledger transactions",
    "past_scheduled_hearing_row_count": "Hearing entries",
    "first_hearing_setting_delay_days": "First setting delay",
}
KEYS = ["scope", "origin_days", "specification", "family", "arm"]


def displayed_model(day, arm, family=None):
    """Compact arm selection retained for the separate PH diagnostic analysis."""
    return family in ("km", "random") or arm == ("context" if day == 0 else "process")




def esc(value):
    return html.escape(str(value), quote=True)




def fmt(value, kind="number"):
    import numpy as np
    import pandas as pd
    if pd.isna(value):
        return "—"
    if kind == "text":
        return esc(value)
    if kind == "int":
        return f"{int(value):,}"
    if not np.isfinite(float(value)):
        return "∞" if float(value) > 0 else "−∞"
    if kind == "p":
        return "<1e−300" if value == 0 else (f"{value:.2e}" if value < .001 else f"{value:.4f}")
    return f"{value:.4f}"


def table(frame, columns, *, identity=None):
    """Columns are (source, visible heading, format); text is always escaped."""
    attrs = f' data-table="{esc(identity)}"' if identity else ""
    head = "".join(f'<th class="{kind}">{esc(title)}</th>' for _, title, kind in columns)
    body = []
    for _, row in frame.iterrows():
        cells = "".join(f'<td class="{kind}">{fmt(ARM.get(row[name],row[name]) if name=="arm" else row[name], kind)}</td>' for name, _, kind in columns)
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table{attrs}><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'








def load_cohorts(cfg):
    """Read only saved outcome/landmark projections; never open the database."""
    import pandas as pd
    fields = list(dict.fromkeys(f for group in cfg["features"].values() for f in group))
    if cfg.get("input_format") == "replication_parquet":
        from ..data.replication import load_replication
        outcomes, rows, _ = load_replication(cfg)
        outcomes = outcomes.rename(columns={"event": "event_observed"})
        rows["complete_policy"] = True
    else:
        source = Path(cfg["_source_root"])
        analysis = source / cfg["analysis_dir"]
        outcome_columns = ["case_id", "court_type", "registration_date", "duration_days", "event_observed", "case_classification", "model_eligible", "outcome_eligible"]
        chunks = sorted(analysis.glob("*/outcomes.parquet"))
        assert len(chunks) == 495
        outcomes = pd.concat([pd.read_parquet(p, columns=outcome_columns) for p in chunks], ignore_index=True)
        assert outcomes.case_id.is_unique
        outcomes = outcomes.loc[outcomes.model_eligible.eq(True) & outcomes.outcome_eligible.eq(True)].copy()
        assert len(outcomes) == 412392 and outcomes.court_type.isin(COURTS).all()
        from .checkpoints import load_checkpoint_rows
        from .cohort import classify_cohort
        rows, _ = load_checkpoint_rows(cfg)
        membership = classify_cohort(rows, cfg)
        rows["complete_policy"] = membership.retained
        rows["retention_reason"] = membership.retention_reason
    assert not rows.duplicated(["case_id", "origin_days"]).any()
    assert rows.case_id.isin(outcomes.case_id).all()
    rows["complete_twelve"] = rows[fields].notna().all(axis=1)
    complete_ids = set(rows.loc[rows.origin_days.gt(0) & rows.complete_policy, "case_id"])
    outcomes["complete_positive_checkpoint"] = outcomes.case_id.isin(complete_ids)
    summary = outcomes.loc[outcomes.complete_positive_checkpoint].groupby("court_type").size().reindex(COURTS, fill_value=0).rename("complete").reset_index()
    summary.loc[len(summary)] = ["Total", len(complete_ids)]
    counts = rows.loc[rows.complete_policy].groupby(["origin_days", "court_type"]).size().rename("complete").reset_index()
    counts = counts.set_index(["origin_days", "court_type"]).reindex(pd.MultiIndex.from_product([ORIGINS, COURTS], names=["origin_days", "court_type"]), fill_value=0).reset_index()
    return outcomes.loc[outcomes.complete_positive_checkpoint].copy(), rows.loc[rows.complete_policy].copy(), summary, counts



def plot_image(fig, alt, ident):
    import matplotlib.pyplot as plt
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    payload = base64.b64encode(stream.getvalue()).decode("ascii")
    return f'<figure id="{esc(ident)}"><img alt="{esc(alt)}" src="data:image/png;base64,{payload}"></figure>'




def survival_weighted_auc(frame, times, auc):
    """Match scikit-survival's event-distribution-weighted mean AUC."""
    import numpy as np
    from sksurv.nonparametric import SurvivalFunctionEstimator
    from .metrics import survival_target
    times, auc = np.asarray(times, dtype=float), np.asarray(auc, dtype=float)
    if len(times) < 2 or len(times) != len(auc) or not np.isfinite(auc).all():
        return np.nan
    survival = SurvivalFunctionEstimator().fit(survival_target(frame)).predict_proba(times)
    weights = -np.diff(np.r_[1., survival])
    return float(np.dot(auc, weights) / (1. - survival[-1])) if survival[-1] < 1 else np.nan


def add_weighted_auc(followup, daily, rows, cfg):
    """Add the native weighted summary from saved AUCs and matched outcomes."""
    import numpy as np
    from .dataset import pooled_frames
    result = followup.copy()
    result['followup_weighted_auc'] = np.nan
    keys = KEYS + ['evaluation_group']
    for day in ORIGINS:
        evaluation = pooled_frames(rows.loc[rows.origin_days.eq(day)].copy(), day, cfg)['test_evaluation']
        for group in ['ALL'] + cfg['populations']:
            subset = evaluation if group == 'ALL' else evaluation.loc[evaluation.court_type.eq(group)]
            if subset.empty:
                continue
            selected = result.index[result.origin_days.eq(day) & result.evaluation_group.eq(group)]
            for index in selected:
                row = result.loc[index]
                if row.family == 'random':
                    result.loc[index, 'followup_weighted_auc'] = .5 if bool(row.curve_supported) else np.nan
                    continue
                mask = np.ones(len(daily), dtype=bool)
                for key in keys:
                    mask &= daily[key].eq(row[key]).to_numpy()
                curve = daily.loc[mask].sort_values('time')
                if bool(row.curve_supported) and len(curve):
                    result.loc[index, 'followup_weighted_auc'] = survival_weighted_auc(subset, curve.time, curve.auc)
    return result


def render_plots(outcomes, score, followup, percentile=None, daily=None):
    import matplotlib.pyplot as plt
    plots = []
    for court in COURTS:
        fig, ax = plt.subplots(figsize=(5.5, 3.65))
        subset = outcomes.loc[outcomes.court_type.eq(court)]
        for complete, color, name in [(True, "#c97818", "Retained")]:
            frame = subset.loc[subset.complete_positive_checkpoint] if complete else subset
            if frame.empty:
                ax.plot([], [], color=color, label=f"{name}: n = 0")
                continue
            x, y = km_curve(frame.duration_days, frame.event_observed)
            ax.step(x, y, where="post", color=color, lw=1.8, label=f"{name}: n = {len(frame):,}")
        ax.set(title=court, xlabel="Days since registration", ylabel="KM survival S(t)", xlim=(0, 285), ylim=(0, 1.025))
        ax.legend(fontsize=8, loc="upper right", frameon=False)
        ax.grid(alpha=.16)
        plots.append(plot_image(fig, f"Registration-clock KM for {court}: retained filings", "km-" + court))
    km = '<div class="plot-grid">' + "".join(plots) + "</div>"
    return km, "" if score is None else render_window_comparison(score, followup, percentile, daily)


def render_window_comparison(score, followup, percentile=None, daily=None):
    """Compare IBS windows side by side, then show horizon-specific ranking metrics."""
    import matplotlib.pyplot as plt
    score = score.loc[score.specification.eq("full")].copy()
    followup = followup.loc[followup.specification.eq("full")].copy()
    if percentile is not None:
        percentile = percentile.loc[percentile.specification.eq("full")]
    if daily is not None:
        daily = daily.loc[daily.specification.eq("full")]
    merge_keys = KEYS + ["evaluation_group"]
    fixed = score.drop(columns=["harrell_c_tau30"], errors="ignore").merge(
        followup[merge_keys+["harrell_c_tau30"]], on=merge_keys, validate="one_to_one")
    windows = [
        ("next30", "Next 30 days after each checkpoint", fixed,
         [("brier", "Brier · next 30 days"), ("auc", "AUC · next 30 days"),
          ("harrell_c_tau30", "Harrell C · event time < 30 days"),
          ("uno_c_tau30_excludes_exact30", "Uno C · τ = 30 days")]),
        ("followup", "Across follow-up after each checkpoint", followup,
         [("followup_ibs", "IBS · supported follow-up interval"),
          ("followup_mean_auc", "Mean AUC · uniform over time"),
          ("harrell_c_followup", "Harrell C · all observed follow-up"),
          ("uno_c_followup", "Uno C · supported follow-up τ")])]
    if 'followup_weighted_auc' in followup:
        windows[-1][3].insert(2, ('followup_weighted_auc', 'Mean AUC · survival weighted'))
    if percentile is not None:
        percentile_summary = percentile[merge_keys+["ibs"]].drop_duplicates().rename(columns={"ibs": "percentile_ibs"})
        ibs = fixed.merge(followup[merge_keys+["followup_ibs"]], on=merge_keys, validate="one_to_one").merge(
            percentile_summary, on=merge_keys, validate="one_to_one")
        windows.insert(0, ("ibs", "IBS across evaluation windows · lower is better", ibs,
            [("integrated_brier", "IBS · residual days 5–30"),
             ("followup_ibs", "IBS · supported follow-up interval"),
             ("percentile_ibs", "IBS · 10th–90th percentile window")]))
        windows[-1][3].pop(0)  # The follow-up IBS now appears in the shared comparison row.
    output = []
    for window, heading, frame, metrics in windows:
        figures = []
        for metric, title in metrics:
            fig, ax = plt.subplots(figsize=(5.5, 3.65))
            for family, color in [("cox", "#2166ac"), ("rsf", "#18846c")]:
                for spec, style in [("full", "-")]:
                    part = frame.loc[frame.scope.eq("complete_case") & frame.evaluation_group.eq("ALL")
                                     & frame.family.eq(family) & frame.specification.eq(spec)]
                    part = part.loc[part.arm.eq("process") | (part.origin_days.eq(0) & part.arm.eq("context"))].sort_values("origin_days")
                    ax.plot(part.origin_days, part[metric], style,
                            marker="o", ms=4, lw=1.8,
                            markerfacecolor=color, markeredgecolor=color,
                            markeredgewidth=1.2, color=color, label=FAMILY[family])
            for family, color, style, marker in [("km", "#a66c00", "-.", "D"),
                                                  ("random", "#555555", ":", "x")]:
                part = frame.loc[frame.scope.eq("complete_case") & frame.evaluation_group.eq("ALL")
                                 & frame.family.eq(family)].sort_values("origin_days")
                if not part.empty:
                    ax.plot(part.origin_days, part[metric], linestyle=style, marker=marker,
                            ms=5, lw=1.7, markerfacecolor="white", markeredgewidth=1.2,
                            color=color, label=FAMILY[family], zorder=4 if family == "random" else 3)
            ax.set(title=title, xlabel="Checkpoint day", xticks=ORIGINS)
            if window == "ibs":
                maximum = frame.loc[frame.evaluation_group.eq("ALL"), [m for m, _ in metrics]].max().max()
                ax.set_ylim(0, max(.05, float(maximum) * 1.08))
            ax.grid(alpha=.16)
            ax.legend(fontsize=7, ncol=2, frameon=False, handlelength=3.8, columnspacing=1.2)
            identity = "metric-followup-followup_ibs" if window == "ibs" and metric == "followup_ibs" else f"metric-{window}-{metric}"
            figures.append(plot_image(fig, title, identity))
        grid_class = "ibs-windows" if window == "ibs" else "metric-window"
        output.append(f'<h3>{heading}</h3><div class="plot-grid {grid_class}">'+''.join(figures)+'</div>')
        if window == "ibs":
            output.append('<p>Identical model styles and vertical scales across the three IBS panels. '
                          'Each score averages prediction error over its labelled interval; smaller scores over longer intervals '
                          'do not by themselves indicate better predictions. Percentile and supported-follow-up bounds vary by checkpoint.</p>')
        if window == "followup":
            intervals = frame.loc[frame.evaluation_group.eq("ALL"),
                                  ["origin_days", "n", "followup_start", "followup_end"]].drop_duplicates().sort_values("origin_days")
            output.append('<p>Supported curve-scoring intervals, in days after each checkpoint:</p>'+table(intervals,
                [("origin_days", "Checkpoint", "int"), ("n", "Scored n", "int"),
                 ("followup_start", "Start day", "int"), ("followup_end", "End / Uno τ", "int")],
                identity="followup-window-summary"))
    if daily is not None:
        figures = []
        for day in ORIGINS:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            part = daily.loc[daily.origin_days.eq(day) & daily.evaluation_group.eq('ALL')]
            for family, color in [('cox', '#2166ac'), ('rsf', '#18846c'), ('km', '#a66c00')]:
                for spec, style in [('full', '-')]:
                    curve = part.loc[part.family.eq(family) & part.specification.eq(spec) &
                                     (part.arm.eq('process') | (part.arm.eq('context') & ((day == 0) | (family == 'km'))))].sort_values('time')
                    if not curve.empty:
                        ax.plot(curve.time, curve.auc, linestyle=style, color=color, lw=1.7,
                                label=FAMILY[family])
            ax.axhline(.5, color='#555555', linestyle=':', label='Random')
            ax.set(title=f'Checkpoint {day} · AUC over follow-up', xlabel='Days after checkpoint', ylabel='Cumulative/dynamic AUC', ylim=(0, 1))
            ax.grid(alpha=.16)
            ax.legend(fontsize=7, ncol=2, frameon=False)
            figures.append(plot_image(fig, f'AUC at each supported day after checkpoint {day}', f'auc-daily-{day}'))
        output.append('<h3>AUC at each supported time point</h3><p>Held-out pooled cases; curves end at the supported interval for each checkpoint. Random and KM have constant rankings and overlap at 0.5.</p><div class="plot-grid">'+''.join(figures)+'</div>')
    output.append('<p>Both windows use the same held-out cases at each checkpoint. Day 0 uses context; later points use process models. '
                  'Next-30-day concordance ranks by 1−S(30); both restricted C-indices exclude events exactly at day 30. '
                  'Follow-up concordance uses native model risk: Cox linear predictor, forest summed cumulative hazard, constant KM. '
                  'Harrell C uses all comparable observed pairs; Uno C truncates earlier-event times at the reported τ. '
                  'IBS and both mean AUCs use the reported supported daily interval. The survival-weighted mean follows scikit-survival and includes event mass through the first grid day. Intervals can differ across checkpoints; '
                  'these curves therefore also reflect changing cohorts and windows.</p>')
    output.append('<p>KM uses the development-fitted population survival curve. Random predicts S(t)=0.5 for every case '
                  'at every evaluated time. Both have constant case rankings, so their AUC and C-index curves overlap '
                  'at 0.5 where estimable (KM: hollow diamonds; Random: crosses). Their Brier and IBS values use the same '
                  'censoring adjustments and support rules as the other models.</p>')
    return ''.join(output)




def render_design_diagnostics(diagnostics):
    """Display fitting-design redundancy without thresholds or exclusion decisions."""
    details = []
    columns = [("feature", "Source predictor", "text"), ("df", "df", "int"),
        ("gvif", "GVIF", "number"), ("adjusted_gvif", "GVIF^(1/(2df))", "number"),
        ("vif_equivalent", "GVIF^(1/df)", "number")]
    for (scope, day, family, arm), data in diagnostics.items():
        title = f"{SCOPE[scope]} · day {day} · {arm}"
        population = f'{data["fitting_population"]}: {data["fitting_n"]:,} fitting cases'
        details.append(f'<details><summary>{esc(title)}</summary><p>{esc(population)}</p>'
            +table(data["gvif"], columns)
            +'<details><summary>Every encoded-column VIF</summary>'
            +table(data["vif"], [("encoded_feature", "Encoded column", "text"),
                ("source_feature", "Source predictor", "text"), ("vif", "VIF", "number")])+'</details>'
            +'<details><summary>Condition diagnostics</summary>'
            +table(data["condition"], [("component", "Component", "int"),
                ("eigenvalue", "Eigenvalue", "number"), ("condition_index", "Condition index", "number")])
            +'</details></details>')
    return ('<section id="design_diagnostics"><h2>Predictor redundancy diagnostics: VIF and GVIF</h2>'
        '<p>Full Coxnet fitting designs, after reference coding and constant/exact-alias handling. '
        'The fitting population is development (train plus validation), not held-out test cases. '
        'GVIF describes dependence on the other encoded predictors jointly; it does not identify one conflicting pair. '
        'Large values indicate redundancy and potentially unstable separate coefficient interpretations. '
        'No p-value or VIF/GVIF threshold removes predictors, and these diagnostics do not select models.</p>'
        +"".join(details)+'</section>')


def render_counts(summary, counts, cohorts):
    import pandas as pd
    top = summary[["court_type", "complete"]].copy()
    parts = []
    for origin in ORIGINS:
        part = counts.loc[counts.origin_days.eq(origin), ["court_type", "complete"]].copy()
        parts.append(f'<div><h3>Day {origin}</h3>' + table(part, [("court_type", "Court", "text"), ("complete", "Retained cases", "int")]) + '</div>')
        row = cohorts.loc[cohorts.scope.eq("complete_case") & cohorts.origin_days.eq(origin)].iloc[0]
        assert int(part.complete.sum()) == int(row.n_train + row.n_tune + row.n_test)
    split = cohorts.copy()
    split["all"] = split.n_train + split.n_tune + split.n_test
    split_table = table(split, [("origin_days", "Day", "int"), ("all", "Retained cases", "int"), ("n_train", "Train", "int"), ("n_tune", "Validation", "int"), ("n_test", "Test", "int"), ("n_test_evaluation", "Scored test", "int")])
    reasons = table(split, [("origin_days", "Day", "int"), ("n_observed", "Observed required predictors", "int"), ("n_recovered_before_endpoint", "Judged: recovered later", "int"), ("n_pending_unknown", "Pending: unknown stage", "int")])
    return '<section id="cohorts"><h2>Retained model cohort</h2><p>PA, PN and MS only; PTUN and DILMIL are excluded. Day 0 requires complete context. Later checkpoints require context and non-stage process fields. Missing setting delay or judge count is admitted when observed before the endpoint, or when the filing is pending/censored. Future values are never backfilled. Each checkpoint requires positive follow-up. Membership uses future information and describes a selected retrospective cohort.</p>' + table(top, [("court_type", "Court type", "text"), ("complete", "Unique retained filings at days 15–60", "int")]) + '<div class="plot-grid">' + ''.join(parts) + '</div>' + split_table + reasons + '</section>'


METRIC_COLUMNS = [("model", "Model", "text"), ("arm", "Arm", "text"), ("n", "Scored n", "int"), ("brier", "Brier", "number"), ("integrated_brier", "IBS 5–30", "number"), ("auc", "AUC", "number"), ("uno_c_tau30_excludes_exact30", "Uno C τ30*", "number"), ("harrell_c_observed_followup", "Harrell C†", "number")]


def render_metrics(score, followup):
    score = score.loc[score.specification.eq("full")]
    followup = followup.loc[followup.specification.eq("full")]
    score = score.merge(followup[KEYS+["evaluation_group", "harrell_c_tau30"]],
                        on=KEYS+["evaluation_group"], validate="one_to_one")
    columns30 = [("harrell_c_tau30", "Harrell C <30*", "number") if c[0] == "harrell_c_observed_followup" else c for c in METRIC_COLUMNS]
    note = 'Next-30-day metrics. Both C-indices rank by 1−S(30) and restrict earlier events to time <30 days; events exactly at day 30 remain cases for Brier/AUC. IBS covers days 5–30.'
    chunks = []
    for origin in ORIGINS:
        cards = []
        for scope in SCOPES:
            part = score.loc[score.evaluation_group.eq("ALL") & score.scope.eq(scope) & score.origin_days.eq(origin)].copy()
            part["model"] = part.family.map(FAMILY)
            part = part.sort_values(["arm", "family", "specification"])
            cards.append(f'<div><h3>{SCOPE[scope]}</h3>{table(part, columns30, identity=f"metrics-{scope}-{origin}")}</div>')
        chunks.append(f'<h3 class="checkpoint">Checkpoint {origin} · following 30 days</h3><div class="table-grid">' + "".join(cards) + '</div>')
    per_type = []
    for origin in ORIGINS:
        group = score.loc[score.origin_days.eq(origin) & ~score.evaluation_group.eq("ALL")].copy()
        group["model"] = group.family.map(FAMILY)
        group["cohort"] = group.scope.map(SCOPE)
        group["availability"] = ["Supported" if bool(s) else str(r) for s, r in zip(group.supported, group.reason)]
        columns = [("evaluation_group", "Court", "text"), ("cohort", "Cohort", "text")] + columns30 + [("availability", "Status", "text")]
        per_type.append(f'<details><summary>Day {origin} · {len(group)} court-type evaluations</summary>{table(group.sort_values(["evaluation_group", "scope", "arm", "family", "specification"]), columns)}</details>')
    extra = render_followup_metrics(followup)
    return '<section id="metrics"><h2>Pooled models · held-out metrics</h2><p>'+note+'</p>' + "".join(chunks) + '<details><summary>Next 30 days · all court-type evaluations</summary><p>PTUN and DILMIL are excluded.</p>' + "".join(per_type) + '</details>'+extra+'</section>'


def render_followup_metrics(frame):
    frame = frame.loc[frame.specification.eq("full")].copy()
    columns = [("model", "Model", "text"), ("arm", "Arm", "text"), 
               ("n", "Scored n", "int"), ("followup_start", "IBS/AUC start", "int"), ("followup_end", "End / τ", "int"),
               ("maximum_observed_residual_days", "Max observed follow-up", "int"),
               ("followup_ibs", "IBS", "number"), ("followup_mean_auc", "Mean AUC", "number"),
               ("brier_at_followup_end", "Brier at τ", "number"), ("auc_at_followup_end", "AUC at τ", "number"),
               ("harrell_c_followup", "Harrell C · all follow-up", "number"), ("uno_c_followup", "Uno C <τ", "number"),
               ("tail_reason", "Interval / tail support", "text"), ("reason", "Metric errors", "text")]
    if 'followup_weighted_auc' in frame:
        position = next(i for i, column in enumerate(columns) if column[0] == 'followup_mean_auc')
        columns[position] = ('followup_mean_auc', 'Uniform mean AUC', 'number')
        columns.insert(position+1, ('followup_weighted_auc', 'Survival-weighted AUC', 'number'))
    chunks = ['<h2>Across follow-up · full predictor models and references</h2><p>Residual days from each checkpoint. '
              'Harrell C uses all comparable observed pairs, including events after τ. '
              'Uno C uses native risk and earlier-event times strictly below τ. '
              'Curve metrics cover the first contiguous supported daily interval from day 5 onward; unsupported tails are excluded. '
              'The interval is shared across models within each checkpoint/court group. '
              'The censoring distribution is estimated on that evaluation group, as in the primary 30-day analysis. '
              'The original held-out scoring cohort and its 30-day calendar-eligibility rule are retained. '
              'This is an exploratory addition after earlier results; model selection still used 30-day validation Brier.</p>']
    frame = frame.copy()
    frame["model"] = frame.family.map(FAMILY)
    for day in ORIGINS:
        selected = frame.loc[frame.origin_days.eq(day)].sort_values(["arm", "family", "specification"])
        chunks.append(f'<h3>Checkpoint {day} · across follow-up</h3>'+table(selected.loc[selected.evaluation_group.eq("ALL")], columns,
                         identity=f"followup-metrics-{day}"))
        chunks.append('<details><summary>Court-type follow-up metrics</summary>'+table(
            selected.loc[~selected.evaluation_group.eq("ALL")].sort_values(["evaluation_group", "arm", "family", "specification"]),
            [("evaluation_group", "Court", "text")]+columns)+'</details>')
    return ''.join(chunks)


def render_coefficients(coefficients):
    coefficients = {key: frame for key, frame in coefficients.items() if key[-1] == "full"}
    chunks = []
    columns = [("encoded_feature", "Feature / encoded level", "text"), ("parameter", "Parameter", "text"), ("coefficient", "β", "number"), ("standard_error", "SE", "number"), ("nominal_p", "Exploratory nominal p", "p"), ("ratio", "Ratio", "number"), ("ratio_ci_lower", "95% low", "number"), ("ratio_ci_upper", "95% high", "number"), ("unit", "Unit / contrast", "text")]
    for scope in SCOPES:
        for origin in ORIGINS:
            cards = []
            for key, frame in coefficients.items():
                s, day, family, arm, spec = key
                if (s, day) != (scope, origin) or spec != "full":
                    continue
                title = f"{FAMILY[family]} · {arm} · {len(frame)} parameters"
                cards.append(f'<details data-coefficients="{esc("|".join(map(str, key)))}"><summary>{esc(title)}</summary>{table(frame, columns)}</details>')
            chunks.append(f'<h3>{SCOPE[scope]} · day {origin}</h3><div class="table-grid">' + "".join(cards) + '</div>')
    return '<section id="coefficients"><h2>Every Coxnet coefficient</h2><p>'+str(len(coefficients))+' coefficient tables with every retained encoded category and numeric predictor. Ratios are Cox hazard ratios. Coxnet uses Breslow ties and near-ridge elastic net with l1_ratio=1e-6. Approximate nominal Wald uncertainty ignores tuning and court clustering; these p-values do not determine inclusion. KM and forests have no regression coefficients.</p>' + "".join(chunks) + '</section>'




CSS = """
*{box-sizing:border-box}body{margin:16px;font:13px Arial,sans-serif;color:#111;background:#fff}
h1{font-size:23px;margin:0 0 10px}h2{font-size:19px;margin:0 0 10px}h3{font-size:14px;margin:12px 0 7px}
nav{display:flex;flex-wrap:wrap;gap:16px;margin:0 0 24px}a{color:#2166ac}section{margin:0 0 28px;scroll-margin-top:12px}
p{font-size:12px;color:#475569;margin:8px 0 12px;max-width:1250px;line-height:1.5}
table{border-collapse:collapse;font-size:12px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;border-bottom:1px solid #e0e5eb;text-align:right;vertical-align:top}th{background:#f3f6f9;color:#243d55;white-space:nowrap}.text{text-align:left}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f6f9fc}
.table-wrap{overflow-x:auto;max-width:100%}.table-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.plot-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.plot-grid.metric-window{grid-template-columns:repeat(2,minmax(0,1fr))}
.plot-grid.ibs-windows{grid-template-columns:repeat(3,minmax(0,1fr))}@media(max-width:850px){.plot-grid.ibs-windows{grid-template-columns:1fr}}
figure{margin:0;min-width:0}figure img{display:block;width:100%;height:auto}.stat-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:12px 0}.stat-grid>div{padding:12px 14px;border:1px solid #dbe3eb}.stat-grid span{display:block;color:#475569;font-size:12px}.stat-grid strong{display:block;font-size:32px;color:#173b5c;margin-top:6px}
details{min-width:0;border:1px solid #e0e5eb;padding:9px 11px;margin:8px 0}summary{cursor:pointer;font-weight:bold;color:#243d55;line-height:1.4}details[open]>summary{margin-bottom:10px}.checkpoint{border-top:1px solid #cbd5e1;padding-top:14px;font-size:16px}
.table-grid>details[open]{grid-column:1/-1}[data-coefficients] td:first-child{max-width:520px;overflow-wrap:anywhere}[data-coefficients] td:last-child{max-width:320px}
#design_diagnostics> .table-wrap{max-width:1150px}#cohorts> .table-wrap{max-width:1000px}footer{font-size:11px;color:#64748b;margin-top:24px}
@media(max-width:1050px){.table-grid{grid-template-columns:1fr}.plot-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:620px){body{margin:10px}.plot-grid,.plot-grid.metric-window,.stat-grid{grid-template-columns:1fr}th,td{padding:6px}h1{font-size:20px}}
@media print{details{break-inside:avoid}nav{display:none}body{margin:8px}h2{break-after:avoid}}
"""





from court_survival.km import km_curve


def render_fixed_windows(score, tables, cfg):
    """Four window-specific winners, matched-arm improvements and calibration."""
    import numpy as np
    import matplotlib.pyplot as plt
    windows=cfg["analysis_settings"]["target"]["windows"]
    target=cfg["analysis_settings"]["target"]
    selected=score.loc[score.evaluation_group.eq("ALL")]
    delta=tables["paired_ibs"]
    pooled=delta.loc[delta.evaluation_group.eq("ALL")]
    chunks=['<section id="comparison"><h2>Incremental predictive value of process information</h2><p>Every panel uses its own validation-selected winners. Positive context-minus-process differences favor process information. Comparisons within a checkpoint/window use identical cases, times and censoring weights. A smaller IBS in a longer window does not establish superior prediction: the tasks and late-event prevalence differ.</p>']
    for h in windows:
        fig,ax=plt.subplots(figsize=(6,3.7))
        for family,color in [("cox","#2166ac"),("rsf","#18846c")]:
            for arm,style,marker in [("context","--","o"),("process","-","s")]:
                part=selected.loc[selected.family.eq(family)&selected.arm.eq(arm)&selected.evaluation_window_days.eq(h)].sort_values("origin_days")
                ax.plot(part.origin_days,part.integrated_brier,linestyle=style,marker=marker,color=color,label=f"{FAMILY[family]} · {ARM[arm]}")
        for family,color in [("km","#a66c00"),("random","#555555")]:
            part=selected.loc[selected.family.eq(family)&selected.evaluation_window_days.eq(h)].sort_values("origin_days")
            ax.plot(part.origin_days,part.integrated_brier,":",color=color,label=FAMILY[family])
        ax.set(title=f"IBS 1–{h} · separately tuned models",xlabel="Checkpoint day",ylabel="IBS",xticks=ORIGINS)
        ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout()
        chunks.append(plot_image(fig,f"Absolute IBS for window 1 to {h}",f"ibs-window-{h}"))
    for h in windows:
        fig,ax=plt.subplots(figsize=(6,3.7))
        for family,color,offset in [("cox","#2166ac",-.8),("rsf","#18846c",.8)]:
            part=pooled.loc[pooled.family.eq(family)&pooled.evaluation_window_days.eq(h)].sort_values("origin_days")
            low=part.delta_ibs-part.lower;high=part.upper-part.delta_ibs
            ax.plot(part.origin_days+offset,part.delta_ibs,"o-",color=color,label=FAMILY[family])
            ax.vlines(part.origin_days+offset,part.lower,part.upper,color=color)
        ax.axhline(0,color="gray",lw=1);ax.set(title=f"Added process information · IBS 1–{h}",xlabel="Checkpoint day",ylabel="IBS(Context) − IBS(Context + process)",xticks=[15,30,45,60])
        ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
        chunks.append(plot_image(fig,f"Paired IBS improvement for window {h}",f"delta-ibs-{h}"))
    view=target["diagnostic_window"]
    bands=tables["paired_brier_daily"]
    for day in (15,30,45,60):
        fig,ax=plt.subplots(figsize=(6,3.6))
        for family,color in [("cox","#2166ac"),("rsf","#18846c")]:
            part=bands.loc[bands.origin_days.eq(day)&bands.evaluation_group.eq("ALL")&bands.tuning_window_days.eq(view)&bands.family.eq(family)].sort_values("time")
            ax.plot(part.time,part.difference,color=color,label=FAMILY[family]);ax.fill_between(part.time,part.lower,part.upper,color=color,alpha=.15)
        ax.axhline(0,color="gray",lw=1);ax.set(title=f"Checkpoint {day} · winners tuned over 1–{view}",xlabel="Residual days",ylabel="Brier(Context) − Brier(Context + process)")
        ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
        chunks.append(plot_image(fig,f"Daily paired Brier differences at checkpoint {day}",f"delta-brier-day-{day}"))
    cols=[("origin_days","Checkpoint","int"),("evaluation_window_days","Window endpoint","int"),("family","Model","text"),
          ("n","Cases","int"),("delta_ibs","ΔIBS, positive favors process","number"),("lower","95% lower","number"),("upper","95% upper","number"),("supported","CI supported","text")]
    chunks.append(table(pooled,cols))
    chunks.append('<details><summary>Every court-type paired comparison</summary>'+table(delta,[("evaluation_group","Group","text")]+cols)+'</details>')
    chunks.append('<p>Intervals condition on the fitted/selected models. Whole courts are paired across arms, and reverse-KM censoring weights are re-estimated in each draw. Daily bands are pointwise, not simultaneous. Day 0 has context only, so no invented process-improvement estimate is shown.</p></section>')
    metrics=['<section id="metrics"><h2>Held-out performance in each exact window</h2><p>IBS is the validation selection metric. AUC/concordance describe discrimination and have separate availability; their failure does not invalidate IBS. Uno C and Harrell C here rank by judgment probability at the window endpoint, with earlier events strictly before that endpoint. Unsupported windows are not silently truncated. KM is development-fitted; Random always predicts 0.5.</p>']
    columns=[("origin_days","Checkpoint","int"),("evaluation_window_days","Window endpoint","int"),("family","Model","text"),("arm","Information arm","text"),("n","Cases","int"),("integrated_brier","IBS from day 1","number"),("brier","Brier at endpoint","number"),("auc","AUC at endpoint","number"),("uno_c","Uno C","number"),("harrell_c","Harrell C","number"),("reason","IBS support reason","text")]
    metrics.append(table(selected,columns))
    metrics.append('<details><summary>All court-type results</summary>'+table(score,[("evaluation_group","Group","text")]+columns)+'</details>')
    support=tables["window_support"]
    end=support.loc[support.time.isin(windows)]
    metrics.append('<details><summary>Event timing and censoring support</summary>'+table(end,[("origin_days","Checkpoint","int"),("evaluation_group","Group","text"),("time","Residual horizon","int"),("n","Cases","int"),("cases","Judged by horizon","int"),("controls","Observed beyond horizon","int"),("g_h","Censoring survival G","number"),("effective_n","Effective n","number"),("reason","Support reason","text")])+'</details>')
    metrics.append('</section>')
    calibration=['<section id="calibration"><h2>Calibration of checkpoint predictions</h2>']
    cal=tables["calibration"]
    for family in ("cox","rsf"):
        fig,axes=plt.subplots(1,len(target["report_horizons"]),figsize=(14,4),squeeze=False)
        for ax,h in zip(axes[0],target["report_horizons"]):
            for arm,color in [("context","#2166ac"),("process","#b35806")]:
                part=cal.loc[cal.origin_days.eq(target["calibration_checkpoint"])&cal.tuning_window_days.eq(view)&cal.evaluation_group.eq("ALL")&cal.family.eq(family)&cal.arm.eq(arm)&cal.time.eq(h)&cal.supported]
                ax.errorbar(part.predicted_risk,part.observed_km_risk,yerr=[part.observed_km_risk-part.lower,part.upper-part.observed_km_risk],fmt="o-",capsize=3,color=color,label=ARM[arm])
            ax.plot([0,1],[0,1],"--",color="gray");ax.set(title=f"Residual day {h}",xlabel="Predicted judgment probability",ylabel="Observed KM judgment probability",xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(f"{FAMILY[family]} · checkpoint {target['calibration_checkpoint']} · tuned on 1–{view}");fig.tight_layout()
        calibration.append(plot_image(fig,f"Calibration for {family}",f"calibration-{family}"))
    calibration.append('<p>Pointwise within-bin KM intervals; unsupported bins are omitted. The displayed checkpoint and tuning window are editable notebook settings.</p></section>')
    return ''.join(chunks),''.join(metrics),''.join(calibration)
