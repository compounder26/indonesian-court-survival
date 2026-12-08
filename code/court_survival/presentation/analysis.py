"""Short notebook calls for retained-cohort diagnostics and full saved results."""
import base64
import json

import pandas as pd
from bs4 import BeautifulSoup
from IPython.display import HTML

from court_survival.runtime import ROOT, sha256

STYLE = '''<style>
.pooled-notebook{max-width:100%;font:13px/1.5 system-ui,sans-serif}
.pooled-notebook table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
.pooled-notebook th,.pooled-notebook td{padding:6px 8px;border-bottom:1px solid #ddd;text-align:right;vertical-align:top}
.pooled-notebook .text,.pooled-notebook td:first-child,.pooled-notebook th:first-child{text-align:left}
.pooled-notebook th{background:#f1f5f9}.pooled-notebook .table-wrap{overflow:auto;max-width:100%}
.pooled-notebook .plot-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.pooled-notebook .ibs-windows{grid-template-columns:repeat(3,minmax(0,1fr))}
.pooled-notebook figure{margin:0;min-width:0}.pooled-notebook img{max-width:100%;height:auto}
.pooled-notebook details{padding:8px;border:1px solid #ddd;margin:8px 0;max-width:100%;overflow:auto}
.pooled-notebook summary{cursor:pointer;font-weight:600}.pooled-notebook td{overflow-wrap:anywhere}
@media(max-width:700px){.pooled-notebook .plot-grid{grid-template-columns:1fr}}
</style>'''


def training_diagnostics(output=None):
    """Training-only retained-cohort counts and correlations; never fit an estimator."""
    from court_survival.pooled.checkpoints import load_checkpoint_rows
    from court_survival.pooled.training import expanded_config, select_cohort, ORIGINS
    cfg = expanded_config()
    rows, _ = load_checkpoint_rows(cfg)
    counts, correlations = [], {}
    for day in ORIGINS:
        complete = select_cohort(rows, 'complete_case', day, cfg)
        counts.append(complete.groupby('partition').size().rename(day))
        if day:
            train = complete.loc[complete.partition.eq('train'), cfg['features']['process']]
            correlations[day] = train.astype(float).corr(method='spearman')
    counts = pd.DataFrame(counts).rename_axis('checkpoint_day')
    output = ROOT / "outputs" if output is None else output
    (output / "tables").mkdir(parents=True, exist_ok=True)
    counts.to_csv(output / "tables/complete_checkpoint_splits.csv")
    pd.concat(correlations, names=['checkpoint_day','feature']).to_csv(
        output / "tables/training_process_correlations.csv")
    return counts, correlations


def _discrimination_html(score, cfg):
    """Summarize pooled discrimination using the saved day-90 tuning winners."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    from sksurv.metrics import cumulative_dynamic_auc
    from ..pooled.display import ARM, FAMILY, plot_image, survival_weighted_auc, table
    from ..pooled.metrics import metric_support, survival_target
    from ..pooled.training import ORIGINS, directory_for
    from ..pooled.windows import MODEL_KEYS, load_curves

    horizon = 90
    end = min(180, max(cfg["analysis_settings"]["target"]["windows"]))
    selected = score.loc[score.evaluation_group.eq("ALL") &
                         score.evaluation_window_days.eq(horizon) &
                         score.tuning_window_days.eq(horizon) & score.family.isin(("cox", "rsf"))]
    if selected.empty:
        return "<p>Discrimination summary requires saved winners tuned on IBS through day 90.</p>"

    days = np.arange(1, end + 1)
    outcomes, curves = {}, {}
    for day, models in selected.groupby("origin_days", sort=True):
        # All fits use the same scoring population as the checkpoint's saved KM.
        km = directory_for(("complete_case", day, "full", "km", "context", 0))
        test = pd.read_parquet(km / "predictions.parquet").sort_values("case_id")
        evaluation = test.loc[test.score_member]
        outcomes[day] = evaluation
        y = survival_target(evaluation)
        support = metric_support(y, y, days, cfg).supported.to_numpy()
        times = days[support]
        if len(times):
            target = y.copy()
            # Later judgments are controls at every displayed day. Only events
            # up to the last supported day require event-time censoring weights.
            target["event"][target["time"] > times[-1]] = False
        for row in models.itertuples():
            auc = np.full(len(days), np.nan)
            if len(times):
                task = tuple(getattr(row, key) for key in MODEL_KEYS)
                survival = load_curves(task, test, evaluation, times)
                auc[support] = cumulative_dynamic_auc(y, target, 1 - survival, times)[0]
            curves[day, row.family, row.arm] = auc

    early = days <= horizon
    common = np.isfinite(np.stack(list(curves.values()))[:, early]).all(axis=0)
    supported_days = days[early][common]
    interval = (supported_days if len(supported_days) >= 2 and supported_days[-1] == horizon
                and np.all(np.diff(supported_days) == 1) else np.array([], dtype=int))

    colors = {"cox": "#2166ac", "rsf": "#18846c"}
    styles = {"context": "--", "process": "-"}
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.3), sharex=True, sharey=True, layout="constrained")
    for day, ax in zip(ORIGINS, axes.flat):
        ax.axhline(.5, color="#64748b", ls=":", lw=1)
        for marker in (30, 90):
            ax.axvline(marker, color="#94a3b8", lw=.7, alpha=.65)
        for (origin, family, arm), auc in curves.items():
            if origin == day:
                ax.plot(days, auc, color=colors[family], ls=styles[arm], lw=1.7)
        ax.set(title=f"Checkpoint day {day}", xlim=(1, end), ylim=(0, 1),
               xticks=[t for t in (1, 30, 60, 90, 120, 150, 180) if t <= end])
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="y", alpha=.18)
    legend = axes.flat[-1]
    legend.axis("off")
    handles = ([Line2D([0], [0], color=color, label=FAMILY[family]) for family, color in colors.items()]
               + [Line2D([0], [0], color="#172033", ls=style, label=ARM[arm]) for arm, style in styles.items()]
               + [Line2D([0], [0], color="#64748b", ls=":", label="Tied ranking (0.5)")])
    legend.legend(handles=handles, loc="center", frameon=False)
    fig.supxlabel("Residual days after checkpoint")
    fig.supylabel("Cumulative/dynamic AUC")
    figure = plot_image(fig, "Pooled cumulative/dynamic AUC by checkpoint and residual day", "discrimination-auc")

    records = []
    for row in selected.itertuples():
        uniform = weighted = np.nan
        bounds = "Unavailable"
        if len(interval):
            auc = curves[row.origin_days, row.family, row.arm][interval - 1]
            uniform = np.trapezoid(auc, interval) / (interval[-1] - interval[0])
            weighted = survival_weighted_auc(outcomes[row.origin_days], interval, auc)
            bounds = f"{interval[0]}–{interval[-1]}"
        records.append(dict(day=row.origin_days, model=FAMILY[row.family], arm=row.arm,
                            n=row.n, interval=bounds, harrell=row.harrell_c, uno=row.uno_c,
                            uniform=uniform, weighted=weighted))
    summary = table(pd.DataFrame(records), [
        ("day", "Checkpoint", "int"), ("model", "Model", "text"), ("arm", "Arm", "text"),
        ("n", "Test cases", "int"), ("interval", "Mean AUC days", "text"),
        ("harrell", "Harrell C", "number"), ("uno", "Uno IPCW C", "number"),
        ("uniform", "Uniform mean AUC", "number"), ("weighted", "Survival-weighted mean AUC", "number"),
    ], identity="discrimination-summary")
    return (
        "<h3>Pooled discrimination of the 1–90 day IBS winners</h3>"
        f"<p>Daily AUC ranks cases by judgment probability at each supported residual day through day {end}. "
        "Vertical guides mark days 30 and 90. Blank stretches indicate insufficient support.</p>"
        + figure + "<p>Both concordance estimates use the saved day-90 judgment risk and count pairs "
        "whose earlier event precedes day 90. Both mean AUCs use the common supported daily grid "
        "ending at day 90. Uniform mean AUC averages over time; survival-weighted mean AUC uses "
        "Kaplan–Meier event-probability weights, following scikit-survival.</p>" + summary
    )


def _calibration_html(cfg):
    """Show each saved tuning window at each checkpoint, using pooled bins."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ..pooled.display import ARM, FAMILY, plot_image
    from ..pooled.training import ORIGINS, OUT

    target = cfg["analysis_settings"]["target"]
    horizons = target["report_horizons"]
    families = ("cox", "rsf")
    colors = {"context": "#2166ac", "process": "#b35806"}
    sections = [
        '<section id="calibration"><h2>Calibration of checkpoint predictions</h2>'
        '<p>Choose a checkpoint and tuning window. Each figure shows Coxnet and forest '
        'calibration at the configured prediction horizons for the same saved fits. '
        'Error bars are pointwise 95% within-bin Kaplan–Meier intervals. Only supported bins '
        'are plotted. The diagonal represents perfect calibration.</p>'
    ]
    for day in ORIGINS:
        checkpoint = pd.read_csv(OUT / f"evaluation/complete_case/s{day}/full/calibration.csv")
        pooled = checkpoint.loc[checkpoint.evaluation_group.eq("ALL") & checkpoint.family.isin(families)
                                & checkpoint.evaluation_window_days.eq(checkpoint.tuning_window_days)
                                & checkpoint.supported]
        checkpoint_open = " open" if day == target["calibration_checkpoint"] else ""
        sections.append(f"<details{checkpoint_open}><summary>Checkpoint day {day}</summary>")
        for window in target["windows"]:
            fitted = pooled.loc[pooled.tuning_window_days.eq(window)]
            fig, axes = plt.subplots(len(families), len(horizons), figsize=(4 * len(horizons), 6.5),
                                     sharex=True, sharey=True, squeeze=False, layout="constrained")
            for family, row_axes in zip(families, axes):
                for horizon, ax in zip(horizons, row_axes):
                    bins = fitted.loc[fitted.family.eq(family) & fitted.time.eq(horizon)]
                    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
                    for arm, part in bins.groupby("arm"):
                        part = part.sort_values("predicted_risk")
                        ax.errorbar(part.predicted_risk, part.observed_km_risk,
                                    yerr=[part.observed_km_risk - part.lower, part.upper - part.observed_km_risk],
                                    fmt="o-", ms=4, capsize=3, color=colors[arm])
                    if bins.empty:
                        ax.text(.5, .12, "No supported bins", transform=ax.transAxes, ha="center")
                    ax.set(title=f"{FAMILY[family]} · residual day {horizon}", xlim=(0, 1), ylim=(0, 1))
                    ax.grid(alpha=.15)
            handles = [Line2D([0], [0], color=color, marker="o", label=ARM[arm])
                       for arm, color in colors.items() if arm in set(fitted.arm)]
            if handles:
                axes[0, 0].legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
            fig.supxlabel("Predicted judgment probability")
            fig.supylabel("Observed KM judgment probability")
            title = f"Calibration at checkpoint day {day} · tuned on IBS 1–{window}"
            fig.suptitle(title)
            window_open = " open" if window == target["diagnostic_window"] else ""
            sections.append(f"<details{window_open}><summary>Tuned on IBS 1–{window}</summary>"
                            + plot_image(fig, title, f"calibration-day{day}-window{window}") + "</details>")
        sections.append("</details>")
    return "".join(sections) + "</section>"


def notebook_results():
    """Validate the actual report, embed its full tables, and save its figure bytes.

    All coefficients and settings are included; there is no pandas row limit,
    external iframe or requirement to reopen the standalone results page.
    """
    from court_survival.pooled.report import HTML as REPORT, load_results, load_diagnostics
    from .concordance import concordance_html
    receipt, inventory, score, _ = load_results()
    load_diagnostics(inventory)
    soup = BeautifulSoup(REPORT.read_text('utf-8'), 'html.parser')
    provenance = json.loads(soup.select_one('#provenance').string)
    assert provenance['fit_experiment_signature'] == receipt['experiment_signature']
    if provenance.get('active_specifications') != ['full']:
        raise ValueError('Saved report predates the full-only revision; regenerate only when execution is authorized')
    for relative, digest in provenance['source_sha256'].items():
        assert sha256(ROOT/relative) == digest, f'Stale report input: {relative}'
    results = {}
    for identity in ['features','design_diagnostics','cohorts','km','tuning','metrics','calibration','coefficients','parameters','forest']:
        node = soup.select_one(f'#{identity}')
        assert node is not None, identity
        fragment = str(node)
        if identity == 'metrics':
            fragment += _discrimination_html(score, receipt['config'])
            fragment += concordance_html(score, receipt['config'])
        if identity == 'calibration':
            fragment = _calibration_html(receipt['config'])
        if identity == 'features':
            # Category dictionaries and structural aliases follow the feature section.
            for sibling in node.find_next_siblings():
                if sibling.name == 'section':
                    break
                fragment += str(sibling)
        results[identity] = HTML(STYLE+'<div class="pooled-notebook">'+fragment+'</div>')
    results['comparison'] = HTML(STYLE+'<div class="pooled-notebook">'+str(soup.select_one('#comparison'))+'</div>')
    for figure in soup.select('figure[id]'):
        image = figure.find('img')
        if image and image.get('src','').startswith('data:image/png;base64,'):
            (ROOT/'outputs/figures'/f'pooled_{figure["id"]}.png').write_bytes(
                base64.b64decode(image['src'].split(',', 1)[1]))

    return results
