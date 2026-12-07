"""Section 7-style matched figures for the supplementary reduced Coxnet fits."""
import base64
from io import BytesIO

from IPython.display import HTML
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..parametric.evaluation import FAMILIES as BENCHMARKS
from ..parametric.report import _table
from ..presentation.analysis import STYLE
from .backward_cox import FAMILY as BACKWARD
from .reduced_cox import DAYS, FAMILY

FAMILIES = {**BENCHMARKS, FAMILY: ("One-pass Coxnet", "#7c3aed"),
            BACKWARD: ("Backward Coxnet", "#b91c1c")}
PLOT_FAMILIES = {key: value for key, value in FAMILIES.items() if key != FAMILY}
ARMS = ("context", "process")
IBS_TIE = 1e-6


def _figure(fig, description):
    with BytesIO() as image:
        fig.savefig(image, format="png", dpi=125, bbox_inches="tight", facecolor="white")
        data = base64.b64encode(image.getvalue()).decode("ascii")
    plt.close(fig)
    return f'<figure><img alt="{description}" style="max-width:100%" src="data:image/png;base64,{data}"></figure>'


def _details(title, body, opened=False):
    return f'<details{" open" if opened else ""}><summary>{title}</summary>{body}</details>'


def _html(body):
    return HTML(STYLE + '<div class="pooled-notebook">' + body + '</div>')


def _ibs(tables, target):
    scores = tables["scores"]
    parts = []
    for window in target["windows"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), squeeze=False)
        for ax, arm in zip(axes[0], ARMS):
            checkpoints = DAYS if arm == "context" else DAYS[1:]
            for family, (label, color) in PLOT_FAMILIES.items():
                rows = scores.query("window == @window and arm == @arm and family == @family")
                values = rows.set_index("day").test_ibs.reindex(checkpoints)
                ax.plot(checkpoints, values, "o-", label=label, color=color, ms=4)
            ax.set(title=f"{arm} · residual days 1–{window}", xlabel="Checkpoint day",
                   ylabel="IBS ↓", xticks=checkpoints)
            ax.grid(alpha=.15)
        axes[0, 0].legend(fontsize=8, ncol=2)
        fig.tight_layout()
        parts.append(_figure(fig, f"Matched IBS over residual days 1 to {window}"))
    keys = ["day", "arm", "window"]
    reduced = scores.loc[scores.family.isin((FAMILY, BACKWARD)), keys + ["family", "n", "test_ibs", "reason"]]
    full = scores.loc[scores.family.eq("cox"), keys + ["test_ibs"]].rename(columns={"test_ibs": "ibs_full"})
    one_pass = reduced.loc[reduced.family.eq(FAMILY), keys + ["test_ibs"]].rename(
        columns={"test_ibs": "ibs_one_pass"})
    delta = reduced.merge(full, on=keys, validate="many_to_one").merge(
        one_pass, on=keys, how="left", validate="many_to_one")
    delta["ibs_minus_full"] = delta.test_ibs - delta.ibs_full
    delta["ibs_minus_one_pass"] = (delta.test_ibs - delta.ibs_one_pass).where(delta.family.eq(BACKWARD))
    for family in (FAMILY, BACKWARD):
        differences = delta.loc[delta.family.eq(family), "ibs_minus_full"].dropna()
        if len(differences):
            parts.insert(0, f"<p>{FAMILIES[family][0]} had lower IBS than full Coxnet in "
                            f"{int(differences.lt(-IBS_TIE).sum())} of {len(differences)} supported comparisons. "
                            f"The median IBS difference was {differences.median():+.4f}.</p>")
    direct = delta.ibs_minus_one_pass.dropna()
    if len(direct):
        parts.insert(0, f"<p>Backward Coxnet had lower IBS than one-pass Coxnet in "
                        f"{int(direct.lt(-IBS_TIE).sum())} of {len(direct)} matched comparisons. "
                        "The counts treat absolute IBS differences of 0.000001 or less as ties.</p>")
    delta["family"] = delta.family.map(lambda family: FAMILIES[family][0])
    parts.append(_details("Reduced models versus their matched Coxnet benchmarks", _table(delta), True))
    return "".join(parts)


def _contrasts(tables, target):
    contrasts, bands = tables["contrasts"], tables["bands"]
    families = {key: value for key, value in PLOT_FAMILIES.items() if key != "km"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), squeeze=False)
    for ax, window in zip(axes.ravel(), target["windows"]):
        for offset, (family, (label, color)) in zip(np.linspace(-1.2, 1.2, len(families)), families.items()):
            rows = contrasts.query("window == @window and family == @family")
            ax.scatter(rows.day + offset, rows.delta_ibs, color=color, label=label, s=20)
            ax.vlines(rows.day + offset, rows.lower, rows.upper, color=color)
        ax.axhline(0, color="gray", lw=.8)
        ax.set(title=f"Residual days 1–{window}", xlabel="Checkpoint day",
               ylabel="IBS(context) − IBS(process)", xticks=DAYS[1:])
        ax.grid(alpha=.15)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    parts = [_figure(fig, "Paired context versus process IBS differences with whole-court intervals")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), squeeze=False)
    for ax, day in zip(axes.ravel(), DAYS[1:]):
        for family, (label, color) in families.items():
            rows = bands.query("day == @day and family == @family").sort_values("time")
            ax.plot(rows.time, rows.difference, color=color, label=label, lw=1.3)
            ax.fill_between(rows.time, rows.lower, rows.upper, color=color, alpha=.12)
        ax.axhline(0, color="gray", lw=.8)
        ax.set(title=f"Checkpoint day {day}", xlabel="Residual day",
               ylabel="Brier(context) − Brier(process)")
        ax.grid(alpha=.15)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(f'Daily information gain · tuned on IBS 1–{target["diagnostic_window"]}')
    fig.tight_layout()
    parts.append(_figure(fig, "Daily Brier differences with pointwise whole-court intervals"))
    parts.append(_details("Paired court contrasts", _table(contrasts)))
    return "".join(parts)


def _discrimination(tables, target):
    daily = tables["daily"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True, squeeze=False)
    for ax, day in zip(axes.ravel(), DAYS):
        for family, (label, color) in PLOT_FAMILIES.items():
            for arm, style in zip(ARMS, ("--", "-")):
                rows = daily.query("day == @day and family == @family and arm == @arm").sort_values("time")
                ax.plot(rows.time, rows.auc, color=color, ls=style, lw=1.2, label=f"{label} · {arm}")
        ax.axhline(.5, color="gray", lw=.8, ls=":")
        ax.set(title=f"Checkpoint day {day}", xlabel="Residual day",
               ylabel="Cumulative/dynamic AUC", ylim=(0, 1))
        ax.grid(alpha=.15)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].legend(*axes.ravel()[1].get_legend_handles_labels(), fontsize=8, loc="center")
    fig.suptitle(f'Matched discrimination · tuned on IBS 1–{target["diagnostic_window"]}')
    fig.tight_layout()
    return _figure(fig, "Matched cumulative dynamic AUC") + _details(
        "All matched endpoint and exact-window metrics", _table(tables["scores"],
            ["day", "arm", "window", "family", "n", "test_ibs", "brier", "auc",
             "harrell_c", "uno_c", "supported_ibs", "reason", "metric_errors"]))


def _calibration(tables, target):
    calibration = tables["calibration"]
    parts = []
    horizons = target["report_horizons"]
    for day in DAYS:
        panels = []
        for window in target["windows"]:
            selection = calibration.query("day == @day and window == @window and supported")
            fig, axes = plt.subplots(len(PLOT_FAMILIES), len(horizons), figsize=(12, 2.2*len(PLOT_FAMILIES)),
                                     sharex=True, sharey=True, squeeze=False)
            for row, (family, (label, _)) in enumerate(PLOT_FAMILIES.items()):
                available_arms = set(selection.loc[selection.family.eq(family), "arm"])
                for ax, h in zip(axes[row], horizons):
                    ax.plot([0, 1], [0, 1], "--", color="gray", lw=.8)
                    for arm, color in zip(ARMS, ("#2563eb", "#059669")):
                        part = selection.query("family == @family and time == @h and arm == @arm")
                        part = part.sort_values("predicted_risk")
                        ax.plot(part.predicted_risk, part.observed_km_risk, "o-", ms=3, color=color, label=arm)
                        ax.vlines(part.predicted_risk, part.lower, part.upper, color=color, alpha=.6)
                    if family in (FAMILY, BACKWARD) and not available_arms:
                        ax.text(.5, .85, "Reduced calibration unavailable", ha="center", transform=ax.transAxes,
                                fontsize=8, color="#475569")
                    ax.set(title=f"{label} · day {h}", xlim=(0, 1), ylim=(0, 1))
                    ax.grid(alpha=.1)
            axes[0, 0].legend(fontsize=7)
            fig.supxlabel("Predicted judgment probability")
            fig.supylabel("Observed KM judgment probability")
            fig.tight_layout()
            panels.append(_details(f"Tuned on IBS 1–{window}", _figure(fig, "Matched KM calibration"),
                                   window == target["diagnostic_window"]))
        parts.append(_details(f"Checkpoint day {day}", "".join(panels), day == target["calibration_checkpoint"]))
    return "".join(parts)


def notebook_figures(tables, target):
    return {name: _html(render(tables, target)) for name, render in (
        ("ibs", _ibs), ("contrasts", _contrasts), ("discrimination", _discrimination),
        ("calibration", _calibration))}


def notebook_selection(tables):
    screens = tables["screens"]
    fitted = screens.loc[screens.status.str.startswith("fitted")]
    failed = int(fitted.reduced_p_ge_05.gt(0).sum())
    changed = int(fitted.alpha.ne(fitted.full_alpha).sum())
    edge = int(fitted.alpha_at_grid_edge.eq(True).sum())
    summary = (f"<p>{len(fitted)}/{len(screens)} reduced fits. "
               f"{failed}/{len(fitted)} contain at least one retained coefficient with reduced p ≥ 0.05. "
               f"{changed}/{len(fitted)} selected a different alpha from the full model "
               f"and {edge}/{len(fitted)} landed at a reduced grid edge.</p>")
    coeff = tables["coefficients"].copy()
    for name in ("full_nominal_p", "reduced_nominal_p"):
        coeff[name] = coeff[name].map(lambda p: f"{p:.4g}")
    screen_display = screens.copy()
    candidates = tables["candidates"].copy()
    for frame, columns in ((screen_display, ("full_alpha", "alpha")), (candidates, ("alpha", "l1_ratio"))):
        for name in columns:
            frame[name] = frame[name].map(lambda value: f"{value:.4g}", na_action="ignore")
    return _html(summary + _table(screen_display) +
        _details("Every reduced coefficient and its two nominal p-values", _table(coeff)) +
        _details("All reduced validation-grid candidates", _table(candidates)) +
        _details("Development refit failures", _table(tables["refit_failures"])))


def _p_label(value):
    return "<1e-300" if value == 0 else f"{value:.4g}"


def backward_predictor_summary(tables):
    """One row per final fit, using its development path at the selected alpha."""
    trace = tables["trace"]
    records = []
    for fit in tables["selection"].sort_values(["day", "arm", "window"]).itertuples(index=False):
        path = trace.loc[trace.day.eq(fit.day) & trace.arm.eq(fit.arm)]
        train = path.loc[path.phase.eq("train")]
        development = path.loc[path.phase.eq("development") & path.alpha.eq(fit.alpha)]
        final = development.loc[development.step.eq(development.step.max()) & ~development.removed]
        if len(final) != fit.final_block_count:
            raise ValueError(f"Final joint tests differ from the recorded fit at day {fit.day}/{fit.arm}/{fit.window}")
        kept = ", ".join(f"{row.source_feature} (p={_p_label(row.nominal_p)}, df={row.df:g})"
                         for row in final.itertuples(index=False))
        records.append(dict(checkpoint=fit.day, arm=fit.arm, window=fit.window, kept=kept or "None",
            dropped_train=", ".join(train.loc[train.removed, "source_feature"]) or "None",
            dropped_development=", ".join(development.loc[development.removed, "source_feature"]) or "None"))
    return pd.DataFrame(records)


def notebook_backward(tables):
    selection = tables["selection"].copy()
    trace = tables["trace"].copy()
    candidates = tables["candidates"].copy()
    predictors = backward_predictor_summary(tables).rename(columns={
        "checkpoint": "Checkpoint day", "arm": "Arm", "window": "Tuning window",
        "kept": "Kept with final joint p and df", "dropped_train": "Dropped on train",
        "dropped_development": "Dropped on development",
    })
    predictors["Tuning window"] = predictors["Tuning window"].map(lambda day: f"1–{day}")
    refinements = int(selection.final_block_count.lt(selection.training_block_count).sum())
    passed = int(selection.max_final_nominal_p.lt(.05).sum())
    summary = (f"<p>{len(selection)} window-specific fits. "
               f"All retained blocks pass the nominal cutoff in {passed} nonempty fits. "
               f"Development refinement removed additional blocks in {refinements} fits.</p>")
    for frame in (selection, trace, candidates):
        frame["alpha"] = frame.alpha.map(lambda value: f"{value:.4g}")
        frame.drop(columns="family", inplace=True)
    for frame, column in ((selection, "max_final_nominal_p"), (trace, "nominal_p")):
        frame[column] = frame[column].map(_p_label, na_action="ignore")
    removed = trace.loc[trace.removed]
    return _html(summary + '<h3>Predictors kept and dropped in each final fit</h3>'
        '<p>Joint p-values use the final development fit at the selected alpha. '
        'Dropped predictors are absent from that fit.</p>'
        '<style>.backward-predictors th:nth-child(n+4),'
        '.backward-predictors td:nth-child(n+4){text-align:left}</style>'
        '<div class="backward-predictors">' + _table(predictors) + '</div>' +
        _details("Selected penalties and predictor counts",
                 _table(selection.drop(columns=["training_blocks", "final_blocks"]))) +
        _details("Dropped blocks in order", _table(removed), True) +
        _details("All joint tests at each train and development step", _table(trace)) +
        _details("All backward Coxnet validation candidates", _table(candidates)) +
        _details("Backward Coxnet development refit failures", _table(tables["refit_failures"])))
