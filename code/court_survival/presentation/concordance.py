"""Notebook concordance panels from retained fits and their scoring cohorts."""
import numpy as np
import pandas as pd
from joblib import load
from sksurv.nonparametric import CensoringDistributionEstimator

from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.dataset import pooled_frames
from ..pooled.display import ARM, FAMILY, plot_image
from ..pooled.followup import _predict_saved, followup_window
from ..pooled.metrics import metric_support, survival_target
from ..pooled.training import ORIGINS, directory_for, select_cohort
from ..pooled.windows import MODEL_KEYS, load_curves


def _risk_boundary(ordered, risk, *, upper):
    """Find the boundary of ties using the same subtraction as scikit-survival."""
    lo = np.zeros(len(risk), dtype=int)
    hi = np.full(len(risk), len(ordered), dtype=int)
    while (active := lo < hi).any():
        mid = (lo[active] + hi[active]) // 2
        difference = ordered[mid] - risk[active]
        right = difference <= 1e-8 if upper else difference < -1e-8
        lo[active] = np.where(right, mid + 1, lo[active])
        hi[active] = np.where(right, hi[active], mid)
    return lo


def _concordance(y, risk, cutoff, *, uno_supported, uno_cutoff=None):
    """Count comparable pairs by event day, sharing counts across estimators."""
    if risk.shape != (len(y),) or not np.isfinite(risk).all():
        raise ValueError("One finite risk per evaluation case is required")
    event, time = y["event"], y["time"]
    earlier = event if cutoff is None else event & (time < cutoff)
    credit = np.zeros(len(y))
    pairs = np.zeros(len(y))
    for day in np.unique(time[earlier]):
        anchors = earlier & (time == day)
        # Later observations and same-time censorings are comparable.
        comparators = np.sort(risk[(time > day) | ((time == day) & ~event)])
        lower = _risk_boundary(comparators, risk[anchors], upper=False)
        upper = _risk_boundary(comparators, risk[anchors], upper=True)
        credit[anchors] = (lower + upper) / 2
        pairs[anchors] = len(comparators)
    harrell = credit.sum() / pairs.sum() if pairs.any() else np.nan
    uno = np.nan
    if uno_supported:
        tau = cutoff if uno_cutoff is None else uno_cutoff
        weighted = earlier & (time < tau)
        try:
            weights = CensoringDistributionEstimator().fit(y).predict_ipcw(y[weighted]) ** 2
            denominator = np.dot(weights, pairs[weighted])
            if denominator > 0:
                uno = np.dot(weights, credit[weighted]) / denominator
        except ValueError:
            pass
    return harrell, uno


def concordance_html(score, cfg):
    """Compare both C-indices for every checkpoint, tuning window and horizon."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    target = cfg["analysis_settings"]["target"]
    horizons = [day for day in target["report_horizons"] if day <= max(target["windows"])]
    rows, _ = load_checkpoint_rows(cfg)
    families = ("cox", "rsf")
    selected = score.loc[score.evaluation_group.eq("ALL") & score.family.isin(families)]
    colors = {"context": "#2166ac", "process": "#b35806"}
    offsets = {"context": -.12, "process": .12}
    handles = [Line2D([], [], color=color, marker="o", ls="none", label=ARM[arm])
               for arm, color in colors.items()]
    sections = [
        '<section id="discrimination-concordance"><h3>Concordance of checkpoint predictions</h3>'
        '<p>Choose a checkpoint and tuning window. Each residual-day panel ranks cases by their '
        'predicted judgment probability at that day and counts pairs whose earlier judgment was '
        'before that day. The observed-follow-up panel ranks cases by native model risk. Its '
        'Harrell C uses all observed follow-up and its Uno C stops at the supported cutoff shown. '
        'Missing points indicate an unavailable score or model.</p>'
    ]
    for day in ORIGINS:
        checkpoint = selected.loc[selected.origin_days.eq(day)]
        frames = pooled_frames(select_cohort(rows, "complete_case", day, cfg), day, cfg)
        test = frames["test"].sort_values("case_id")
        evaluation = frames["test_evaluation"].sort_values("case_id")
        y = survival_target(evaluation)
        supported = metric_support(y, y, horizons, cfg).supported.to_numpy()
        times, _ = followup_window(evaluation, evaluation, cfg,
                                   model_end=frames["development"].residual_days.max())
        uno_end = int(times[-1]) if len(times) else None
        followup_title = (f"Observed follow-up\nUno cutoff: day {uno_end}" if uno_end is not None
                          else "Observed follow-up\nUno unavailable")
        checkpoint_open = " open" if day == target["calibration_checkpoint"] else ""
        sections.append(f"<details{checkpoint_open}><summary>Checkpoint day {day}</summary>")
        for window in target["windows"]:
            fitted = checkpoint.loc[checkpoint.tuning_window_days.eq(window)]
            values = {}
            for row in fitted.itertuples():
                task = tuple(getattr(row, key) for key in MODEL_KEYS)
                # This validates the fit artifacts and matches the saved scoring cases.
                probabilities = load_curves(task, test, evaluation, horizons)
                model = load(directory_for(task) / "model.joblib")
                survival30, native = _predict_saved(model, evaluation, np.array([30.]))
                if 30 in horizons:
                    np.testing.assert_allclose(survival30[:, 0], probabilities[:, horizons.index(30)],
                                               rtol=1e-8, atol=1e-10)
                del model
                for index, horizon in enumerate(horizons):
                    fixed = fitted.loc[fitted.family.eq(row.family) & fitted.arm.eq(row.arm)
                                       & fitted.evaluation_window_days.eq(horizon)]
                    values[row.family, row.arm, horizon] = (
                        tuple(fixed[["harrell_c", "uno_c"]].iloc[0]) if len(fixed)
                        else _concordance(y, 1 - probabilities[:, index], horizon,
                                          uno_supported=supported[index]))
                values[row.family, row.arm, None] = _concordance(
                    y, native, None, uno_supported=len(times) >= 2, uno_cutoff=uno_end)

            columns = [*horizons, None]
            fig, axes = plt.subplots(len(families), len(columns), figsize=(3 * len(columns), 5.5),
                                     sharey=True, squeeze=False, layout="constrained")
            for family, row_axes in zip(families, axes):
                for horizon, ax in zip(columns, row_axes):
                    ax.axhline(.5, color="#64748b", ls=":", lw=1)
                    for arm, color in colors.items():
                        result = values.get((family, arm, horizon))
                        if result is not None:
                            ax.plot(np.arange(2) + offsets[arm], result, "o", color=color)
                    horizon_label = followup_title if horizon is None else f"Residual day {horizon}"
                    ax.set(title=f"{FAMILY[family]} · {horizon_label}", xlim=(-.45, 1.45), ylim=(0, 1),
                           xticks=[0, 1], xticklabels=["Harrell C", "Uno IPCW C"])
                    ax.grid(axis="y", alpha=.15)
            fig.supylabel("Concordance index")
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
            title = f"Concordance at checkpoint day {day} · tuned on IBS 1–{window}"
            fig.suptitle(title)
            window_open = " open" if window == target["diagnostic_window"] else ""
            sections.append(f"<details{window_open}><summary>Tuned on IBS 1–{window}</summary>"
                            + plot_image(fig, title, f"concordance-day{day}-window{window}") + "</details>")
        sections.append("</details>")
    return "".join(sections) + "</section>"
