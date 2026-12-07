"""Notebook 02 views of saved Cox Wald tests and matched importance rankings."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, log_ndtr, logsumexp
from scipy.stats import chi2

from ..pooled.display import ARM, LABEL, esc, plot_image, table
from ..runtime import ROOT, sha256
from .importance import contrast_label


def saved_wald_tables(window):
    """Read the Wald artifacts from the saved Cox fits for this tuning window."""
    from ..pooled.training import checked_receipt, directory_for, planned_tasks

    results = {}
    for task in planned_tasks():
        _, day, specification, family, arm = task
        if family != "cox" or specification != "full":
            continue
        directory = directory_for(task + (window,))
        receipt = checked_receipt(directory)
        files = ["full_features.csv", "full_coefficients.csv"]
        if receipt is None or not set(files) <= receipt["artifacts"].keys():
            raise ValueError(f"A verified saved Cox Wald table is required: {directory}")
        features, coefficients = (pd.read_csv(directory / name) for name in files)
        results[day, arm] = dict(features=features, coefficients=coefficients,
            l1_ratio=receipt.get("selected_hyperparameters", {}).get("l1_ratio"),
            receipt_path=str(directory.relative_to(ROOT)), receipt_sha256=sha256(directory / "receipt.json"))
    return results


def notebook_cox_source_wald(results, *, window):
    from IPython.display import HTML
    from .analysis import STYLE

    blocks = []
    columns = [("feature", "Source variable", "text"), ("df", "Retained terms / df", "int"),
               ("wald_chi2", "Wald χ²", "number"), ("nominal_p", "Joint nominal p", "p"),
               ("bh_adjusted_nominal_p", "BH adjusted nominal p", "p")]
    for (day, arm), record in results.items():
        features = record["features"].copy()
        features["feature"] = features.source_feature.map(lambda name: LABEL.get(name, name))
        features = features.reindex(columns=[name for name, _, _ in columns])
        features["wald_evidence"] = _source_evidence(features)
        features = features.sort_values("wald_evidence", ascending=False, kind="stable")
        status = ""
        if features.nominal_p.isna().all():
            ratio = record["l1_ratio"]
            selected = f" (selected L1 ratio {ratio:g})" if ratio is not None else ""
            status = f"<p>Joint Wald uncertainty is unavailable for this fit{selected}.</p>"
        blocks.append(f'<details open><summary>Day {day} · {ARM[arm]}</summary>{status}{table(features, columns)}</details>')
    note = (f'<p>Full Coxnet PH models selected for {window}-day IBS. Each row tests whether all retained '
            'coefficients for a source variable are jointly zero. Degrees of freedom count retained terms. '
            'BH adjustment is across estimable source tests within each fit. Blank entries indicate '
            'unavailable Wald uncertainty, including for fits with substantial L1 penalties.</p>')
    return HTML(STYLE + '<div class="pooled-notebook">' + note + ''.join(blocks) + '</div>')


def _source_evidence(features):
    """−log(p), including finite chi-square tails smaller than floating-point p."""
    def evidence(stat, df):
        if not np.isfinite(stat) or not np.isfinite(df):
            return np.nan
        log_p = chi2.logsf(stat, df)
        if np.isfinite(log_p):
            return -log_p
        # Q(a+1,x) = Q(a,x) + exp(-x) x**a / Gamma(a+1).
        # Integer df gives a starting shape of 1 or 1/2.
        x = stat / 2
        start = .5 if df % 2 else 1.
        base = np.log(2.) + log_ndtr(-np.sqrt(stat)) if start == .5 else -x
        a = np.arange(start, df / 2)
        return -logsumexp(np.r_[base, -x + a * np.log(x) - gammaln(a + 1)])

    return [evidence(stat, df) for stat, df in zip(features.wald_chi2, features.df)]


VIEWS = {
    "source_predictive": "Whole source · Cox permutation",
    "individual_predictive": "Individual term · Cox permutation",
    "source_wald": "Whole source · Cox Wald",
    "individual_wald": "Individual term · Cox Wald",
}


def _compare(left, right, keys, *, predictive, top_k):
    paired = left.merge(right, on=keys, validate="one_to_one", suffixes=("_forest", "_cox"))
    paired = paired.dropna(subset=["score_forest", "score_cox"]).copy()
    for model in ("forest", "cox"):
        paired[f"rank_{model}"] = paired[f"score_{model}"].rank(ascending=False)

    def leaders(model, positive_only):
        scores = paired[f"score_{model}"]
        if positive_only:
            scores = scores[scores > 0]
        return set(scores.index[scores.rank(method="min", ascending=False) <= top_k])

    top_forest, top_cox = leaders("forest", True), leaders("cox", predictive)
    paired["shared_leader"] = paired.index.isin(top_forest & top_cox)
    paired["rank_gap"] = paired.rank_cox - paired.rank_forest
    rho = (paired.rank_forest.corr(paired.rank_cox) if len(paired) >= 3
           and paired.rank_forest.nunique() > 1 and paired.rank_cox.nunique() > 1 else np.nan)
    return paired, dict(n_matched=len(paired), n_forest=len(left), n_cox=len(right), rho=rho,
                        overlap=len(top_forest & top_cox), top_forest=len(top_forest), top_cox=len(top_cox))


def compare_rankings(importance, wald, *, top_k=5):
    """Compare common estimable terms within each checkpoint and information arm."""
    comparisons = {}
    for (day, arm), evidence in wald.items():
        prefix = f"day{day}/{arm}/full"
        forest, cox = (importance["results"][f"{prefix}/{family}"] for family in ("rsf", "cox"))
        if (forest["case_ids_sha256"] != cox["case_ids_sha256"] or
                importance["model_receipt_sha256"][evidence["receipt_path"]] != evidence["receipt_sha256"]):
            raise ValueError(f"Importance and Wald models or cases differ for {prefix}")
        by_view = {}
        for level, field in (("source", "features"), ("individual", "individual")):
            if level == "source":
                keys = ["source_feature"]
                terms = keys
                leaders = min(top_k, 3)
            else:
                keys = ["encoded_feature", "source_feature", "reference"]
                terms = keys + ["kind", "target"]
                leaders = top_k
            left, right = (pd.DataFrame(record[field]).reindex(columns=terms + ["importances_mean"])
                           for record in (forest, cox))
            if level == "source":
                left["label"] = left.source_feature.map(lambda name: LABEL.get(name, name))
                wald_frame = evidence["features"].copy()
                wald_frame["score"] = _source_evidence(wald_frame)
            else:
                left["label"] = left.apply(contrast_label, axis=1) if len(left) else pd.Series(dtype=object)
                wald_frame = evidence["coefficients"].merge(right[keys], on=keys[:2], validate="one_to_one")
                z = (wald_frame.coefficient / wald_frame.standard_error).abs()
                wald_frame["score"] = -(np.log(2.) + log_ndtr(-z.where(np.isfinite(z))))
            left = left[keys + ["label", "importances_mean"]].rename(columns={"importances_mean": "score"})
            right = right[keys + ["importances_mean"]].rename(columns={"importances_mean": "score"})
            by_view[f"{level}_predictive"] = _compare(left, right, keys, predictive=True, top_k=leaders)
            by_view[f"{level}_wald"] = _compare(left, wald_frame[keys + ["score"]], keys,
                                               predictive=False, top_k=leaders)
        comparisons[day, arm] = by_view
    return comparisons


def notebook_importance_agreement(importance, wald, *, top_k=5):
    from IPython.display import HTML
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from .analysis import STYLE

    comparisons = compare_rankings(importance, wald, top_k=top_k)
    matrix = np.array([[comparison[view][1]["rho"] for comparison in comparisons.values()] for view in VIEWS])
    fig, ax = plt.subplots(figsize=(11, 3.4))
    colors = plt.get_cmap("RdBu").copy()
    colors.set_bad("#e2e8f0")
    heatmap = ax.imshow(matrix, vmin=-1, vmax=1, cmap=colors, aspect="auto")
    ax.set_xticks(range(len(comparisons)), [f"Day {day}\n{ARM[arm]}" for day, arm in comparisons], fontsize=8)
    ax.set_yticks(range(len(VIEWS)), VIEWS.values())
    for (i, j), rho in np.ndenumerate(matrix):
        ax.text(j, i, f"{rho:.2f}" if np.isfinite(rho) else "—", ha="center", va="center",
                color="white" if abs(rho) > .65 else "#172033")
    fig.colorbar(heatmap, ax=ax, label="Spearman ρ", shrink=.8)
    fig.tight_layout()
    summary_rows = []
    for view, correlations in zip(VIEWS, matrix):
        finite = correlations[np.isfinite(correlations)]
        overlaps = [comparison[view][1]["overlap"] for comparison in comparisons.values()
                    if comparison[view][1]["n_matched"]]
        summary_rows.append(dict(view=VIEWS[view], models=len(finite),
            median=float(np.median(finite)) if len(finite) else np.nan,
            span=f"{finite.min():.2f} to {finite.max():.2f}" if len(finite) else "—",
            overlap=f"{min(overlaps)}–{max(overlaps)}" if overlaps else "—"))
    overview_columns = [("view", "Compared with forest permutation", "text"), ("models", "Model pairs with ρ", "int"),
        ("median", "Median ρ", "number"), ("span", "Range of ρ", "text"), ("overlap", "Range of shared leaders", "text")]
    blocks = [table(pd.DataFrame(summary_rows), overview_columns),
              plot_image(fig, "Rank agreement by checkpoint and information arm", "importance-agreement")]
    plt.close(fig)
    for (day, arm), views in comparisons.items():
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), squeeze=False)
        summary, details = [], []
        for ax, (view, title) in zip(axes.flat, VIEWS.items()):
            pairs, counts = views[view]
            summary.append(dict(view=title, **counts))
            n = len(pairs)
            ax.set_title(title, fontsize=10)
            if n:
                ax.plot([1, n], [1, n], '--', color="#94a3b8", linewidth=1)
                ax.scatter(pairs.rank_forest, pairs.rank_cox, s=17 if n < 20 else 9,
                           c=np.where(pairs.shared_leader, "#ea580c", "#2563eb"), alpha=.65, linewidths=0)
            else:
                ax.text(.5, .5, "No matched estimable terms", ha="center", transform=ax.transAxes)
            ax.set_xlabel("Forest permutation rank")
            ax.set_ylabel("Cox rank")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.12)
            pairs = pairs.assign(abs_gap=pairs.rank_gap.abs()).sort_values("abs_gap", ascending=False, kind="stable")
            columns = [("label", "Matched term", "text"), ("rank_forest", "Forest rank", "number"),
                       ("rank_cox", "Cox rank", "number"), ("rank_gap", "Cox rank minus forest rank", "number")]
            leaders = pairs.loc[pairs.shared_leader].sort_values("rank_forest")
            details.append(f'<details><summary>{esc(title)} · shared leaders and largest rank gaps</summary>'
                           + '<p>Shared leaders</p>' + (table(leaders, columns) if len(leaders) else '<p>None</p>')
                           + '<p>Largest rank gaps</p>' + table(pairs.head(10), columns) + '</details>')
        fig.tight_layout()
        summary_columns = [("view", "Comparison", "text"), ("n_matched", "Matched", "int"),
            ("n_forest", "Forest terms", "int"), ("n_cox", "Cox terms", "int"), ("rho", "Spearman ρ", "number"),
            ("overlap", "Shared leaders", "int"), ("top_forest", "Forest leaders", "int"), ("top_cox", "Cox leaders", "int")]
        blocks.append(f'<details><summary>Day {day} · {ARM[arm]}</summary>'
                      + table(pd.DataFrame(summary), summary_columns)
                      + plot_image(fig, f"Forest and Cox ranks, day {day}, {ARM[arm]}", f"ranks-{day}-{arm}")
                      + ''.join(details) + '</details>')
        plt.close(fig)
    note = ('<p>Rank 1 is highest. Points on the diagonal have the same rank. Orange marks shared leaders. '
            f'Leader sets use the top {min(top_k, 3)} sources or {top_k} individual terms, include cutoff ties and require positive drops '
            'on permutation axes. Spearman ρ uses all matched finite scores, with average ranks for ties. '
            'It is descriptive across terms. The individual view can be dominated by sources with many levels.</p>')
    return HTML(STYLE + '<div class="pooled-notebook">' + note + ''.join(blocks) + '</div>')
