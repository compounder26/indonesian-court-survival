"""Exploratory held-out permutation importance of the saved survival models.

Kept outside the fitting producer: this analysis never fits, selects, or alters
the retained estimators. Raw source fields are shuffled before frozen encoding.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import io
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sksurv.metrics import concordance_index_censored

from ..runtime import ROOT, sha256, write_json
from ..pooled.metrics import survival_target
from ..pooled.diagnostics import encoded_source
from ..pooled.encoding import labels


def _risk(model, x):
    fit = model["fit"]
    estimator = fit["estimator"]
    blocks = (x[i:i+1024] for i in range(0, x.shape[0], 1024))
    if model.get("family") == "cox":
        return np.concatenate([estimator.predict(block.toarray(), alpha=fit["alpha"]) for block in blocks])
    return np.concatenate([estimator.predict(block) for block in blocks])


def _forest_risk(estimator):
    """Cache each leaf's native risk instead of rebuilding its curve per case."""
    leaf_risk = [tree.tree_.value[:, tree.is_event_time_, 0].sum(axis=1)
                 if not tree.low_memory else tree.tree_.value[:, 0, 0]
                 for tree in estimator.estimators_]

    def predict(x):
        risks = []
        for i in range(0, x.shape[0], 1024):
            leaves = estimator.apply(x[i:i+1024])
            risks.append(sum(values[leaves[:, j]] for j, values in enumerate(leaf_risk)) / len(leaf_risk))
        return np.concatenate(risks)

    return predict


class _SavedModel(BaseEstimator):
    def __init__(self, model, predict=None):
        self.model = model
        self.predict = predict

    def fit(self, X, y):
        raise RuntimeError("Permutation analysis uses saved fits only")

    def score(self, X, y):
        encoder = self.model["encoder"]
        # Dropped source fields have no retained encoded columns. Supplying
        # missing placeholders lets the frozen encoder construct its raw design.
        x = encoder.transform(X.reindex(columns=encoder.fields_))
        risk = _risk(self.model, x) if self.predict is None else self.predict(x)
        return float(concordance_index_censored(y["event"], y["time"], risk)[0])


def forest_importance(model, evaluation, *, n_repeats=15, random_state=20):
    """Mean/SD drop in native-risk Harrell C for each effective source field.

    Shuffling a raw field jointly changes all its retained contrasts and missing
    indicators, rather than generating inconsistent one-hot combinations.
    """
    return _source_importance(model, evaluation, n_repeats=n_repeats, random_state=random_state)


def _source_importance(model, evaluation, *, n_repeats, random_state, predict=None):
    y = survival_target(evaluation)
    columns = ["source_feature", "importances_mean", "importances_std"]
    if not model["names"]:
        baseline = float(concordance_index_censored(y["event"], y["time"], np.zeros(len(y)))[0])
        return pd.DataFrame(columns=columns), baseline
    if list(model["encoder"].names_) != list(model["names"]):
        raise ValueError("Stored encoder columns differ from the fitted model")
    fields = list(dict.fromkeys(encoded_source(name) for name in model["names"]))
    X = evaluation[fields].copy()
    saved = _SavedModel(model, predict)
    baseline = saved.score(X, y)
    if not np.isfinite(baseline):
        raise ValueError("Permutation importance requires estimable held-out concordance")
    result = permutation_importance(saved, X, y, n_repeats=n_repeats,
                                    random_state=random_state, n_jobs=1)
    table = pd.DataFrame(dict(source_feature=fields, importances_mean=result.importances_mean,
                              importances_std=result.importances_std))
    if not np.isfinite(table[["importances_mean", "importances_std"]].to_numpy()).all():
        raise ValueError("Non-finite permutation importance")
    return table.sort_values("importances_mean", ascending=False).reset_index(drop=True), baseline


def _drop_in_concordance(y, risk, baseline, changed, new_risk):
    """Score only affected comparable pairs for sparse changes, with native tie rules."""
    if not len(changed):
        return 0.
    modified = risk.copy()
    modified[changed] = new_risk
    if len(changed) >= 64:
        return float(baseline[0] - concordance_index_censored(y["event"], y["time"], modified)[0])
    time, event = y["time"], y["event"]
    same_time = time[changed, None] == time
    forward = event[changed, None] & ((time[changed, None] < time) | (same_time & ~event))
    unchanged = np.ones(len(risk), dtype=bool)
    unchanged[changed] = False
    backward = unchanged & event & ((time[changed, None] > time) | (same_time & ~event[changed, None]))
    row, col = np.nonzero(forward | backward)
    sign = np.where(forward[row, col], 1., -1.)

    def credit(scores):
        difference = sign * (scores[changed[row]] - scores[col])
        return np.count_nonzero(difference > 1e-8) + .5 * np.count_nonzero(np.abs(difference) <= 1e-8)

    return (credit(risk) - credit(modified)) / sum(baseline[1:4])


def individual_importance(model, evaluation, predict, *, n_repeats, random_state):
    """Shuffle each retained contrast and score every case on the held-out sample."""
    from scipy.sparse import csr_matrix

    records = []
    if not model["names"]:
        return pd.DataFrame()
    encoder = model["encoder"]
    if list(encoder.names_) != list(model["names"]):
        raise ValueError("Stored encoder columns differ from the fitted model")
    x = encoder.transform(evaluation)
    y = survival_target(evaluation)
    risk = predict(x)
    baseline = concordance_index_censored(y["event"], y["time"], risk)
    category_values = {field: labels(evaluation[field]).to_numpy() for field in encoder.category_rules_}
    for j, name in enumerate(model["names"]):
        field = encoded_source(name)
        original = x[:, j].toarray().ravel()
        kind = name.split("__", 1)[0]
        target, reference = None, None
        n_target, n_reference = None, None
        if kind == "category":
            target = name.split("=", 1)[1]
            reference = encoder.category_rules_[field]["reference"]
            values = category_values[field]
            n_target, n_reference = int((values == target).sum()), int((values == reference).sum())
            eligible = np.flatnonzero((values == target) | (values == reference))
        elif kind == "missing":
            target, reference = "Missing", "Observed"
            n_target, n_reference = int(np.count_nonzero(original)), int(np.count_nonzero(original == 0))
            eligible = np.arange(len(evaluation))
        else:
            eligible = np.flatnonzero(evaluation[field].notna().to_numpy())

        mean, sd = None, None
        values = original[eligible]
        if len(values) >= 2 and np.any(values != values[0]):
            rng = np.random.default_rng(random_state)
            permutations = []
            for _ in range(n_repeats):
                shuffled = rng.permutation(values)
                change = shuffled != values
                permutations.append((eligible[change], shuffled[change] - values[change]))

            def changed_prediction(rows, delta):
                if not len(rows):
                    return np.empty(0)
                updates = csr_matrix((delta, (np.arange(len(rows)), np.full(len(rows), j))),
                                     shape=(len(rows), x.shape[1]))
                return predict(x[rows] + updates)

            if kind in ("category", "missing"):
                # Each binary row has only one alternative risk across all shuffles.
                rows = np.unique(np.concatenate([rows for rows, _ in permutations]))
                alternative = risk.copy()
                alternative[rows] = changed_prediction(rows, values.max() - 2 * original[rows])
                drops = [_drop_in_concordance(y, risk, baseline, rows, alternative[rows])
                         for rows, _ in permutations]
            else:
                drops = [_drop_in_concordance(y, risk, baseline, rows, changed_prediction(rows, delta))
                         for rows, delta in permutations]
            mean, sd = float(np.mean(drops)), float(np.std(drops))
        records.append(dict(source_feature=field, encoded_feature=name, kind=kind, target=target,
                            reference=reference, n_eligible=len(eligible), n_target=n_target,
                            n_reference=n_reference, importances_mean=mean, importances_std=sd))
    return pd.DataFrame.from_records(records).sort_values("importances_mean", ascending=False, kind="stable")


def saved_importances(*, n_repeats=15, random_state=20, max_cases=2000, window=None):
    from joblib import load
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from ..pooled.training import OUT, ORIGINS, fitted_config, select_cohort, planned_tasks, directory_for, checked_receipt
    from ..pooled.utils import signature
    if n_repeats < 1 or (max_cases is not None and max_cases < 2):
        raise ValueError("Use positive n_repeats and max_cases >= 2 (or None)")
    cfg = fitted_config()
    if window is None:
        window = cfg["analysis_settings"]["target"]["diagnostic_window"]
    rows, _ = load_checkpoint_rows(cfg)
    tasks = [t + (window,) for t in planned_tasks() if t[3] in ("rsf", "cox")]
    bindings = {}
    for task in tasks:
        directory = directory_for(task)
        if checked_receipt(directory) is None:
            raise ValueError(f"A complete saved model is required: {directory}")
        bindings[str(directory.relative_to(ROOT))] = sha256(directory/"receipt.json")
    producers = {name: sha256(ROOT/"code/court_survival"/name) for name in
                  ("presentation/importance.py", "pooled/encoding.py", "pooled/diagnostics.py",
                   "pooled/metrics.py", "pooled/dataset.py", "pooled/cohort.py", "pooled/training.py")}
    row_digest = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    settings = dict(n_repeats=n_repeats, random_state=random_state, max_cases=max_cases, window=window)
    current = signature(dict(models=bindings, producers=producers, cfg=cfg, rows=row_digest, settings=settings))
    path = OUT/"permutation_importance.json"
    receipt = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if receipt.get("signature") != current:
        receipt = dict(status="running", signature=current, models_fitted=False,
                       producer_sha256=producers, model_receipt_sha256=bindings,
                       checkpoint_rows_sha256=row_digest, settings=settings,
                       metric="drop in native-risk Harrell concordance across observed follow-up",
                       permutation_units={"source": "raw source before frozen encoding",
                           "individual": "encoded contrast; categories swap only with their fitted reference; "
                           "numeric values shuffle among observed cases; missing indicators shuffle independently"},
                       sampling="same seeded sample of matched test_evaluation per checkpoint for both families and arms",
                       exploratory_after_previous_results=True, results={})

    def save():
        pending = path.with_suffix(".tmp")
        write_json(pending, receipt)
        pending.replace(path)

    if receipt.get("status") == "complete":
        return receipt
    for day in ORIGINS:
        selected = select_cohort(rows, "complete_case", day, cfg)
        evaluation = pooled_frames(selected, day, cfg)["test_evaluation"]
        available = len(evaluation)
        if max_cases is not None and available > max_cases:
            evaluation = evaluation.sample(n=max_cases, random_state=random_state).sort_values("case_id")
        ids = hashlib.sha256(pd.util.hash_pandas_object(evaluation.case_id, index=False).to_numpy().tobytes()).hexdigest()
        for task in [t for t in tasks if t[1] == day]:
            family = task[3]
            key = f"day{day}/{task[4]}/{task[2]}/{family}"
            if key in receipt["results"]:
                continue
            print(f"Permutation importance {key}: {len(evaluation):,}/{available:,} test cases", flush=True)
            model = load(directory_for(task)/"model.joblib")
            model["family"] = family
            predict = None
            if family == "rsf" and model["names"]:
                estimator = model["fit"]["estimator"].set_params(n_jobs=4)
                predict = _forest_risk(estimator)
                # Guard the accelerated scoring against a changed tree layout or risk definition.
                probe = model["encoder"].transform(evaluation.iloc[:128])
                np.testing.assert_allclose(predict(probe), _risk(model, probe), rtol=1e-13, atol=1e-10)
            table, baseline = _source_importance(model, evaluation, n_repeats=n_repeats,
                                                random_state=random_state, predict=predict)
            individual = individual_importance(model, evaluation, predict or (lambda x: _risk(model, x)),
                                               n_repeats=n_repeats, random_state=random_state)
            individual = individual.astype(object).where(pd.notna(individual), None)
            receipt["results"][key] = dict(origin_days=day, arm=task[4], specification=task[2], family=family,
                n_evaluated=len(evaluation), n_available=available, case_ids_sha256=ids,
                baseline_concordance=baseline, features=table.to_dict("records"),
                individual=individual.to_dict("records"))
            save()
            del model
            if predict is not None:
                del estimator, predict
            gc.collect()
    receipt.update(status="complete", completed_utc=pd.Timestamp.now(tz="UTC").isoformat())
    save()
    return receipt


def notebook_permutation_importance(receipt=None, *, n_repeats=15, random_state=20, max_cases=2000):
    """Display source and individual permutation results for the full forests."""
    import matplotlib.pyplot as plt
    from IPython.display import HTML
    from .analysis import STYLE
    from ..pooled.display import ARM, LABEL, esc, table as html_table
    if receipt is None:
        receipt = saved_importances(n_repeats=n_repeats, random_state=random_state, max_cases=max_cases)
    records = [r for r in receipt["results"].values() if r["specification"] == "full" and r["family"] == "rsf"]
    sections = []
    for day in sorted({r["origin_days"] for r in records}):
        models = [r for r in records if r["origin_days"] == day]
        arms = list(dict.fromkeys(r["arm"] for r in models))
        fig, axes = plt.subplots(len(arms), 2, figsize=(15, 5*len(arms)), squeeze=False)
        for column in axes.T:
            for ax in column[1:]:
                ax.sharex(column[0])
        details = []
        for i, arm in enumerate(arms):
            record = next(r for r in models if r["arm"] == arm)
            frame = pd.DataFrame(record["features"])
            ax = axes[i, 0]
            if frame.empty:
                ax.text(.5, .5, "No retained encoded predictors", ha="center", transform=ax.transAxes)
                body = "<p>No retained encoded predictors; no importance values estimated.</p>"
            else:
                frame["feature"] = frame.source_feature.map(LABEL)
                ordered = frame.sort_values("importances_mean")
                ax.barh(ordered.feature, ordered.importances_mean, xerr=ordered.importances_std,
                        color="#2563eb", capsize=3)
                body = html_table(frame, [("feature", "Predictor", "text"),
                    ("importances_mean", "Mean C-index drop", "number"),
                    ("importances_std", "Shuffle SD", "number")])
            title = f'{ARM[arm]} · baseline C={record["baseline_concordance"]:.4f}'
            ax.set_title(f"{title}\nWhole source variables")
            individual = pd.DataFrame(record["individual"])
            contrast_ax = axes[i, 1]
            contrast_ax.set_title(f"{ARM[arm]} · top 12 individual terms")
            if not individual.empty:
                individual["term"] = individual.apply(contrast_label, axis=1)
                top = individual.dropna(subset=["importances_mean"]).head(12).iloc[::-1]
                contrast_ax.barh(top.term.map(lambda v: v if len(v) <= 50 else v[:47] + "…"),
                                  top.importances_mean, xerr=top.importances_std.astype(float), color="#0f766e", capsize=3)
                contrast_columns = [("term", "Individual term", "text"), ("reference", "Reference", "text"),
                    ("n_eligible", "Eligible cases", "int"), ("n_target", "Target cases", "int"),
                    ("n_reference", "Reference cases", "int"), ("importances_mean", "Mean C-index drop", "number"),
                    ("importances_std", "Shuffle SD", "number")]
                for field, part in individual.groupby("source_feature", sort=False):
                    body += f'<details><summary>{esc(LABEL.get(field, field))} · {len(part)} individual terms</summary>'
                    body += html_table(part, contrast_columns) + '</details>'
            for panel in (ax, contrast_ax):
                panel.axvline(0, color="#64748b", linewidth=.8)
                panel.set_xlabel("Decrease in held-out Harrell C (mean ± shuffle SD)")
                panel.grid(axis="x", alpha=.15)
            details.append(f'<details><summary>{title} · all rows</summary>{body}</details>')
        fig.suptitle(f"Day {day} · survival forest permutation importance", fontsize=15)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=125, bbox_inches="tight")
        plt.close(fig)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        sections.append(f'<h3>Day {day} · {models[0]["n_evaluated"]:,} of {models[0]["n_available"]:,} matched test cases</h3>'
                        f'<img style="max-width:100%" alt="Day {day} forest permutation importance" '
                        f'src="data:image/png;base64,{encoded}">'+"".join(details))
    settings = receipt["settings"]
    note = (f'<p>Models tuned for {settings["window"]}-day IBS. {settings["n_repeats"]} shuffles per predictor; '
            f'seed {settings["random_state"]}. '
            'Larger positive values mean more loss of discrimination after shuffling. '
            'Negative values are retained. Error bars are shuffle SD, not confidence intervals. '
            'Correlated predictors can share importance; shuffling court attributes can create implausible combinations. '
            'These are exploratory model-specific associations, not causal effects or feature-selection rules.</p>')
    return HTML(STYLE+'<div class="pooled-notebook">'+note+"".join(sections)+'</div>')


def contrast_label(row):
    from ..pooled.display import LABEL
    source = LABEL.get(row["source_feature"], row["source_feature"])
    if row["kind"] == "numeric":
        return source
    return f'{source} · {row["target"]}'
