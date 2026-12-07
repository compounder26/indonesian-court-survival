"""Train-only backward source selection, IBS tuning and development refinement."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from ..parametric.evaluation import score_matrix
from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.comparisons import paired_curve_bootstrap
from ..pooled.dataset import pooled_frames
from ..pooled.diagnostics import encoded_source
from ..pooled.encoding import ExpandedEncoder
from ..pooled.training import (
    arms, choose_development_fit, fit_matrix, predict_matrix, select_cohort,
)
from ..pooled.utils import signature
from ..runtime import sha256
from .reduced_cox import (
    DAYS, DEFAULT_ALPHAS, L1_RATIO, OUT as REDUCED_OUT, SCOPE,
    _atomic_json, _run_context, _tune, _verified,
)

OUT = REDUCED_OUT / "backward"
FAMILY = "cox_backward"
SELECTION_ALPHA = 1e-5
THRESHOLD = .05
METRICS = ("scores", "daily", "calibration", "contrasts", "bands")
TABLES = ("selection", "trace", "candidates", "refit_failures", *METRICS)


def joint_tests(fit, names):
    """Joint nominal Wald tests in the current fitting split's priority rank basis."""
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault(encoded_source(name), []).append(index)
    rows = []
    for field, indices in groups.items():
        beta = fit["coefficients"][indices]
        covariance = fit["covariance"][np.ix_(indices, indices)]
        statistic = float(beta @ cho_solve(cho_factor(covariance), beta))
        df = len(indices)
        rows.append(dict(source_feature=field, df=df, wald_chi2=statistic,
                         nominal_p=float(chi2.sf(statistic, df))))
    return rows


def backward_eliminate(x, names, fields, fit):
    """Drop one whole source at a time and retest at the fixed penalty."""
    sources = tuple(map(encoded_source, names))
    active = tuple(field for field in fields if field in sources)
    trace = [dict(step=0, source_feature=field, df=0, nominal_p=np.nan, removed=True,
                  reason="no estimable contrast in the fitting design")
             for field in fields if field not in sources]
    for step in range(1, len(active)+2):
        columns = [index for index, field in enumerate(sources) if field in active]
        selected = tuple(names[index] for index in columns)
        fitted = fit(x[:, columns])
        tests = joint_tests(fitted, selected)
        weakest = max(tests, key=lambda row: (row["nominal_p"], row["source_feature"]), default=None)
        removed = weakest["source_feature"] if weakest and weakest["nominal_p"] >= THRESHOLD else None
        trace.extend(dict(step=step, **row, removed=row["source_feature"] == removed,
                          reason="largest p ≥ 0.05" if row["source_feature"] == removed else "")
                     for row in tests)
        if removed is None:
            return dict(fit=fitted, sources=active, names=selected, columns=columns,
                        final_tests=tests, trace=trace)
        active = tuple(field for field in active if field != removed)
    raise AssertionError("Backward elimination did not terminate")


def _fit_day(day, frames, cfg, binding, benchmark):
    target = binding["target"]
    windows = target["windows"]
    times = np.arange(1, max(windows)+1, dtype=float)
    train, tune, dev, test = (frames[name] for name in
                             ("train", "tune_evaluation", "development", "test_evaluation"))
    tables = {name: [] for name in TABLES}
    models, predictions = {}, {}
    for arm in arms(SCOPE, day):
        meta = dict(day=day, arm=arm, family=FAMILY)
        matched = benchmark["scores"].query("day == @day and arm == @arm")
        if matched.empty or not matched.n.eq(len(test)).all():
            raise ValueError(f"Section 7 comparison cohort differs at day {day}/{arm}")

        training = ExpandedEncoder(arm).fit(train)
        x_train = training.transform(train)
        initial = binding["selection_alpha"]
        print(f"Day {day}/{arm}: training elimination at alpha={initial:g}", flush=True)
        chosen = backward_eliminate(x_train, training.names_, training.fields_,
            lambda x: fit_matrix(x, train, "cox", dict(alpha=initial, l1_ratio=L1_RATIO), 1))
        tables["trace"].extend(dict(**meta, phase="train", alpha=initial, **row)
                               for row in chosen["trace"])
        cols = chosen["columns"]
        desc = f"Day {day}/{arm}, training retained {len(chosen['sources'])} blocks and {len(cols)} terms"
        print(f"{desc}: tuning", flush=True)
        candidates = _tune(x_train[:, cols], training.transform(tune)[:, cols], train, tune,
                           cfg, binding["alphas"], windows, times, desc)
        tables["candidates"].extend(dict(**meta, **candidate) for candidate in candidates)
        del x_train

        development = ExpandedEncoder(arm).fit(dev)
        x_dev, x_test = development.transform(dev), development.transform(test)
        fitted, failed = {}, {}

        def refit(options):
            alpha = options["alpha"]
            if alpha not in fitted:
                fitted[alpha] = backward_eliminate(x_dev, development.names_, chosen["sources"],
                    lambda x: fit_matrix(x, dev, "cox", options, 1))
                tables["trace"].extend(dict(**meta, phase="development", alpha=alpha, **row)
                                       for row in fitted[alpha]["trace"])
            return fitted[alpha]

        models[arm] = development
        for window in windows:
            winner = choose_development_fit(candidates, window, "cox", refit, failed)
            final = winner["fit"]
            alpha = winner["options"]["alpha"]
            tables["refit_failures"].extend(dict(**meta, **row) for row in winner["failures"])
            win = dict(**meta, window=window)
            max_p = max((row["nominal_p"] for row in final["final_tests"]), default=np.nan)
            tables["selection"].append(dict(**win, alpha=alpha,
                validation_ibs=winner["best"][f"ibs_{window}"], validation_rank=winner["validation_rank"],
                alpha_at_grid_edge=alpha in (binding["alphas"][0], binding["alphas"][-1]),
                training_blocks=", ".join(chosen["sources"]), final_blocks=", ".join(final["sources"]),
                training_block_count=len(chosen["sources"]), final_block_count=len(final["sources"]),
                training_terms=len(cols), final_terms=len(final["names"]), max_final_nominal_p=max_p))
            models[(arm, window)] = dict(fit=final["fit"], names=final["names"], sources=final["sources"],
                                         tests=final["final_tests"])
            probability = predict_matrix(final["fit"], "cox", x_test[:, final["columns"]], times)
            if day:
                predictions[(arm, window)] = probability[:, :window].copy()
            score, curve, calibration = score_matrix(
                test, probability, times, cfg, horizons=target["report_horizons"],
                window=window, daily_auc=window == target["diagnostic_window"])
            tables["scores"].append(dict(**win, **score))
            if window == target["diagnostic_window"]:
                tables["daily"].extend(curve.assign(**win).to_dict("records"))
            tables["calibration"].extend(calibration.assign(**win).to_dict("records"))
            print(f"Day {day}/{arm}, IBS 1–{window}: alpha={alpha:g}, "
                  f"{len(final['sources'])} final blocks, max nominal p={max_p:.4g}", flush=True)
    for window in windows:
        if not day:
            break
        result = paired_curve_bootstrap(test, predictions[("context", window)],
            predictions[("process", window)], times[:window], cfg, window=window)
        meta = dict(day=day, window=window, family=FAMILY)
        tables["contrasts"].append(dict(**meta, **result["summary"]))
        if window == target["diagnostic_window"]:
            tables["bands"].extend(result["daily"].assign(**meta).to_dict("records"))
    return dict(tables=tables, models=models)


def _context(alphas, selection_alpha):
    if not np.isfinite(selection_alpha) or selection_alpha <= 0:
        raise ValueError("The training selection penalty must be finite and positive")
    cfg, binding, benchmark = _run_context(alphas)
    binding.update(method="backward joint nominal Wald tests by source",
                   selection_alpha=float(selection_alpha), bootstrap_replicates=200,
                   backward_producer=sha256(__file__))
    cfg = dict(cfg, resources=dict(cfg.get("resources", {}), bootstrap_replicates=200))
    return cfg, binding, benchmark


def run_study(alphas=DEFAULT_ALPHAS, selection_alpha=SELECTION_ALPHA):
    """Fit or resume the backward-elimination arm on the frozen partitions."""
    cfg, binding, benchmark = _context(alphas, selection_alpha)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "receipt.json"
    receipt = json.loads(path.read_text("utf8")) if path.exists() else {}
    current = signature(binding)
    if receipt.get("signature") != current:
        receipt = dict(status="running", signature=current, binding=binding, artifacts={})
    rows = None
    with threadpool_limits(limits=4), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="all coefficients are zero.*", category=UserWarning)
        for day in DAYS:
            artifact = OUT / f"s{day}.joblib"
            if _verified(artifact, receipt["artifacts"].get(artifact.name)):
                continue
            if rows is None:
                rows, _ = load_checkpoint_rows(cfg)
            frames = pooled_frames(select_cohort(rows, SCOPE, day, cfg), day, cfg)
            result = _fit_day(day, frames, cfg, binding, benchmark)
            temporary = artifact.with_suffix(".tmp")
            joblib.dump(result, temporary, compress=3)
            temporary.replace(artifact)
            receipt["artifacts"][artifact.name] = sha256(artifact)
            receipt["status"] = "running"
            _atomic_json(path, receipt)
    receipt["status"] = "complete"
    _atomic_json(path, receipt)
    return receipt


def read_results(alphas=DEFAULT_ALPHAS, selection_alpha=SELECTION_ALPHA):
    """Return the verified backward-elimination tables."""
    _, binding, _ = _context(alphas, selection_alpha)
    receipt = json.loads((OUT / "receipt.json").read_text("utf8"))
    if receipt["status"] != "complete" or receipt["signature"] != signature(binding):
        raise ValueError("Backward-elimination results are incomplete or stale. Run the supplementary fit.")
    tables = {name: [] for name in TABLES}
    for day in DAYS:
        artifact = OUT / f"s{day}.joblib"
        if not _verified(artifact, receipt["artifacts"].get(artifact.name)):
            raise ValueError(f"Cannot verify backward Coxnet artifact: {artifact}")
        for name, records in joblib.load(artifact)["tables"].items():
            tables[name].extend(records)
    return {name: pd.DataFrame(records) for name, records in tables.items()}


if __name__ == "__main__":
    run_study()
