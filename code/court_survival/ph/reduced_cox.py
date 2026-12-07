"""Exploratory Coxnet reduction using the saved full-model coefficient screen."""
from copy import copy
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from ..parametric.evaluation import score_matrix
from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.comparisons import paired_curve_bootstrap
from ..pooled.cox import fit_cox_path
from ..pooled.dataset import pooled_frames
from ..pooled.diagnostics import encoded_source
from ..pooled.encoding import ExpandedEncoder, centered_gram, rank_columns
from ..pooled.metrics import prepare_brier, score_ibs_windows
from ..pooled.training import (
    OUT as PRIMARY, arms, choose_development_fit, coefficient_tables, directory_for,
    fit_matrix, fitted_config, predict_matrix, select_cohort,
)
from ..pooled.utils import signature
from ..runtime import ROOT, sha256, write_json
from .analysis import input_bindings, reference_bindings, versions

OUT = PRIMARY / "reduced_cox"
DAYS = (0, 15, 30, 45, 60)
SCOPE = "complete_case"
FAMILY = "cox_reduced"
L1_RATIO = 1e-6
DEFAULT_ALPHAS = np.geomspace(1e-6, 1e-2, 9).tolist()
TABLES = ("screens", "candidates", "refit_failures", "coefficients", "scores",
          "daily", "calibration", "contrasts", "bands")


def screened_terms(table):
    """Return None when Wald inference is unavailable, and () for an empty screen."""
    finite = np.isfinite(table.nominal_p)
    if not finite.any():
        return None
    return tuple(table.loc[finite & table.nominal_p.lt(.05), "encoded_feature"])


def _primary_screen(day, arm, window):
    directory = directory_for((SCOPE, day, "full", "cox", arm, window))
    receipt = json.loads((directory / "receipt.json").read_text("utf8"))
    path = directory / "full_coefficients.csv"
    if receipt["status"] != "complete" or sha256(path) != receipt["artifacts"][path.name]:
        raise ValueError(f"Cannot verify the full-model coefficient screen: {path}")
    table = pd.read_csv(path)
    if table.encoded_feature.tolist() != receipt["model"]["effective_features"]:
        raise ValueError(f"Coefficient names differ from the saved design: {path}")
    return directory, receipt, table


def _run_context(alphas):
    grid = sorted(set(float(value) for value in alphas))
    if len(grid) < 2 or not np.isfinite(grid).all() or grid[0] <= 0:
        raise ValueError("Specify at least two distinct, finite, positive Coxnet alphas")
    cfg = fitted_config()
    target = cfg["analysis_settings"]["target"]
    path = PRIMARY / "parametric/loglogistic_evaluation.json"
    saved = json.loads(path.read_text("utf8"))
    parametric_receipt = path.with_name("receipt.json")
    inputs = input_bindings(cfg)
    benchmarks = saved["binding"]
    if (saved["status"] != "complete" or signature(benchmarks) != saved["signature"]
            or signature(saved["tables"]) != saved["data_sha256"]
            or benchmarks["primary_receipt_sha256"] != sha256(PRIMARY / "receipt.json")
            or benchmarks["parametric_receipt_sha256"] != sha256(parametric_receipt)
            or benchmarks["target"] != target
            or inputs != json.loads(parametric_receipt.read_text("utf8"))["inputs"]
            or any(sha256(ROOT / "code/court_survival" / name) != digest
                   for name, digest in benchmarks["producers"].items())):
        raise ValueError("The Section 7 benchmark cache differs from the current inputs or producers")
    comparisons = {key: pd.DataFrame(value) for key, value in saved["tables"].items()}
    refs = {}
    for window in target["windows"]:
        refs.update(reference_bindings(window))
    sources = ("ph/reduced_cox.py", "pooled/encoding.py", "pooled/diagnostics.py",
               "pooled/training.py", "pooled/cox.py", "pooled/checkpoints.py",
               "pooled/cohort.py", "pooled/utils.py", "runtime.py")
    binding = dict(alphas=grid, l1_ratio=L1_RATIO, p_threshold=.05, target=target,
                   inputs=inputs, references=refs, benchmarks=sha256(path), versions=versions(),
                   producers={name: sha256(ROOT / "code/court_survival" / name) for name in sources})
    return cfg, binding, comparisons


def _tuning_encoder(train, development, arm):
    # Freeze the development contrast identities (including the reference).
    # Numeric scales, medians and the existence of missingness flags use train.
    encoder = ExpandedEncoder(arm).fit(train)
    numeric = [name for name in encoder.raw_names_ if not name.startswith("category__")]
    encoder.category_rules_ = development.category_rules_
    encoder.raw_names_ = [
        f"category__{field}={level}"
        for field, rule in encoder.category_rules_.items()
        for level in rule["levels"] if level != rule["reference"]
    ] + numeric
    return encoder


def _select_matrix(raw, lookup, names):
    columns = [lookup[name] for name in names if name in lookup]
    return raw[:, columns]


def _tune(x, xt, train, tune, cfg, alphas, windows, times, meta):
    support = prepare_brier(tune, tune, times, cfg)
    event, duration = train.event.to_numpy(bool), train.residual_days.to_numpy(float)
    candidates = []

    def record(alpha, fit=None, error=""):
        row = dict(candidate=len(candidates), alpha=alpha, l1_ratio=L1_RATIO,
                   status="failed" if error else "complete", error=error)
        scores = {} if error else score_ibs_windows(
            tune, tune, predict_matrix(fit, "cox", xt, times), times, windows, cfg, prepared=support)
        for window in windows:
            item = scores.get(window, dict(ibs=np.nan, supported=False, reason="candidate_failure"))
            for key, value in item.items():
                row[f"{key}_{window}"] = value
        candidates.append(row)

    if x.shape[1] == 0:
        for alpha in alphas:
            record(alpha, fit_matrix(x, train, "cox", alpha, 1))
        return candidates

    alphas = list(reversed(alphas))
    for start in range(0, len(alphas), 5):
        batch = alphas[start:start+5]
        try:
            fits = fit_cox_path(x, event, duration, batch, l1_ratio=L1_RATIO)
        except (ValueError, ArithmeticError, ConvergenceWarning):
            fits = []
            for alpha in batch:
                try:
                    fits.extend(fit_cox_path(x, event, duration, [alpha], l1_ratio=L1_RATIO))
                except (ValueError, ArithmeticError, ConvergenceWarning) as exc:
                    record(alpha, error=f"{type(exc).__name__}: {exc}")
        for fit in fits:
            record(fit["alpha"], fit)
    print(f"{meta}: scored {sum(r['status'] == 'complete' for r in candidates)}/{len(candidates)} alphas",
          flush=True)
    return candidates


def _fit_day(day, frames, cfg, binding, benchmark):
    target = binding["target"]
    windows = target["windows"]
    times = np.arange(1, max(windows)+1, dtype=float)
    train, tune, dev, test = (frames[name] for name in
                             ("train", "tune_evaluation", "development", "test_evaluation"))
    tables = {name: [] for name in TABLES}
    models, probabilities = {}, {}
    for arm in arms(SCOPE, day):
        matched = benchmark["scores"].query("day == @day and arm == @arm")
        if matched.empty or not matched.n.eq(len(test)).all():
            raise ValueError(f"Section 7 comparison cohort differs at day {day}/{arm}")
        groups = {}
        development = None
        for window in windows:
            directory, receipt, table = _primary_screen(day, arm, window)
            names = screened_terms(table)
            meta = dict(day=day, arm=arm, window=window)
            options = receipt["selected_hyperparameters"]
            screen = dict(**meta, full_alpha=options["alpha"], full_l1_ratio=options["l1_ratio"],
                          full_terms=len(table), full_tested=int(np.isfinite(table.nominal_p).sum()))
            tables["screens"].append(screen)
            if names is None:
                screen.update(status="full-model Wald p-values unavailable")
                continue
            if development is None:
                path = directory / "model.joblib"
                if sha256(path) != receipt["artifacts"][path.name]:
                    raise ValueError(f"Cannot verify development encoder: {path}")
                development = joblib.load(path)["encoder"]
            if development.metadata() != receipt["model"]["preprocessing"]:
                raise ValueError(f"Full Coxnet development encoding changed at day {day}/{arm}/{window}")
            groups.setdefault(names, []).append((window, table, screen))

        if not groups:
            continue
        training = _tuning_encoder(train, development, arm)
        lookup = {name: i for i, name in enumerate(training.raw_names_)}
        raw_train, raw_tune = (training._raw_transform(frame) for frame in (train, tune))
        raw_dev, raw_test = (development.transform(frame) for frame in (dev, test))
        dev_lookup = {name: i for i, name in enumerate(development.names_)}
        for group in groups.values():
            names = screened_terms(group[0][1])
            group_windows = [item[0] for item in group]
            x_train = _select_matrix(raw_train, lookup, names)
            keep, _, _ = rank_columns(centered_gram(x_train))
            x_train = x_train[:, keep]
            x_tune = _select_matrix(raw_tune, lookup, names)[:, keep]
            x_dev, x_test = (matrix[:, [dev_lookup[name] for name in names]]
                             for matrix in (raw_dev, raw_test))
            desc = f"Day {day}/{arm}, windows {group_windows}, {len(names)} terms"
            print(f"{desc}: tuning", flush=True)
            candidate = _tune(x_train, x_tune, train, tune, cfg, binding["alphas"],
                              group_windows, times[:max(group_windows)], desc)
            fitted, failed = {}, {}

            def refit(options):
                alpha = options["alpha"]
                if alpha not in fitted:
                    fitted[alpha] = fit_matrix(x_dev, dev, "cox", options, 1)
                return fitted[alpha]

            for window, original, screen in group:
                meta = dict(day=day, arm=arm, window=window, family=FAMILY)
                for row in candidate:
                    tables["candidates"].append(dict(**meta, alpha=row["alpha"], l1_ratio=L1_RATIO,
                        validation_ibs=row[f"ibs_{window}"], supported=row[f"supported_{window}"],
                        reason=row[f"reason_{window}"], status=row["status"], error=row["error"]))
                screen.update(selected_terms=len(names), tuning_terms=x_train.shape[1])
                winner = choose_development_fit(candidate, window, "cox", refit, failed)
                fit = winner["fit"]
                reduced = coefficient_tables(fit, names, "cox", development)["coefficients"]
                before = original.set_index("encoded_feature")["nominal_p"]
                for row in reduced.itertuples(index=False):
                    tables["coefficients"].append(dict(**meta, encoded_feature=row.encoded_feature,
                        source_feature=encoded_source(row.encoded_feature), coefficient=row.coefficient,
                        standard_error=row.standard_error, full_nominal_p=before[row.encoded_feature],
                        reduced_nominal_p=row.nominal_p, reduced_p_lt_05=bool(row.nominal_p < .05)))
                pass_count = int(reduced.nominal_p.lt(.05).sum())
                alpha = winner["options"]["alpha"]
                screen.update(status="fitted" if names else "fitted baseline only", alpha=alpha,
                              validation_ibs=winner["best"][f"ibs_{window}"],
                              validation_rank=winner["validation_rank"],
                              alpha_at_grid_edge=alpha in (binding["alphas"][0], binding["alphas"][-1]),
                              reduced_p_lt_05=pass_count, reduced_p_ge_05=len(names)-pass_count)
                for failure in winner["failures"]:
                    tables["refit_failures"].append(dict(day=day, arm=arm, **failure))
                models[(arm, window)] = dict(fit=fit, names=names)
                probability = predict_matrix(fit, "cox", x_test, times)
                if day:
                    probabilities[(arm, window)] = probability[:, :window].copy()
                score, curve, calibration = score_matrix(
                    test, probability, times, cfg, horizons=target["report_horizons"],
                    window=window, daily_auc=window == target["diagnostic_window"])
                tables["scores"].append(dict(**meta, **score))
                if window == target["diagnostic_window"]:
                    tables["daily"].extend(curve.assign(**meta).to_dict("records"))
                tables["calibration"].extend(calibration.assign(**meta).to_dict("records"))
                print(f"Day {day}/{arm}, IBS 1–{window}: alpha={alpha:g}; {pass_count}/{len(names)} pass again",
                      flush=True)
        models[arm] = development
    for window in windows:
        if all((arm, window) in probabilities for arm in ("context", "process")):
            result = paired_curve_bootstrap(test, probabilities[("context", window)],
                probabilities[("process", window)], times[:window], cfg, window=window)
            meta = dict(day=day, window=window, family=FAMILY)
            tables["contrasts"].append(dict(**meta, **result["summary"]))
            if window == target["diagnostic_window"]:
                tables["bands"].extend(result["daily"].assign(**meta).to_dict("records"))
    return dict(tables=tables, models=models)


def _atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def _verified(path, expected):
    return bool(expected and path.is_file() and sha256(path) == expected)


def run_study(alphas=DEFAULT_ALPHAS):
    """Fit or resume only the supplementary reduced Coxnet experiment."""
    cfg, binding, benchmark = _run_context(alphas)
    cfg = dict(cfg, resources=dict(cfg.get("resources", {}), bootstrap_replicates=200))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "receipt.json"
    receipt = json.loads(path.read_text("utf8")) if path.exists() else {}
    if receipt.get("signature") != signature(binding):
        receipt = dict(status="running", signature=signature(binding), binding=binding, artifacts={})
    rows = None
    with threadpool_limits(limits=4), warnings.catch_warnings():
        # A zero vector is a legitimate strong-penalty candidate.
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


def read_results(alphas=DEFAULT_ALPHAS):
    """Read the verified experiment and the matched benchmark tables."""
    _, binding, benchmarks = _run_context(alphas)
    receipt = json.loads((OUT / "receipt.json").read_text("utf8"))
    if receipt["status"] != "complete" or receipt["signature"] != signature(binding):
        raise ValueError("Reduced Coxnet results are incomplete or stale. Run the supplementary fit.")
    rows = {name: [] for name in TABLES}
    for day in DAYS:
        artifact = OUT / f"s{day}.joblib"
        if not _verified(artifact, receipt["artifacts"].get(artifact.name)):
            raise ValueError(f"Cannot verify reduced Coxnet artifact: {artifact}")
        for name, records in joblib.load(artifact)["tables"].items():
            rows[name].extend(records)
    tables = {name: pd.DataFrame(values) for name, values in rows.items()}
    for name, frame in benchmarks.items():
        tables[name] = pd.concat([frame, tables[name]], ignore_index=True)
    return tables, binding["target"]


if __name__ == "__main__":
    run_study()
