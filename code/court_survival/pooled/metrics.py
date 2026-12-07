"""Matched-cohort survival accuracy, grouped calibration and paired uncertainty.

Support and calibration adapt the existing study's evaluation/metrics.py and
evaluation/scoring.py. We retain its reverse-KM IPCW thresholds, event <= h /
control > h definitions, within-bin log-log KM intervals, 80% bootstrap-success
gate and Uno-C convention excluding events exactly at tau. Changes are a daily
5..30 grid, one common cohort at every horizon, a fast Brier-only tuning path,
and Brier-only paired court bootstrap. Model fitting never occurs here.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, integrated_brier_score, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator


SUPPORT_COLUMNS = [
    "time", "n", "cases", "controls", "censored_by_h", "g_h", "minimum_g",
    "maximum_ipcw_weight", "effective_n", "supported", "reason",
]
SCORE_COLUMNS = ["time", "supported", "reason", "brier", "auc"]
ERROR_COLUMNS = ["metric", "time", "error"]
CALIBRATION_COLUMNS = [
    "time", "bin", "bin_n", "predicted_risk", "observed_km_risk", "lower", "upper",
    "events_by_h", "observed_beyond_h", "supported", "reason", "interval_method",
]
BOOTSTRAP_COLUMNS = [
    "family", "comparison", "estimate", "lower", "upper", "supported", "reason",
    "n", "n_courts", "requested_resamples", "successful_resamples", "confidence_level",
    "difference_direction", "uncertainty_scope", "censoring_reference",
]


def survival_target(frame) -> np.ndarray:
    """Build sksurv's (event: bool, time: float) target for residual waiting.

    A day30/day60 pending landmark must have strictly positive residual time.
    No event is imputed and no selective time shift is applied to fit a model.
    """
    event = frame["event"]
    if event.isna().any() or not event.isin([0, 1, False, True]).all():
        raise ValueError("Survival event indicators must be known and binary")
    duration = pd.to_numeric(frame["residual_days"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Residual survival times must be finite and positive")
    y = np.empty(len(frame), dtype=[("event", "?"), ("time", "<f8")])
    y["event"], y["time"] = event.to_numpy(dtype=bool), duration
    return y


def _target(value):
    if isinstance(value, pd.DataFrame):
        return survival_target(value)
    y = np.asarray(value)
    if y.dtype.names is None or len(y.dtype.names) != 2:
        raise ValueError("Use a DataFrame or two-field structured survival target")
    event, duration = y[y.dtype.names[0]], y[y.dtype.names[1]]
    if event.dtype.kind != "b" or not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Survival targets require binary events and finite positive times")
    result = np.empty(len(y), dtype=[("event", "?"), ("time", "<f8")])
    result["event"], result["time"] = event, duration
    return result


def _times(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) <= 0):
        raise ValueError("Metric times must be finite, strictly increasing nonnegative days")
    return times


def _probabilities(probabilities, n, times):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (n, len(times)) or not np.isfinite(probabilities).all():
        raise ValueError("Survival matrix must match evaluation cases and time order")
    if np.any((probabilities < 0) | (probabilities > 1)) or np.any(np.diff(probabilities, axis=1) > 1e-8):
        raise ValueError("Survival predictions must lie in [0,1] and be nonincreasing")
    return probabilities


def _support_and_weights(y_reference, y_evaluation, times, cfg):
    """Fit G once and inspect only the event times needed by each horizon.

    Nonzero weights are 1/G(T) for observed events by h and 1/G(h) for controls
    beyond h. Early censored observations contribute zero. This is the same
    Brier formula as sksurv, without requiring G at irrelevant late event times.
    """
    policy = cfg.get("support", {})
    min_cases = int(policy.get("min_horizon_events", 5))
    min_controls = int(policy.get("min_horizon_controls", 5))
    min_g = float(policy.get("minimum_G", .1))
    min_effective = float(policy.get("min_effective_n", 20))
    max_ipcw = float(policy.get("max_ipcw_weight", 10))
    if min(min_cases, min_controls) < 1 or not 0 < min_g <= 1 or min_effective < 0 or not np.isfinite(min_effective) or max_ipcw <= 0 or np.isnan(max_ipcw):
        raise ValueError("Invalid metric-support policy")
    reference_error = None
    censoring = None
    if not len(y_reference):
        reference_error = "empty_censoring_reference"
    else:
        try:
            censoring = CensoringDistributionEstimator().fit(y_reference)
        except ValueError as exc:
            reference_error = str(exc)
    event, duration = y_evaluation["event"], y_evaluation["time"]
    rows, all_weights = [], []
    for horizon in times:
        cases, controls = event & (duration <= horizon), duration > horizon
        reasons = []
        if not len(y_evaluation):
            reasons.append("empty_evaluation_cohort")
        if reference_error:
            reasons.append("censoring_reference_unestimable:" + reference_error)
        if y_reference["event"].sum() < 1:
            reasons.append("insufficient_reference_events")
        if cases.sum() < min_cases:
            reasons.append("insufficient_cases")
        if controls.sum() < min_controls:
            reasons.append("insufficient_controls")
        if len(duration) and not duration.min() <= horizon < duration.max():
            reasons.append("outside_evaluation_followup")
        g_h = g_min = maximum_weight = effective_n = np.nan
        weights = np.zeros(len(duration), dtype=float)
        try:
            if censoring is None:
                raise ValueError(reference_error)
            g_h = float(censoring.predict_proba(np.array([horizon]))[0])
            g_event = censoring.predict_proba(duration[cases])
            g_min = float(min(g_h, np.min(g_event) if len(g_event) else 1.0))
            if g_min < min_g:
                reasons.append("censoring_positivity_failure")
            if g_min > 0:
                weights[cases], weights[controls] = 1 / g_event, 1 / g_h
                nonzero = weights[weights > 0]
                maximum_weight = float(nonzero.max()) if len(nonzero) else np.nan
                effective_n = float(nonzero.sum() ** 2 / np.square(nonzero).sum()) if len(nonzero) else 0.0
                if maximum_weight > max_ipcw:
                    reasons.append("excessive_ipcw_weight")
                if effective_n < min_effective:
                    reasons.append("insufficient_effective_n")
        except ValueError:
            reasons.append("outside_censoring_reference_support")
        rows.append({
            "time": float(horizon), "n": len(y_evaluation), "cases": int(cases.sum()),
            "controls": int(controls.sum()), "censored_by_h": int((~event & (duration <= horizon)).sum()),
            "g_h": g_h, "minimum_g": g_min, "maximum_ipcw_weight": maximum_weight,
            "effective_n": effective_n, "supported": not reasons, "reason": ";".join(reasons),
        })
        all_weights.append(weights)
    return pd.DataFrame(rows, columns=SUPPORT_COLUMNS), all_weights


def metric_support(reference, evaluation, times, cfg) -> pd.DataFrame:
    """Inspect positivity and sample support without calculating model accuracy."""
    return _support_and_weights(_target(reference), _target(evaluation), _times(times), cfg)[0]


def _brier(y, survival, horizon, weights):
    cases = y["event"] & (y["time"] <= horizon)
    squared_error = np.where(cases, survival ** 2, (1 - survival) ** 2)
    return float(np.dot(weights, squared_error) / len(y))


def prepare_brier(reference, evaluation, times, cfg):
    """Censoring weights shared by every candidate; valid before the first event.

    This is the native IPCW Brier formula, extended to early days on which the
    library's generic observed-time-range check is unnecessarily restrictive.
    AUC case/control requirements do not govern probability-error scoring.
    """
    yr, ye, times = _target(reference), _target(evaluation), _times(times)
    policy = cfg.get("support", {})
    censoring = CensoringDistributionEstimator().fit(yr)
    g = np.zeros(len(times))
    within = times <= censoring.unique_time_[-1]
    if within.any():
        g[within] = censoring.predict_proba(times[within])
    event_g = np.ones(len(ye))
    needed = ye["event"] & (ye["time"] <= times[-1])
    if needed.any():
        event_g[needed] = censoring.predict_proba(ye["time"][needed])
    cases = ye["event"][:, None] & (ye["time"][:, None] <= times)
    controls = ye["time"][:, None] > times
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(cases, 1/np.maximum(event_g[:, None], 1e-12),
                           np.where(controls, 1/np.maximum(g[None, :], 1e-12), 0.))
    records = []
    for j, t in enumerate(times):
        used = event_g[cases[:, j]]
        minimum = float(min(g[j], used.min(initial=1.)))
        maximum = float(weights[:, j].max(initial=0.))
        effective = float(weights[:, j].sum()**2 / np.square(weights[:, j]).sum()) if weights[:, j].any() else 0.
        reasons = []
        if not len(ye) or t >= ye["time"].max(initial=0): reasons.append("outside_evaluation_followup")
        if minimum < policy.get("minimum_G", .1): reasons.append("censoring_positivity_failure")
        if maximum > policy.get("max_ipcw_weight", 10): reasons.append("excessive_ipcw_weight")
        if effective < policy.get("min_effective_n", 20): reasons.append("insufficient_effective_n")
        records.append(dict(time=float(t), n=len(ye), cases=int(cases[:, j].sum()),
            controls=int(controls[:, j].sum()), g_h=float(g[j]), minimum_g=minimum,
            maximum_ipcw_weight=maximum, effective_n=effective,
            supported=not reasons, reason=";".join(reasons)))
    return cases, weights, pd.DataFrame(records)


def brier_curve(reference, evaluation, probabilities, times, cfg, *, prepared=None):
    times = _times(times)
    probabilities = _probabilities(probabilities, len(evaluation), times)
    cases, weights, support = prepare_brier(reference, evaluation, times, cfg) if prepared is None else prepared
    result = support.copy()
    loss = np.where(cases, probabilities**2, (1-probabilities)**2)
    result["brier"] = np.sum(weights*loss, axis=0)/len(evaluation)
    result.loc[~result.supported, "brier"] = np.nan
    return result


def score_ibs_windows(reference, evaluation, probabilities, times, windows, cfg, *, prepared=None):
    curve = brier_curve(reference, evaluation, probabilities, times, cfg, prepared=prepared)
    result = {}
    for end in windows:
        selected = curve.loc[curve.time.between(1, end)]
        supported = len(selected) == end and selected.supported.all() and selected.brier.notna().all()
        result[end] = dict(ibs=float(np.trapezoid(selected.brier, selected.time)/(end-1)) if supported else np.nan,
            supported=bool(supported), reason=";".join(selected.loc[~selected.supported, "reason"].unique()))
    return result


def score_brier_horizon(reference, evaluation, survival, horizon, cfg) -> dict:
    """Fast tuning helper returning support fields plus ``brier``.

    ``survival`` is one S(h) per evaluation row. The caller supplies the declared
    nuisance reference explicitly, usually the supported tuning rows themselves.
    Unsupported cohorts return NaN and a reason; no AUC or calibration is run.
    """
    yr, ye = _target(reference), _target(evaluation)
    times = _times([horizon])
    probabilities = np.asarray(survival, dtype=float).reshape(-1, 1)
    probabilities = _probabilities(probabilities, len(ye), times)
    support, weights = _support_and_weights(yr, ye, times, cfg)
    result = support.iloc[0].to_dict()
    horizon_target = ye.copy()
    horizon_target["event"][horizon_target["time"] > horizon] = False
    result["brier"] = float(brier_score(yr, horizon_target, probabilities, times)[1][0]) if result["supported"] else np.nan
    return result




def _calibration(y, risk, horizon, n_bins=5, minimum_bin_size=20):
    """Group equal risks together and show KM, with honest within-bin intervals."""
    if not len(y):
        return pd.DataFrame(columns=CALIBRATION_COLUMNS)
    edges = np.unique(np.quantile(risk, np.linspace(0, 1, n_bins + 1)))
    groups = np.zeros(len(risk), dtype=int) if len(edges) == 1 else np.searchsorted(edges[1:-1], risk, side="right")
    rows = []
    for group in np.unique(groups):
        selected = groups == group
        reasons = []
        if selected.sum() < minimum_bin_size:
            reasons.append("insufficient_bin_size")
        if y["time"][selected].max() < horizon:
            reasons.append("outside_bin_followup")
        observed = lower = upper = np.nan
        if not reasons:
            grid, survival, interval = kaplan_meier_estimator(y["event"][selected], y["time"][selected], conf_type="log-log")
            index = np.searchsorted(grid, horizon, side="right") - 1
            observed = 0.0 if index < 0 else float(1 - survival[index])
            lower = 0.0 if index < 0 else float(1 - interval[1, index])
            upper = 0.0 if index < 0 else float(1 - interval[0, index])
        rows.append({
            "time": float(horizon), "bin": int(group), "bin_n": int(selected.sum()),
            "predicted_risk": float(risk[selected].mean()), "observed_km_risk": observed,
            "lower": lower, "upper": upper, "events_by_h": int((selected & y["event"] & (y["time"] <= horizon)).sum()),
            "observed_beyond_h": int((selected & (y["time"] > horizon)).sum()),
            "supported": not reasons, "reason": ";".join(reasons),
            "interval_method": "within_bin_KM_log_log_95pct",
        })
    return pd.DataFrame(rows, columns=CALIBRATION_COLUMNS)


def score_survival(reference, evaluation, probabilities, times, cfg, *, concordance_risk=None) -> dict:
    """Score a matched survival matrix; every returned value is a DataFrame.

    ``scores`` contains daily IPCW Brier and cumulative/dynamic AUC; ``support``
    records the unchanged gates. ``integrated`` has one row containing IBS over
    the supplied grid (only when every day is supported) and Uno C at tau30
    with scalar risk 1-S(30). ``calibration`` uses five tied-risk groups at30,
    requiring at least20 rows per bin. ``errors`` records library failures.
    Inputs may be DataFrames or structured arrays; both must use the same row
    ordering as the probability matrix. The caller chooses the reference.
    Optional native scalar ``concordance_risk`` changes only Uno's ranking;
    Brier, AUC and calibration always use the supplied survival probabilities.
    """
    yr, ye, times = _target(reference), _target(evaluation), _times(times)
    probabilities = _probabilities(probabilities, len(ye), times)
    if concordance_risk is not None:
        concordance_risk = np.asarray(concordance_risk, dtype=float)
        if concordance_risk.shape != (len(ye),) or not np.isfinite(concordance_risk).all():
            raise ValueError("One finite concordance risk per evaluation case is required")
    support, weights = _support_and_weights(yr, ye, times, cfg)
    scores = support[["time", "supported", "reason"]].copy()
    scores["brier"], scores["auc"] = np.nan, np.nan
    errors = []
    for j, row in support.iterrows():
        if not row.supported:
            continue
        horizon_target = ye.copy()
        horizon_target["event"][horizon_target["time"] > times[j]] = False
        scores.loc[j, "brier"] = float(brier_score(yr, horizon_target, probabilities[:, [j]], [times[j]])[1][0])
        try:
            # The AUC API computes weights at all event times. Late events are
            # controls at this horizon; masking only their event flags avoids
            # irrelevant tail-G demands without changing a case or control.
            horizon_target = ye.copy()
            horizon_target["event"][horizon_target["time"] > times[j]] = False
            scores.loc[j, "auc"] = float(cumulative_dynamic_auc(yr, horizon_target, 1 - probabilities[:, [j]], [times[j]])[0][0])
        except (ValueError, ZeroDivisionError) as exc:
            scores.loc[j, "supported"] = False
            scores.loc[j, "reason"] += ";auc_library_support_failure"
            errors.append({"metric": "auc", "time": times[j], "error": str(exc)})

    ibs = np.nan
    ibs_supported = bool(len(times) >= 2 and scores.supported.all() and scores.brier.notna().all())
    if ibs_supported:
        # This is sksurv's trapezoidal integrated Brier definition, not a mean.
        horizon_target = ye.copy()
        horizon_target["event"][horizon_target["time"] > times[-1]] = False
        ibs = float(integrated_brier_score(yr, horizon_target, probabilities, times))
    tau = float(cfg.get("metrics", {}).get("primary_horizon", 30))
    primary_positions = np.flatnonzero(times == tau)
    concordance = np.nan
    calibration = pd.DataFrame(columns=CALIBRATION_COLUMNS)
    if len(primary_positions):
        j = int(primary_positions[0])
        risk = 1 - probabilities[:, j]
        calibration = _calibration(ye, risk, tau)
        if bool(support.iloc[j].supported):
            try:
                ranking = risk if concordance_risk is None else concordance_risk
                concordance = float(concordance_index_ipcw(yr, ye, ranking, tau=tau)[0])
            except (ValueError, ZeroDivisionError) as exc:
                errors.append({"metric": "uno_c", "time": tau, "error": str(exc)})
        else:
            errors.append({"metric": "uno_c", "time": tau, "error": "unsupported:" + str(support.iloc[j].reason)})
    integrated = pd.DataFrame([{
        "n": len(ye), "integrated_brier": ibs,
        "ibs_start": float(times[0]) if len(times) >= 2 else np.nan,
        "ibs_end": float(times[-1]) if len(times) >= 2 else np.nan,
        "supported_ibs": ibs_supported,
        "ibs_reason": "" if ibs_supported else "requires_at_least_two_days_and_support_at_every_day",
        "concordance_ipcw": concordance, "concordance_tau": tau,
        "uno_c_tau30_excludes_exact30": concordance if tau == 30 else np.nan,
        "concordance_event_boundary": "event_time_strictly_less_than_tau",
        "risk_definition": "1-S(primary_horizon)" if concordance_risk is None else "native_model_risk",
    }])
    return {"scores": scores[SCORE_COLUMNS], "support": support, "integrated": integrated,
            "calibration": calibration, "errors": pd.DataFrame(errors, columns=ERROR_COLUMNS)}


def paired_brier_bootstrap(frame, probabilities, comparisons, cfg) -> dict:
    """Paired court resampling, conditional on the saved fitted models.

    ``probabilities`` maps a model-arm name to its S(30) vector. Each comparison
    is (family, label, left_name, right_name). Whole courts are sampled together
    for every model, retaining repeated case rows when a court is drawn twice.
    G is refitted to the resampled evaluation labels for every draw. Only the
    exact Brier contributions are recomputed, which is mathematically identical
    to repeated sksurv Brier calls but avoids 200 full daily AUC evaluations.
    Confidence bounds require at least80% supported draws and at least5 original
    courts (configurable in a labelled fixture), matching the original study.
    """
    n_resamples = int(cfg.get("resources", {}).get("bootstrap_replicates", 200))
    minimum_courts = max(2, int(cfg.get("support", {}).get("min_courts", 5)))
    horizon = float(cfg.get("metrics", {}).get("primary_horizon", 30))
    confidence = .95
    empty_samples = pd.DataFrame(columns=["draw", "family", "comparison", "difference"])
    failure_columns = ["draw", "reason"]
    if not comparisons:
        return {"summary": pd.DataFrame(columns=BOOTSTRAP_COLUMNS), "samples": empty_samples,
                "failures": pd.DataFrame(columns=failure_columns)}
    if frame[["case_id", "court_name"]].isna().any().any():
        raise ValueError("Paired bootstrap requires recorded case and court identities")
    if not frame.case_id.is_unique:
        raise ValueError("Initial bootstrap cohort must contain each case once")
    clusters = sorted(frame.court_name.unique())
    y = survival_target(frame)
    probabilities = {name: _probabilities(np.asarray(values).reshape(-1, 1), len(y), [horizon])[:, 0]
                     for name, values in probabilities.items()}
    point_support, point_weights = _support_and_weights(y, y, [horizon], cfg)
    point_scores = {name: _brier(y, values, horizon, point_weights[0]) for name, values in probabilities.items()} if bool(point_support.iloc[0].supported) else {}
    reason = ""
    if not bool(point_support.iloc[0].supported):
        reason = "unsupported_point:" + str(point_support.iloc[0].reason)
    elif len(clusters) < minimum_courts:
        reason = "insufficient_courts"
    elif n_resamples < 2:
        reason = "insufficient_requested_resamples"
    draws, failures = [], []
    if reason:
        failures.append({"draw": -1, "reason": reason})
    else:
        positions = [np.flatnonzero(frame.court_name.to_numpy() == cluster) for cluster in clusters]
        rng = np.random.default_rng(int(cfg.get("seed", 20261022)))
        for draw in range(n_resamples):
            selected = np.concatenate([positions[i] for i in rng.integers(0, len(clusters), len(clusters))])
            sample = y[selected]
            support, weights = _support_and_weights(sample, sample, [horizon], cfg)
            if not bool(support.iloc[0].supported):
                failures.append({"draw": draw, "reason": str(support.iloc[0].reason)})
                continue
            scores = {name: _brier(sample, values[selected], horizon, weights[0]) for name, values in probabilities.items()}
            for family, label, left, right in comparisons:
                draws.append({"draw": draw, "family": family, "comparison": label, "difference": scores[left] - scores[right]})
    samples = pd.DataFrame(draws, columns=empty_samples.columns)
    successful = int(samples.draw.nunique())
    supported = not reason and successful >= math.ceil(.8 * n_resamples)
    if not supported and not reason:
        reason = "insufficient_supported_bootstrap_draws"
    rows = []
    for family, label, left, right in comparisons:
        values = samples.loc[samples.family.eq(family) & samples.comparison.eq(label), "difference"]
        rows.append({
            "family": family, "comparison": label,
            "estimate": point_scores[left] - point_scores[right] if point_scores else np.nan,
            "lower": float(values.quantile(.025)) if supported else np.nan,
            "upper": float(values.quantile(.975)) if supported else np.nan,
            "supported": bool(supported), "reason": reason, "n": len(y), "n_courts": len(clusters),
            "requested_resamples": n_resamples, "successful_resamples": successful,
            "confidence_level": confidence, "difference_direction": "process_minus_comparator; negative_favors_process",
            "uncertainty_scope": "paired_whole_courts_conditional_on_frozen_fits; evaluation_G_refit_each_draw",
            "censoring_reference": "evaluation",
        })
    return {"summary": pd.DataFrame(rows, columns=BOOTSTRAP_COLUMNS), "samples": samples,
            "failures": pd.DataFrame(failures, columns=failure_columns)}


def _metadata_equal(actual, expected, column):
    if column == "registration_date":
        return pd.to_datetime(actual).eq(pd.to_datetime(expected)).all()
    return (actual.eq(expected) | (actual.isna() & expected.isna())).all()


def _prediction_matrix(rows, test, times):
    expected_ids = set(test.case_id)
    if set(rows.case_id) != expected_ids:
        raise ValueError("Every model must predict identical eligible test cases, including unscored filings")
    if rows.duplicated(["case_id", "time"]).any():
        raise ValueError("Duplicate case-time within a model-arm prediction")
    for column in ("court_name", "population_group", "origin_days", "event", "residual_days", "partition", "registration_date"):
        if column not in rows:
            raise ValueError(f"Saved prediction lacks required canonical metadata: {column}")
        if rows.groupby("case_id")[column].nunique(dropna=False).gt(1).any():
            raise ValueError(f"Saved prediction metadata changes across times: {column}")
        recorded = rows.drop_duplicates("case_id").set_index("case_id")[column]
        canonical = test.set_index("case_id")[column]
        if not _metadata_equal(recorded.reindex(canonical.index), canonical, column):
            raise ValueError(f"Saved prediction {column} differs from canonical test rows")
    grid = rows.pivot(index="case_id", columns="time", values="survival").reindex(index=test.case_id)
    all_times = _times(grid.columns.to_numpy(dtype=float))
    _probabilities(grid.to_numpy(dtype=float), len(test), all_times)
    if not set(times).issubset(set(all_times)):
        raise ValueError("Saved predictions omit required evaluation times")
    return grid.reindex(columns=times).to_numpy(dtype=float)


def evaluate_task(frames, predictions, cfg) -> dict[str, pd.DataFrame]:
    """Evaluate one population/origin with shared rows across all saved arms.

    ``predictions`` is long (one case/model/arm/day per row), including every
    eligible test case. Canonical outcomes are checked against ``frames['test']``;
    missing model cases are an error, never silently intersected away. The score
    subset is ``test_evaluation`` for every day and every model. Outputs are
    metrics, support, integrated, calibration, paired_comparisons, errors,
    bootstrap_failures and inventory. Unsupported statistical tasks remain rows
    with missing estimates, support reasons and retained denominators.
    """
    times = _times(cfg.get("metrics", {}).get("days", list(range(5, 31))))
    horizon = float(cfg.get("metrics", {}).get("primary_horizon", 30))
    if horizon not in times:
        raise ValueError("Evaluation grid must contain the primary horizon")
    test = frames["test"].sort_values("case_id", kind="stable").reset_index(drop=True)
    evaluation = frames["test_evaluation"].sort_values("case_id", kind="stable").reset_index(drop=True)
    if not test.case_id.is_unique or not evaluation.case_id.is_unique or not evaluation.case_id.isin(test.case_id).all():
        raise ValueError("Evaluation rows must be a unique subset of eligible test cases")
    inv = frames["inventory"]
    population = str(inv.iloc[0].population_group)
    origin = int(inv.iloc[0].origin_days)
    base_task = {"population_group": population, "origin_days": origin}
    references = [("evaluation", evaluation), ("development", frames["development"])]
    if cfg.get("metrics", {}).get("censoring_reference", "evaluation") != "evaluation":
        raise ValueError("This study requires evaluation-G as the declared primary reference")
    tables = {name: [] for name in ("metrics", "support", "integrated", "calibration", "errors")}
    primary_vectors = {}
    if predictions.empty:
        groups = [(('unavailable', 'unavailable'), None)]
    else:
        required = {"case_id", "family", "arm", "time", "survival", "population_group", "origin_days"}
        if not required.issubset(predictions.columns):
            raise ValueError("Prediction table is missing required columns")
        if not predictions.population_group.eq(population).all() or not predictions.origin_days.eq(origin).all():
            raise ValueError("evaluate_task accepts exactly one matching population and origin")
        if predictions[["case_id", "family", "arm", "time"]].isna().any().any():
            raise ValueError("Saved prediction identities must be complete")
        groups = predictions.groupby(["family", "arm"], sort=True)
    for (family, arm), rows in groups:
        base = dict(base_task, family=family, arm=arm, n=len(evaluation), all_eligible_test_n=len(test))
        if rows is None:
            matrix = np.full((len(evaluation), len(times)), .5)
        else:
            full_matrix = _prediction_matrix(rows, test, times)
            selected = test.case_id.isin(evaluation.case_id).to_numpy()
            matrix = full_matrix[selected]
            # Both frames are canonically sorted, so the mask preserves identity.
            primary_vectors[f"{family}__{arm}"] = matrix[:, int(np.flatnonzero(times == horizon)[0])]
        for reference_label, reference in references:
            result = score_survival(reference, evaluation, matrix, times, cfg)
            if rows is None:
                result["scores"].loc[:, ["brier", "auc"]] = np.nan
                result["scores"]["supported"] = False
                result["scores"]["reason"] = "no_prediction_specifications"
                result["support"]["supported"] = False
                result["support"]["reason"] = "no_prediction_specifications"
                result["integrated"].loc[:, ["integrated_brier", "concordance_ipcw", "uno_c_tau30_excludes_exact30"]] = np.nan
                result["integrated"]["supported_ibs"] = False
                result["integrated"]["ibs_reason"] = "no_prediction_specifications"
                result["calibration"] = pd.DataFrame(columns=CALIBRATION_COLUMNS)
                result["errors"] = pd.DataFrame([{"metric": "all", "time": np.nan, "error": "no_prediction_specifications"}])
            for output, key in (("metrics", "scores"), ("support", "support"), ("integrated", "integrated"), ("errors", "errors")):
                tables[output].append(result[key].assign(**base, censoring_reference=reference_label))
            if reference_label == "evaluation":
                tables["calibration"].append(result["calibration"].assign(**base, censoring_reference=reference_label))

    comparisons = []
    km_names = sorted(name for name in primary_vectors if name.startswith("km__"))
    if len(km_names) > 1:
        raise ValueError("Use one shared KM reference per population-origin")
    for name in sorted(primary_vectors):
        family, arm = name.split("__", 1)
        if arm != "process" or family == "km":
            continue
        context = f"{family}__context"
        if context in primary_vectors:
            comparisons.append((family, "process_minus_context", name, context))
        if km_names:
            comparisons.append((family, "process_minus_km", name, km_names[0]))
    bootstrap = paired_brier_bootstrap(evaluation, primary_vectors, comparisons, cfg)
    result = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    result["paired_comparisons"] = bootstrap["summary"].assign(**base_task)
    result["bootstrap_failures"] = bootstrap["failures"].assign(**base_task)
    result["inventory"] = inv.copy()
    return result
