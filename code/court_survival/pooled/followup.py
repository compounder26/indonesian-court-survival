"""Supplemental follow-up evaluation of verified saved models; never refit."""
from __future__ import annotations

import gc
import hashlib
import json

import numpy as np
import pandas as pd
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import concordance_index_censored

from ..runtime import ROOT, sha256, write_json
from .metrics import metric_support, score_survival, survival_target
from .utils import signature


def followup_window(reference, evaluation, cfg, *, model_end):
    """First contiguous supported daily interval >=5; never select by accuracy."""
    bound = min(float(evaluation.residual_days.max()), float(model_end)) if len(evaluation) else 5
    candidates = np.arange(5, max(5, int(np.ceil(bound))), dtype=float)
    if not len(candidates):
        return candidates, pd.DataFrame(columns=["time", "supported", "reason", "in_interval"])
    support = metric_support(reference, evaluation, candidates, cfg)
    selected = np.zeros(len(candidates), dtype=bool)
    positions = np.flatnonzero(support.supported.to_numpy())
    if len(positions):
        start = int(positions[0])
        failures = np.flatnonzero(~support.supported.to_numpy()[start:])
        end = start + int(failures[0]) if len(failures) else len(candidates)
        selected[start:end] = True
    support["in_interval"] = selected
    return candidates[selected], support


def _harrell(frame, risk, tau=None):
    y = survival_target(frame)
    risk = np.asarray(risk, dtype=float)
    if risk.shape != (len(y),) or not np.isfinite(risk).all():
        raise ValueError("One finite risk per evaluation case is required")
    event = y["event"].copy()
    if tau is not None:
        event &= y["time"] < tau
    if len(y) < 2 or not event.any():
        return np.nan
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(concordance_index_censored(event, y["time"], risk)[0])
    except NoComparablePairException:
        return np.nan


def score_followup(evaluation, probabilities, times, risk, survival30, cfg):
    """Curve error over supported times; native-risk concordance over follow-up."""
    times = np.asarray(times, dtype=float)
    y = survival_target(evaluation)
    s30 = np.asarray(survival30, dtype=float)
    if s30.shape != (len(y),) or not np.isfinite(s30).all() or ((s30 < 0) | (s30 > 1)).any():
        raise ValueError("One finite S(30) in [0,1] is required per evaluation case")
    result = dict(n=len(y), events=int(y["event"].sum()),
                  events_after_day30=int((y["event"] & (y["time"] > 30)).sum()),
                  maximum_observed_residual_days=float(y["time"].max()) if len(y) else np.nan,
                  harrell_c_tau30=_harrell(evaluation, 1-s30, tau=30),
                  harrell_c_followup=_harrell(evaluation, risk),
                  uno_c_followup=np.nan, followup_ibs=np.nan, followup_mean_auc=np.nan,
                  brier_at_followup_end=np.nan, auc_at_followup_end=np.nan,
                  followup_start=float(times[0]) if len(times) else np.nan,
                  followup_end=float(times[-1]) if len(times) else np.nan,
                  curve_supported=False, reason="no_supported_interval")
    if len(times) < 2:
        result["reason"] = "requires_at_least_two_supported_days"
        return result, pd.DataFrame()
    settings = dict(cfg, metrics=dict(cfg.get("metrics", {}), primary_horizon=float(times[-1])))
    scored = score_survival(evaluation, evaluation, probabilities, times, settings,
                            concordance_risk=risk)
    daily = scored["scores"].merge(scored["support"].drop(columns=["supported", "reason"]), on="time")
    integrated = scored["integrated"].iloc[0]
    supported = bool(integrated.supported_ibs and daily.auc.notna().all())
    result.update(uno_c_followup=float(integrated.concordance_ipcw),
                  followup_ibs=float(integrated.integrated_brier),
                  followup_mean_auc=float(np.trapezoid(daily.auc, times)/(times[-1]-times[0])) if supported else np.nan,
                  brier_at_followup_end=float(daily.brier.iloc[-1]),
                  auc_at_followup_end=float(daily.auc.iloc[-1]),
                  curve_supported=supported,
                  reason=";".join(scored["errors"].error.astype(str)))
    return result, daily


def _predict_saved(model, frame, times):
    """Use the stored fitting encoder; native global risk is separate from S(t)."""
    from .training import predict_matrix
    fit, family = model["fit"], model["family"]
    if family == "km":
        j = np.searchsorted(fit["times"], times, side="right") - 1
        curve = np.where(j >= 0, fit["survival"][np.maximum(j, 0)], 1.)
        return np.broadcast_to(curve, (len(frame), len(times))).copy(), np.zeros(len(frame))
    x = model["encoder"].transform(frame)
    if list(model["encoder"].names_) != list(model["names"]):
        raise ValueError("Stored encoder columns differ from the fitted model")
    probabilities = predict_matrix(fit, family, x, times)
    if fit.get("no_predictor_fit") or fit.get("computational_zero_column"):
        risk = np.zeros(len(frame))
    elif family == "cox":
        risk = np.concatenate([fit["estimator"].predict(x[i:i+1024].toarray(), alpha=fit["alpha"])
                               for i in range(0, len(frame), 1024)])
    else:
        risk = fit["estimator"].predict(x)
    return probabilities, risk


def ensure_followup_results(rows, cfg):
    """Reuse only matching producers/inputs/results; stream one saved model at a time."""
    from joblib import load
    from .dataset import pooled_frames
    from .scoring import align_horizon_predictions
    from .training import OUT, ORIGINS, planned_tasks, directory_for, checked_receipt
    bindings = {}
    for task in planned_tasks():
        directory = directory_for(task)
        if checked_receipt(directory) is None:
            raise ValueError(f"Follow-up evaluation requires a complete saved fit: {directory}")
        path = directory/"receipt.json"
        bindings[str(path.relative_to(ROOT))] = sha256(path)
    for name in ("pooled_checkpoints.receipt.json", "predictor_availability.receipt.json"):
        path = ROOT/"data"/name
        bindings[str(path.relative_to(ROOT))] = sha256(path)
    producers = {name: sha256(ROOT/"code/court_survival"/name) for name in
                  ("pooled/followup.py", "pooled/metrics.py", "pooled/dataset.py", "pooled/encoding.py",
                   "pooled/training.py", "pooled/scoring.py")}
    # Bind the actual in-memory checkpoint values as well as historical receipts.
    row_digest = signature({"columns": list(rows.columns), "dtypes": rows.dtypes.astype(str).to_dict(),
                            "row_hashes": hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()})
    current = signature(dict(inputs=bindings, producers=producers, rows=row_digest, cfg=cfg))
    receipt_path = OUT/"followup_receipt.json"
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text("utf-8"))
        if prior.get("status") == "complete" and prior.get("signature") == current:
            for name, digest in prior["artifacts"].items():
                if sha256(OUT/name) != digest:
                    raise ValueError(f"Changed follow-up evaluation artifact: {name}")
            return pd.read_csv(OUT/"followup_scorecard.csv"), prior
    summaries, daily_tables, windows = [], [], []
    for day in ORIGINS:
        frame = rows.loc[rows.origin_days.eq(day)].copy()
        frames = pooled_frames(frame, day, cfg)
        test = frames["test"]
        evaluation = frames["test_evaluation"]
        model_end = float(frames["development"].residual_days.max())
        groups = {}
        for group in ["ALL"] + cfg["populations"]:
            subset = evaluation if group == "ALL" else evaluation.loc[evaluation.court_type.eq(group)]
            if subset.empty:
                continue
            times, support = followup_window(subset, subset, cfg, model_end=model_end)
            tail = support.loc[support.time.gt(times[-1])] if len(times) else support
            tail_reason = (f"From day {int(tail.time.iloc[0])}: {tail.reason.iloc[0]}" if len(tail)
                           else "Interval ends before maximum test/development follow-up")
            groups[group] = (subset, times, tail_reason)
            windows.append(support.assign(origin_days=day, evaluation_group=group))
        query = np.unique(np.r_[30., *[t for _, t, _ in groups.values()]])
        for task in [t for t in planned_tasks() if t[1] == day]:
            print(f"Follow-up scoring day{day} {task[2]} {task[3]}/{task[4]}", flush=True)
            directory = directory_for(task)
            model = load(directory/"model.joblib")
            matrix, risk = _predict_saved(model, evaluation, query)
            saved = pd.read_parquet(directory/"predictions.parquet", filters=[("time", "=", 30)])
            s30 = pd.Series(align_horizon_predictions(test, saved), index=test.case_id).reindex(evaluation.case_id).to_numpy()
            if not np.allclose(matrix[:, np.searchsorted(query, 30)], s30, rtol=1e-8, atol=1e-10):
                raise ValueError(f"Saved-model S(30) differs from the verified original predictions: {task}")
            for group, (subset, times, tail_reason) in groups.items():
                mask = evaluation.case_id.isin(subset.case_id).to_numpy()
                record, daily = score_followup(subset, matrix[mask][:, np.searchsorted(query, times)],
                                               times, risk[mask], s30[mask], cfg)
                keys = dict(zip(("scope", "origin_days", "specification", "family", "arm"), task))
                keys["evaluation_group"] = group
                summaries.append(dict(keys, **record, risk_definition="native_model_risk", tail_reason=tail_reason))
                if not daily.empty:
                    daily_tables.append(daily.assign(**keys))
            del model, matrix, risk, saved
            gc.collect()
            print(f"Follow-up evaluated day{day} {task[2]} {task[3]}/{task[4]}", flush=True)
    score = pd.DataFrame(summaries)
    artifacts = {"followup_scorecard.csv": score, "followup_daily.csv": pd.concat(daily_tables, ignore_index=True),
                 "followup_support.csv": pd.concat(windows, ignore_index=True)}
    for name, table in artifacts.items():
        table.to_csv(OUT/name, index=False)
    receipt = dict(status="complete", signature=current, producer_sha256=producers, input_sha256=bindings,
                   checkpoint_rows_sha256=row_digest, models_fitted=False, exploratory_after_previous_results=True,
                   scoring_cases="unchanged original matched test_evaluation at each checkpoint",
                   interval_rule="first contiguous supported daily interval at/after day5; before max test/development follow-up",
                   mean_auc_weighting="uniform time average, trapezoidal daily integration",
                   uno_event_boundary="event_time_strictly_less_than_tau",
                   completed_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                   artifacts={name: sha256(OUT/name) for name in artifacts})
    write_json(receipt_path, receipt)
    return score, receipt
